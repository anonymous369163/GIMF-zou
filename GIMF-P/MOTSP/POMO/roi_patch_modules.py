#!/usr/bin/env python3
"""
ROI Patch Modules for Edge Pretraining

Architecture:
- 128x128 basemap -> 64x64 ROI per node -> 16 patches (4x4 grid of 16x16)
- Each ROI produces 16 image tokens via PatchEmbedding
- Fusion: image tokens attend to K nearest visible graph node embeddings
- Edge prediction: only within visible node pairs

Key components:
- ROIPatchEmbedding: Extract and embed ROI patches
- find_topk_visible_nearest: Find K nearest visible nodes per ROI
- ROIFusionLayer: Cross-modal fusion with Top-K attention
- ROIEdgeHead: Predict edge detour within visible nodes
"""

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Utilities
# ============================================================

def pairwise_euclidean(coords: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise Euclidean distance.
    
    Args:
        coords: (B, N, 2) in normalized coordinates [0,1]
    Returns:
        dist: (B, N, N)
    """
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
    return dist


def make_edge_geom_features(
    coords: torch.Tensor, 
    src: torch.Tensor, 
    dst: torch.Tensor, 
    euclid_dist: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Geometric edge features that are always available at inference.

    Features:
        dx, dy, log(de), dir_sin, dir_cos
    Shape:
        (B,E,5)
    """
    B, N, _ = coords.shape
    B2, E = src.shape
    assert B2 == B

    c_src = coords.gather(1, src.unsqueeze(-1).expand(-1, -1, 2))  # (B,E,2)
    c_dst = coords.gather(1, dst.unsqueeze(-1).expand(-1, -1, 2))  # (B,E,2)
    dxy = c_dst - c_src
    dx, dy = dxy[..., 0], dxy[..., 1]
    if euclid_dist is None:
        de = torch.sqrt(dx * dx + dy * dy + 1e-6)
    else:
        # Gather from distance matrix
        b_idx = torch.arange(B, device=euclid_dist.device).unsqueeze(1).expand(B, E)
        de = euclid_dist[b_idx, src, dst].clamp_min(1e-6)
    log_de = torch.log(de + 1e-6)
    # Direction encoding
    norm = torch.sqrt(dx * dx + dy * dy + 1e-6)
    dir_cos = dx / norm
    dir_sin = dy / norm

    feat = torch.stack([dx, dy, log_de, dir_sin, dir_cos], dim=-1)  # (B,E,5)
    return feat


# ============================================================
# ROI Extraction
# ============================================================

def extract_roi_patches(
    basemap: torch.Tensor,
    coords: torch.Tensor,
    roi_size: int = 64,
    img_size: int = 128,
    boundary_aware: bool = False,
) -> torch.Tensor:
    """
    Extract ROI patches around each node from basemap.
    
    Args:
        basemap: (B, C, H, W) basemap tensor
        coords: (B, N, 2) node coordinates in [0,1]
            IMPORTANT: This project uses IMAGE coordinate convention (row, col):
            - coords[..., 0] maps to H (row, vertical axis)
            - coords[..., 1] maps to W (col, horizontal axis)
            This is consistent with MOTSPEnv.py which renders points using:
                xy_img[..., coords[:, 0], coords[:, 1]]
        roi_size: size of ROI (default 64x64)
        img_size: original image size (default 128)
        boundary_aware: if True, shift ROI center to keep entire ROI within bounds.
            NOTE: Default is False to maintain consistency with find_visible_nodes_in_roi()
            which uses original coords for visibility calculation. When False, out-of-bound
            regions are filled with zeros via padding_mode='zeros' in grid_sample.
        
    Returns:
        roi_patches: (B, N, C, roi_size, roi_size) ROI patches per node
    """
    B, C, H, W = basemap.shape
    N = coords.size(1)
    device = basemap.device
    
    # Ensure coords are in [0, 1]
    coords = torch.clamp(coords[..., :2], 0.0, 1.0)
    
    r = roi_size // 2
    
    if boundary_aware:
        # Shift ROI center to ensure entire ROI stays within image bounds
        r_norm_h = r / max(1, H - 1)
        r_norm_w = r / max(1, W - 1)
        
        # Clamp coords to valid range where ROI won't exceed boundaries
        coords_row = torch.clamp(coords[..., 0], r_norm_h, 1.0 - r_norm_h)
        coords_col = torch.clamp(coords[..., 1], r_norm_w, 1.0 - r_norm_w)
        coords = torch.stack([coords_row, coords_col], dim=-1)
    
    # Build sampling grid
    # grid_sample expects (x=W, y=H) in [-1, 1]
    gx = coords[..., 1] * 2.0 - 1.0  # W direction
    gy = coords[..., 0] * 2.0 - 1.0  # H direction
    base = torch.stack([gx, gy], dim=-1)  # (B, N, 2)
    
    # Offsets for ROI sampling
    # FIX: symmetric offsets that match (roi_size-1)/2, consistent with find_visible_nodes_in_roi()
    # Previously used linspace(-r, r-1) which gave asymmetric range [-32, 31] for roi_size=64
    # Now use arange - (roi_size-1)/2 to get symmetric range [-31.5, 31.5]
    oy_pix = torch.arange(roi_size, device=device, dtype=basemap.dtype) - (roi_size - 1) / 2.0
    ox_pix = torch.arange(roi_size, device=device, dtype=basemap.dtype) - (roi_size - 1) / 2.0
    
    dy = oy_pix * (2.0 / max(1, H - 1))
    dx = ox_pix * (2.0 / max(1, W - 1))
    oy, ox = torch.meshgrid(dy, dx, indexing="ij")
    offset = torch.stack([ox, oy], dim=-1)  # (roi_size, roi_size, 2)
    
    # Combine base + offset: (B, N, roi_size, roi_size, 2)
    grid = base[:, :, None, None, :] + offset[None, None, :, :, :]
    
    # Reshape for grid_sample: (B*N, roi_size, roi_size, 2)
    grid = grid.view(B * N, roi_size, roi_size, 2)
    
    # Expand basemap: (B, C, H, W) -> (B*N, C, H, W)
    basemap_expanded = basemap.unsqueeze(1).expand(B, N, C, H, W).reshape(B * N, C, H, W)
    
    # Sample ROIs
    # NOTE: align_corners=True matches the grid construction using 2/(H-1) scaling
    roi_patches = F.grid_sample(
        basemap_expanded, grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )  # (B*N, C, roi_size, roi_size)
    
    # Reshape back: (B, N, C, roi_size, roi_size)
    roi_patches = roi_patches.view(B, N, C, roi_size, roi_size)
    
    return roi_patches


# ============================================================
# ROI Patch Embedding
# ============================================================

class ROIPatchEmbedding(nn.Module):
    """
    Embed ROI patches into tokens.
    
    Takes (B, N, C, roi_size, roi_size) ROI images and produces (B, N, num_patches, D) tokens.
    For roi_size=64, patch_size=16: 4x4 grid = 16 patches per ROI.
    """
    
    def __init__(
        self,
        roi_size: int = 64,
        patch_size: int = 16,
        in_channels: int = 8,
        embedding_dim: int = 128,
        use_point_channel: bool = False,
        basemap_channel_start: int = 1,
    ):
        super().__init__()
        assert roi_size % patch_size == 0, \
            f"roi_size ({roi_size}) must be divisible by patch_size ({patch_size})"
        
        self.roi_size = roi_size
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.use_point_channel = use_point_channel
        self.basemap_channel_start = basemap_channel_start
        
        # Adjust input channels
        if not use_point_channel:
            in_channels = in_channels - basemap_channel_start
        self.in_channels = in_channels
        
        # Number of patches per dimension
        self.patches_per_dim = roi_size // patch_size  # 64/16 = 4
        self.num_patches = self.patches_per_dim ** 2   # 16
        
        # Linear projection: patch pixels -> embedding
        patch_dim = patch_size * patch_size * in_channels
        self.proj = nn.Linear(patch_dim, embedding_dim)
        
        # Positional embedding for patches within ROI
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embedding_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.norm = nn.LayerNorm(embedding_dim)
    
    def forward(self, roi_patches: torch.Tensor) -> torch.Tensor:
        """
        Args:
            roi_patches: (B, N, C, roi_size, roi_size) ROI images
            
        Returns:
            tokens: (B, N, num_patches, D) patch tokens
        """
        B, N, C, H, W = roi_patches.shape
        
        # Validate input dimensions to catch silent bugs from mismatched roi_size
        assert H == self.roi_size, f"Input H ({H}) != expected roi_size ({self.roi_size})"
        assert W == self.roi_size, f"Input W ({W}) != expected roi_size ({self.roi_size})"
        
        # Remove point channel if needed
        if not self.use_point_channel:
            roi_patches = roi_patches[:, :, self.basemap_channel_start:, :, :]
            C = self.in_channels
        
        # Reshape: (B*N, C, H, W)
        x = roi_patches.view(B * N, C, H, W)
        
        # Unfold into patches: (B*N, C, patches_h, patches_w, patch_h, patch_w)
        patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        # patches: (B*N, C, 4, 4, 16, 16)
        
        # Reshape to (B*N, num_patches, patch_dim)
        patches = patches.contiguous().view(B * N, C, self.num_patches, -1)
        # patches: (B*N, C, 16, 256)
        patches = patches.permute(0, 2, 1, 3).contiguous()
        # patches: (B*N, 16, C, 256)
        patches = patches.view(B * N, self.num_patches, -1)
        # patches: (B*N, 16, C*256)
        
        # Linear projection
        tokens = self.proj(patches)  # (B*N, 16, D)
        
        # Add positional embedding
        tokens = tokens + self.pos_embed
        
        # Layer norm
        tokens = self.norm(tokens)
        
        # Reshape back: (B, N, 16, D)
        tokens = tokens.view(B, N, self.num_patches, self.embedding_dim)
        
        return tokens


# ============================================================
# SatDINO ROI Feature Extractor
# ============================================================

class SatDINOROIExtractor(nn.Module):
    """
    Extract ROI features from precomputed SatDINO spatial feature map.
    
    SatDINO produces 14x14 spatial features for 224x224 input.
    This module samples ROI regions from the feature map and projects to embedding dim.
    
    The output is designed to match ROIPatchEmbedding output shape [B, N, num_patches, D]
    for direct fusion via addition.
    
    Anti-overfitting features:
    - Instance Normalization: Normalizes each sample's features independently,
      removing global style/lighting fingerprints that could leak map identity.
    - Feature Dropout: Randomly drops feature dimensions to prevent reliance
      on specific "fingerprint dimensions".
    """
    
    def __init__(
        self,
        satdino_dim: int = 384,
        embedding_dim: int = 128,
        roi_grid_size: int = 7,
        roi_size: int = 64,
        img_size: int = 128,
        # Anti-overfitting parameters
        use_instance_norm: bool = True,
        feature_dropout: float = 0.3,
    ):
        """
        Args:
            satdino_dim: SatDINO feature dimension (384 for vit_small)
            embedding_dim: Output embedding dimension (should match basemap embedding)
            roi_grid_size: Grid size for sampling ROI (7 = 7x7 = 49 points to match ~7x7 ROI in 14x14 fmap)
            roi_size: ROI window size in original image pixels (for coordinate calculation)
            img_size: Original image size in pixels (for coordinate calculation)
            use_instance_norm: If True, apply instance normalization to remove global style
            feature_dropout: Dropout rate for input features (0.0 to disable)
        """
        super().__init__()
        
        self.satdino_dim = satdino_dim
        self.embedding_dim = embedding_dim
        self.roi_grid_size = roi_grid_size
        self.num_patches = roi_grid_size ** 2  # 49 for roi_grid_size=7
        self.roi_size = roi_size
        self.img_size = img_size
        self.use_instance_norm = use_instance_norm
        self.feature_dropout = feature_dropout
        
        # Projection: satdino_dim -> embedding_dim with optional dropout
        proj_layers = [
            nn.Linear(satdino_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        ]
        if feature_dropout > 0:
            proj_layers.append(nn.Dropout(feature_dropout))
        self.proj = nn.Sequential(*proj_layers)
        
        # Positional embedding for sampled points within ROI
        # Shared structure with ROIPatchEmbedding for consistency
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embedding_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.norm = nn.LayerNorm(embedding_dim)
    
    def forward(
        self,
        satdino_fmap: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sample ROI features from SatDINO feature map.
        
        Args:
            satdino_fmap: (B, C, H_f, W_f) SatDINO spatial feature map
                         Typically (B, 384, 14, 14)
            coords: (B, N, 2) node coordinates in [0, 1]
                   Using IMAGE coordinate convention: coords[..., 0] = row (H), coords[..., 1] = col (W)
        
        Returns:
            tokens: (B, N, num_patches, D) sampled and projected features
        """
        B, C, H_f, W_f = satdino_fmap.shape
        N = coords.size(1)
        device = satdino_fmap.device
        
        # ROI span in normalized coordinates [0, 1]
        # Use (roi_size-1)/(img_size-1) for consistency with extract_roi_patches() and find_visible_nodes_in_roi()
        roi_span = (self.roi_size - 1) / max(1, self.img_size - 1)  # e.g., 63/127 ≈ 0.496
        
        # Build sampling grid for ROI
        # Create a grid of roi_grid_size x roi_grid_size points centered at each node
        
        # Sample points covering the FULL ROI range
        # Use linspace to place G sample points uniformly from -half_span to +half_span
        # This ensures sampling coverage matches the neighbor selection range (half_roi_norm)
        # 
        # For G=7, roi_span=0.496: offsets = [-0.248, -0.165, -0.083, 0, 0.083, 0.165, 0.248]
        # This covers the full ROI with 7x7=49 points, matching the ~7x7 ROI coverage in 14x14 fmap
        G = self.roi_grid_size
        half_span = roi_span / 2  # Same as half_roi_norm used in find_visible_nodes_in_roi
        offsets = torch.linspace(-half_span, half_span, G, device=device, dtype=satdino_fmap.dtype)
        grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing='ij')  # (G, G)
        offsets_grid = torch.stack([grid_y, grid_x], dim=-1)  # (G, G, 2)
        offsets_flat = offsets_grid.view(1, 1, self.num_patches, 2)  # (1, 1, P, 2)
        
        # Expand coords: (B, N, 2) -> (B, N, 1, 2)
        coords_expanded = coords.unsqueeze(2)  # (B, N, 1, 2)
        
        # Sample points: (B, N, P, 2)
        sample_points = coords_expanded + offsets_flat  # Broadcasting
        
        # FIX: Remove clamp - let grid_sample handle out-of-bounds with padding_mode
        # This ensures consistent boundary handling with extract_roi_patches()
        # (Previously: clamp(0,1) + padding_mode='border' caused border replication)
        
        # Convert from [0, 1] to [-1, 1] for grid_sample
        # grid_sample expects (x=W, y=H) order, so swap coordinates
        # coords[..., 0] = row (H), coords[..., 1] = col (W)
        grid_x = sample_points[..., 1] * 2.0 - 1.0  # W direction
        grid_y = sample_points[..., 0] * 2.0 - 1.0  # H direction
        grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, N, P, 2)
        
        # Reshape for grid_sample: (B, N*P, 1, 2) or handle per-batch
        # grid_sample input: (B, H_out, W_out, 2)
        # We treat N*P as H_out, 1 as W_out
        grid_flat = grid.view(B, N * self.num_patches, 1, 2)  # (B, N*P, 1, 2)
        
        # Sample from feature map
        # Output: (B, C, N*P, 1)
        # FIX: Use padding_mode='zeros' and align_corners=True to match extract_roi_patches()
        sampled = F.grid_sample(
            satdino_fmap, 
            grid_flat,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )
        
        # Reshape: (B, C, N*P, 1) -> (B, N, P, C)
        sampled = sampled.squeeze(-1)  # (B, C, N*P)
        sampled = sampled.view(B, C, N, self.num_patches)  # (B, C, N, P)
        sampled = sampled.permute(0, 2, 3, 1)  # (B, N, P, C)
        
        # [Anti-overfitting] Instance Normalization: normalize per sample
        # This removes global style/lighting fingerprints that could leak map identity
        # Each sample is normalized independently, so the model sees relative patterns
        # instead of absolute feature values that could identify specific maps
        if self.use_instance_norm:
            # Compute per-sample mean and std across all patches and dimensions
            # sampled: (B, N, P, C) -> compute stats over (N, P, C) for each batch item
            mean = sampled.mean(dim=(1, 2, 3), keepdim=True)  # (B, 1, 1, 1)
            std = sampled.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)  # (B, 1, 1, 1)
            sampled = (sampled - mean) / std
        
        # Project to embedding_dim
        tokens = self.proj(sampled)  # (B, N, P, D)
        
        # Add positional embedding
        tokens = tokens + self.pos_embed
        
        # Final layer norm
        tokens = self.norm(tokens)
        
        return tokens


# ============================================================
# Visible Node Detection & Top-K Selection
# ============================================================

def find_visible_nodes_in_roi(
    coords: torch.Tensor,
    roi_size: int = 64,
    img_size: int = 128,
) -> torch.Tensor:
    """
    Find which nodes are visible in each node's ROI.
    
    Args:
        coords: (B, N, 2) normalized coordinates in [0, 1]
        roi_size: ROI window size (64)
        img_size: Full image size (128)
    
    Returns:
        visible_mask: (B, N, N) boolean mask where visible_mask[b,i,j]=True 
                      if node j is visible in node i's ROI
    """
    B, N, _ = coords.shape
    device = coords.device
    
    # ROI covers (roi_size-1) pixels centered at node, using align_corners=True convention
    # In normalized coords [0,1], node j is visible in node i's ROI if:
    # |coords[i] - coords[j]| <= (roi_size-1) / (2*(img_size-1)) for both dimensions
    # This matches the grid_sample offset scaling: 2/(img_size-1) with align_corners=True
    half_roi_norm = (roi_size - 1) / (2.0 * (img_size - 1))  # 0.248 for 64/128
    
    # Compute pairwise difference
    diff = coords[:, :, None, :] - coords[:, None, :, :]  # (B, N, N, 2)
    
    # Node j is visible if within ROI bounds in BOTH dimensions
    visible_mask = (diff.abs() <= half_roi_norm).all(dim=-1)  # (B, N, N)
    
    # Ensure self-visibility (node i always sees itself)
    eye = torch.eye(N, dtype=torch.bool, device=device)
    visible_mask = visible_mask | eye.unsqueeze(0)
    
    return visible_mask


def find_topk_visible_nearest(
    coords: torch.Tensor,
    k: int = 20,
    roi_size: int = 64,
    img_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For each node i, find K nearest nodes that are visible in i's ROI.
    Handles edge cases: N < K, visible count < K.
    
    Args:
        coords: (B, N, 2) normalized coordinates in [0, 1]
        k: max number of visible nodes to select
        roi_size: ROI window size
        img_size: full image size
    
    Returns:
        topk_indices: (B, N, K) indices of K nearest visible nodes
        valid_mask: (B, N, K) True for valid positions (handles padding)
    """
    B, N, _ = coords.shape
    device = coords.device
    
    # Dynamic K: ensure K <= N
    actual_k = min(k, N)
    
    # Step 1: Compute visibility mask
    # Use (roi_size-1)/(2*(img_size-1)) to match align_corners=True grid_sample convention
    half_roi_norm = (roi_size - 1) / (2.0 * (img_size - 1))  # 0.248 for 64/128
    diff = coords[:, :, None, :] - coords[:, None, :, :]  # (B, N, N, 2)
    visible_mask = (diff.abs() <= half_roi_norm).all(dim=-1)  # (B, N, N)
    
    # Ensure self-visibility (node i always sees itself)
    eye = torch.eye(N, dtype=torch.bool, device=device)
    visible_mask = visible_mask | eye.unsqueeze(0)
    
    # Step 2: Compute Euclidean distance
    euclid_dist = (diff ** 2).sum(dim=-1).sqrt()  # (B, N, N)
    
    # Step 3: Mask non-visible nodes with inf distance
    masked_dist = euclid_dist.clone()
    masked_dist[~visible_mask] = float('inf')
    
    # Step 4: Select actual_k nearest (smallest distance)
    _, topk_indices = torch.topk(masked_dist, k=actual_k, largest=False, dim=-1)  # (B, N, actual_k)
    
    # Step 5: Padding if actual_k < k (when N < K)
    if actual_k < k:
        padding = torch.zeros(B, N, k - actual_k, dtype=torch.long, device=device)
        topk_indices = torch.cat([topk_indices, padding], dim=-1)  # (B, N, k)
    
    # Step 6: Compute valid_mask (handles both N < K and visible_count < K)
    topk_dist = torch.gather(masked_dist, dim=-1, index=topk_indices)  # (B, N, k)
    valid_mask = topk_dist < float('inf')  # (B, N, k)
    
    # Explicitly mark padding positions as invalid
    if actual_k < k:
        valid_mask[:, :, actual_k:] = False
    
    return topk_indices, valid_mask


# ============================================================
# Encoder Layers
# ============================================================

class ImageEncoderLayer(nn.Module):
    """
    Self-attention layer for image tokens.
    Processes (B*N, 16, D) patch tokens with self-attention.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = dropout
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B*N, P, D) patch tokens
        Returns:
            x: (B*N, P, D) processed tokens
        """
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + F.dropout(attn_out, p=self.dropout, training=self.training))
        f = self.ffn(x)
        x = self.norm2(x + F.dropout(f, p=self.dropout, training=self.training))
        return x


class GraphEncoderLayer(nn.Module):
    """
    Self-attention layer for graph node embeddings.
    Processes (B, N, D) node embeddings with self-attention.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = dropout
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) node embeddings
        Returns:
            x: (B, N, D) processed embeddings
        """
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + F.dropout(attn_out, p=self.dropout, training=self.training))
        f = self.ffn(x)
        x = self.norm2(x + F.dropout(f, p=self.dropout, training=self.training))
        return x


# ============================================================
# ROI-aware Fusion Layer (Top-K + Gather)
# ============================================================

class ROIFusionLayer(nn.Module):
    """
    Cross-modal fusion: image patch tokens attend to K nearest visible graph nodes.
    
    Uses Top-K + Gather for O(B*N*K*P) complexity instead of O(B*N*N*P).
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embedding_dim % num_heads == 0, \
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        # Q from image tokens, K/V from graph nodes
        self.Wq = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)
        
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = dropout
    
    def forward(
        self,
        img_tokens: torch.Tensor,
        graph_nodes: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            img_tokens: (B, N, P, D) - P patches per node (P=16)
            graph_nodes: (B, N, D) - all graph node embeddings
            topk_indices: (B, N, K) - K nearest visible node indices
            valid_mask: (B, N, K) - True for valid positions
        
        Returns:
            fused_img: (B, N, P, D) - fused image tokens
        """
        B, N, P, D = img_tokens.shape
        K = topk_indices.shape[-1]
        H = self.num_heads
        head_dim = self.head_dim
        
        # Step 1: Gather K nearest visible nodes' embeddings
        # topk_indices: (B, N, K) -> expand for gather
        idx_expanded = topk_indices.unsqueeze(-1).expand(B, N, K, D)  # (B, N, K, D)
        graph_expanded = graph_nodes.unsqueeze(1).expand(B, N, N, D)  # (B, N, N, D)
        K_selected = torch.gather(graph_expanded, dim=2, index=idx_expanded)  # (B, N, K, D)
        
        # Step 2: Reshape for attention computation
        # img_tokens: (B, N, P, D) -> (B*N, P, D)
        img_flat = img_tokens.view(B * N, P, D)
        # K_selected: (B, N, K, D) -> (B*N, K, D)
        k_flat = K_selected.view(B * N, K, D)
        
        # Step 3: Compute Q, K, V with multi-head reshape
        Q = self.Wq(img_flat)  # (B*N, P, D)
        K_proj = self.Wk(k_flat)  # (B*N, K, D)
        V_proj = self.Wv(k_flat)  # (B*N, K, D)
        
        # Reshape for multi-head attention
        Q = Q.view(B * N, P, H, head_dim).transpose(1, 2)  # (B*N, H, P, head_dim)
        K_proj = K_proj.view(B * N, K, H, head_dim).transpose(1, 2)  # (B*N, H, K, head_dim)
        V_proj = V_proj.view(B * N, K, H, head_dim).transpose(1, 2)  # (B*N, H, K, head_dim)
        
        # Step 4: Scaled dot-product attention
        attn_scores = torch.matmul(Q, K_proj.transpose(-1, -2)) / math.sqrt(head_dim)
        # attn_scores: (B*N, H, P, K)
        
        # Step 5: Apply valid_mask (mask out padding/invalid positions)
        # valid_mask: (B, N, K) -> (B*N, 1, 1, K) for broadcasting
        attn_mask = valid_mask.view(B * N, 1, 1, K)
        attn_scores = attn_scores.masked_fill(~attn_mask, float('-inf'))
        
        # Step 6: Softmax and weighted sum
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B*N, H, P, K)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        
        attn_out = torch.matmul(attn_weights, V_proj)  # (B*N, H, P, head_dim)
        
        # Step 7: Reshape and project
        attn_out = attn_out.transpose(1, 2).contiguous().view(B * N, P, D)  # (B*N, P, D)
        attn_out = self.out_proj(attn_out)
        
        # Step 8: Residual + LayerNorm + FFN
        x = self.norm1(img_flat + F.dropout(attn_out, p=self.dropout, training=self.training))
        f = self.ffn(x)
        x = self.norm2(x + F.dropout(f, p=self.dropout, training=self.training))
        
        # Step 9: Reshape back
        fused_img = x.view(B, N, P, D)  # (B, N, P, D)
        
        return fused_img


# ============================================================
# Edge Prediction Head
# ============================================================

class ROIEdgeHead(nn.Module):
    """
    Predict edge detour from fused node embeddings.
    Only predicts for visible node pairs.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        geom_dim: int = 5,
        hidden_dim: int = 256,
        num_bins: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_bins = num_bins
        
        # Aggregate patch tokens to node embedding
        self.patch_pool = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(inplace=True),
        )
        
        # Edge prediction backbone
        # Input: [hi, hj, |hi-hj|, edge_geom] = 3*D + geom_dim
        self.backbone = nn.Sequential(
            nn.Linear(embedding_dim * 3 + geom_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        # Regression head (log-detour)
        self.reg_head = nn.Linear(hidden_dim, 1)
        
        # Optional classification head
        self.bin_head = nn.Linear(hidden_dim, num_bins) if num_bins > 0 else None
    
    def aggregate_patches(self, fused_img: torch.Tensor) -> torch.Tensor:
        """
        Aggregate patch tokens to node-level embedding.
        
        Args:
            fused_img: (B, N, P, D) fused patch tokens
            
        Returns:
            node_emb: (B, N, D) aggregated node embeddings
        """
        # Mean pooling over patches
        x = fused_img.mean(dim=2)  # (B, N, D)
        x = self.patch_pool(x)
        return x
    
    def forward(
        self,
        node_emb: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_geom: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            node_emb: (B, N, D) node embeddings
            src: (B, E) source node indices
            dst: (B, E) destination node indices
            edge_geom: (B, E, G) geometric edge features
            
        Returns:
            pred: dict with 'reg' and optionally 'bin_logits'
        """
        B, N, D = node_emb.shape
        _, E = src.shape
        
        # Gather source and destination embeddings
        hi = node_emb.gather(1, src.unsqueeze(-1).expand(-1, -1, D))  # (B, E, D)
        hj = node_emb.gather(1, dst.unsqueeze(-1).expand(-1, -1, D))  # (B, E, D)
        
        # Build edge features: [hi, hj, |hi-hj|, edge_geom]
        x = torch.cat([hi, hj, (hi - hj).abs(), edge_geom], dim=-1)
        
        # Backbone
        h = self.backbone(x)
        
        # Predictions
        out = {"reg": self.reg_head(h).squeeze(-1)}  # (B, E)
        
        if self.bin_head is not None:
            out["bin_logits"] = self.bin_head(h)  # (B, E, num_bins)
        
        return out


class DirectionalEdgeHead(nn.Module):
    """
    Direction-Aware Edge Head using Cross-Attention.
    
    Instead of mean-pooling all patches to get a fixed node embedding,
    this head uses edge geometric features (direction) as Query to 
    dynamically aggregate relevant patches from source and destination nodes.
    
    Key insight: When predicting edge i->j, we should focus on patches
    in node i's ROI that are in the direction of j (potential obstacles),
    rather than averaging all patches equally.
    
    Architecture:
        1. Project edge geometry (dx, dy, dir_sin, dir_cos) to Query
        2. Cross-Attention: Query attends to source node's patches
        3. Cross-Attention: Query attends to destination node's patches  
        4. Combine dynamic features + geometry for prediction
    
    Feature modes for improved generalization:
        - 'full': [hi, hj, |hi-hj|, geom] - original, may overfit
        - 'relative': [hi-hj, hi+hj, geom] - only relative relations, better generalization
        - 'diff_only': [|hi-hj|, geom] - simplest, may lose direction info
        - 'symmetric': [|hi-hj|, hi+hj, hi*hj, geom] - rich but no absolute values
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        geom_dim: int = 5,
        hidden_dim: int = 256,
        num_bins: int = 16,
        num_heads: int = 4,
        dropout: float = 0.1,
        feature_mode: str = 'full',  # 'full', 'relative', 'diff_only', 'symmetric'
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_bins = num_bins
        self.num_heads = num_heads
        self.feature_mode = feature_mode
        
        # 1. Project geometric features to Query
        # geom_dim=5: (dx, dy, log_de, dir_sin, dir_cos)
        self.geom_to_query = nn.Sequential(
            nn.Linear(geom_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        
        # 2. Cross-Attention for directional aggregation
        # Query = edge direction, Key/Value = node patches
        self.cross_attn_src = nn.MultiheadAttention(
            embed_dim=embedding_dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True,
        )
        self.cross_attn_dst = nn.MultiheadAttention(
            embed_dim=embedding_dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True,
        )
        
        # 3. Layer norms for attention outputs
        self.norm_src = nn.LayerNorm(embedding_dim)
        self.norm_dst = nn.LayerNorm(embedding_dim)
        
        # 4. Edge prediction backbone
        # Input dimension depends on feature_mode:
        #   'full':      [hi, hj, |hi-hj|, geom] = 3*dim + geom
        #   'relative':  [hi-hj, hi+hj, geom] = 2*dim + geom
        #   'diff_only': [|hi-hj|, geom] = 1*dim + geom
        #   'symmetric': [|hi-hj|, hi+hj, hi*hj, geom] = 3*dim + geom
        if feature_mode == 'full':
            input_dim = embedding_dim * 3 + geom_dim
        elif feature_mode == 'relative':
            input_dim = embedding_dim * 2 + geom_dim
        elif feature_mode == 'diff_only':
            input_dim = embedding_dim * 1 + geom_dim
        elif feature_mode == 'symmetric':
            input_dim = embedding_dim * 3 + geom_dim
        else:
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # 5. Regression head (log-detour)
        self.reg_head = nn.Linear(hidden_dim, 1)
        
        # 6. Optional classification head
        self.bin_head = nn.Linear(hidden_dim, num_bins) if num_bins > 0 else None
    
    def forward(
        self,
        patches: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_geom: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Predict edge log-detour using direction-aware patch aggregation.
        
        Args:
            patches: (B, N, P, D) patch features for all nodes
                    P=16 patches per node (4x4 grid)
            src: (B, E) source node indices
            dst: (B, E) destination node indices
            edge_geom: (B, E, G) geometric edge features
                      G=5: (dx, dy, log_de, dir_sin, dir_cos)
            
        Returns:
            pred: dict with 'reg' and optionally 'bin_logits'
        """
        B, N, P, D = patches.shape
        _, E = src.shape
        
        # 1. Gather source and destination patches
        # src_patches: (B, E, P, D)
        src_patches = patches.gather(
            1, src.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, D)
        )
        dst_patches = patches.gather(
            1, dst.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, D)
        )
        
        # 2. Project edge geometry to Query
        # query: (B, E, D)
        query = self.geom_to_query(edge_geom)
        # Reshape for attention: (B, E, 1, D) - single query per edge
        query_expanded = query.unsqueeze(2)  # (B, E, 1, D)
        
        # 3. Reshape for batch attention
        # We need to process all edges in parallel
        # Flatten batch and edges: (B*E, ...)
        BE = B * E
        query_flat = query_expanded.view(BE, 1, D)  # (B*E, 1, D)
        src_patches_flat = src_patches.view(BE, P, D)  # (B*E, P, D)
        dst_patches_flat = dst_patches.view(BE, P, D)  # (B*E, P, D)
        
        # 4. Cross-Attention for source node
        # Query: edge direction -> Key/Value: source patches
        # This focuses on patches in the direction of travel
        h_src_attn, _ = self.cross_attn_src(
            query_flat, src_patches_flat, src_patches_flat,
            need_weights=False,
        )  # (B*E, 1, D)
        h_src = self.norm_src(h_src_attn.squeeze(1))  # (B*E, D)
        
        # 5. Cross-Attention for destination node
        # Uses same query direction (looking from src toward dst)
        h_dst_attn, _ = self.cross_attn_dst(
            query_flat, dst_patches_flat, dst_patches_flat,
            need_weights=False,
        )  # (B*E, 1, D)
        h_dst = self.norm_dst(h_dst_attn.squeeze(1))  # (B*E, D)
        
        # 6. Reshape back to (B, E, D)
        h_src = h_src.view(B, E, D)
        h_dst = h_dst.view(B, E, D)
        
        # 7. Build edge features based on feature_mode
        # Different modes provide different inductive biases for generalization:
        # - 'full': original, contains absolute features (may overfit)
        # - 'relative': only relative relations, forces model to compare
        # - 'diff_only': simplest, only difference
        # - 'symmetric': rich interactions without absolute values
        if self.feature_mode == 'full':
            # Original: [hi, hj, |hi-hj|, geom]
            features = torch.cat([
                h_src, 
                h_dst, 
                (h_src - h_dst).abs(), 
                edge_geom
            ], dim=-1)  # (B, E, 3*D + G)
        elif self.feature_mode == 'relative':
            # Relative only: [hi-hj, hi+hj, geom]
            # hi-hj: directional change from src to dst
            # hi+hj: shared/common features between the two nodes
            features = torch.cat([
                h_src - h_dst,        # Directional difference (signed)
                h_src + h_dst,        # Sum (symmetric, captures commonality)
                edge_geom
            ], dim=-1)  # (B, E, 2*D + G)
        elif self.feature_mode == 'diff_only':
            # Simplest: [|hi-hj|, geom]
            features = torch.cat([
                (h_src - h_dst).abs(), 
                edge_geom
            ], dim=-1)  # (B, E, D + G)
        elif self.feature_mode == 'symmetric':
            # Rich but no absolute values: [|hi-hj|, hi+hj, hi*hj, geom]
            features = torch.cat([
                (h_src - h_dst).abs(),  # Magnitude of difference
                h_src + h_dst,          # Sum (symmetric)
                h_src * h_dst,          # Element-wise product (interaction)
                edge_geom
            ], dim=-1)  # (B, E, 3*D + G)
        else:
            raise ValueError(f"Unknown feature_mode: {self.feature_mode}")
        
        # 8. Backbone
        h = self.backbone(features)
        
        # 9. Predictions
        out = {"reg": self.reg_head(h).squeeze(-1)}  # (B, E)
        
        if self.bin_head is not None:
            out["bin_logits"] = self.bin_head(h)  # (B, E, num_bins)
        
        return out


# ============================================================
# Graph Encoder (for node initial embedding)
# ============================================================

class GraphNodeEncoder(nn.Module):
    """
    Simple graph node encoder using coordinates and self-attention.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Coordinate embedding
        self.coord_proj = nn.Sequential(
            nn.Linear(2, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        
        # Self-attention layers
        self.layers = nn.ModuleList([
            GraphEncoderLayer(embedding_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: (B, N, 2) node coordinates in [0, 1]
            
        Returns:
            node_emb: (B, N, D) node embeddings
        """
        x = self.coord_proj(coords)
        
        for layer in self.layers:
            x = layer(x)
        
        return x


# ============================================================
# Complete ROI Patch Pretrain Model
# ============================================================

class ROIPatchPretrainModel(nn.Module):
    """
    Complete model for ROI-based edge pretraining.
    
    Architecture:
        1. Extract 64x64 ROI per node from 128x128 basemap
        2. Embed ROIs into 16 patch tokens via ROIPatchEmbedding
        3. (Optional) Fuse with SatDINO spatial features for semantic enrichment
        4. Process patch tokens with ImageEncoderLayers
        5. Process graph nodes with GraphEncoderLayers
        6. Fuse: image patches attend to K nearest visible graph nodes
        7. Predict edge detour for visible node pairs
    
    Edge Head Options:
        - ROIEdgeHead (default): Mean pooling over patches -> MLP
        - DirectionalEdgeHead: Cross-attention with edge direction as query
          This preserves spatial information by dynamically aggregating patches
          based on edge direction (where to look for obstacles).
    """
    
    def __init__(
        self,
        # Image parameters
        img_size: int = 128,
        roi_size: int = 64,
        patch_size: int = 16,
        in_channels: int = 8,
        use_point_channel: bool = False,
        basemap_channel_start: int = 1,
        # Model parameters
        embedding_dim: int = 128,
        num_img_layers: int = 3,
        num_graph_layers: int = 3,
        num_fusion_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        # Fusion parameters
        topk_visible: int = 20,
        # Edge prediction parameters
        geom_dim: int = 5,
        num_bins: int = 16,
        # SatDINO parameters
        use_satdino: bool = False,
        satdino_dim: int = 384,
        satdino_only: bool = False,  # If True, use only SatDINO tokens (no basemap)
        # Directional edge head (new)
        use_directional_head: bool = False,  # If True, use DirectionalEdgeHead
        directional_num_heads: int = 4,  # Attention heads for DirectionalEdgeHead
    ):
        super().__init__()
        
        # Store config
        self.img_size = img_size
        self.roi_size = roi_size
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.topk_visible = topk_visible
        self.use_satdino = use_satdino
        self.satdino_only = satdino_only
        self.use_directional_head = use_directional_head
        
        # ROI Patch Embedding (basemap branch) - only needed if not satdino_only
        self.roi_patch_embed = None
        if not satdino_only:
            self.roi_patch_embed = ROIPatchEmbedding(
                roi_size=roi_size,
                patch_size=patch_size,
                in_channels=in_channels,
                embedding_dim=embedding_dim,
                use_point_channel=use_point_channel,
                basemap_channel_start=basemap_channel_start,
            )
        
        # SatDINO ROI Feature Extractor
        # Mode 1 (satdino_only=True): Use only SatDINO tokens as image tokens
        # Mode 2 (satdino_only=False, use_satdino=True): Fuse SatDINO with basemap tokens
        self.satdino_extractor = None
        self.satdino_fusion = None
        if use_satdino or satdino_only:
            self.satdino_extractor = SatDINOROIExtractor(
                satdino_dim=satdino_dim,
                embedding_dim=embedding_dim,
                roi_grid_size=roi_size // patch_size,  # 4 for 64/16, matches 16 patches
                roi_size=roi_size,
                img_size=img_size,
            )
            # Fusion MLP: only needed when fusing basemap + satdino (not satdino_only mode)
            if use_satdino and not satdino_only:
                self.satdino_fusion = nn.Sequential(
                    nn.Linear(embedding_dim * 2, embedding_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(embedding_dim * 2, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                )
        
        # Image Encoder (self-attention on patch tokens)
        self.img_encoder = nn.ModuleList([
            ImageEncoderLayer(embedding_dim, num_heads, dropout)
            for _ in range(num_img_layers)
        ])
        
        # Graph Node Encoder
        self.graph_encoder = GraphNodeEncoder(
            embedding_dim=embedding_dim,
            num_layers=num_graph_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # Fusion Layers (Top-K + Gather)
        self.fusion_layers = nn.ModuleList([
            ROIFusionLayer(embedding_dim, num_heads, dropout)
            for _ in range(num_fusion_layers)
        ])
        
        # Edge Prediction Head
        if use_directional_head:
            # DirectionalEdgeHead: preserves spatial structure via cross-attention
            self.edge_head = DirectionalEdgeHead(
                embedding_dim=embedding_dim,
                geom_dim=geom_dim,
                hidden_dim=embedding_dim * 2,
                num_bins=num_bins,
                num_heads=directional_num_heads,
                dropout=dropout,
            )
        else:
            # Original ROIEdgeHead: mean pooling over patches
            self.edge_head = ROIEdgeHead(
                embedding_dim=embedding_dim,
                geom_dim=geom_dim,
                num_bins=num_bins,
                dropout=dropout,
            )
    
    def encode_image(
        self,
        basemap: torch.Tensor,
        coords: torch.Tensor,
        satdino_fmap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode basemap into patch tokens per node, optionally fused with SatDINO features.
        
        Modes:
        1. satdino_only=True: Use only SatDINO tokens (ignores basemap)
        2. use_satdino=True, satdino_only=False: Fuse basemap + SatDINO via concat+MLP
        3. use_satdino=False: Use only basemap tokens
        
        Args:
            basemap: (B, C, H, W) basemap tensor
            coords: (B, N, 2) node coordinates
            satdino_fmap: (B, C_s, H_f, W_f) optional SatDINO spatial feature map
                         Typically (B, 384, 14, 14) for vit_small
            
        Returns:
            img_tokens: (B, N, P, D) patch tokens
        """
        B = basemap.size(0)
        N = coords.size(1)
        
        # Mode 1: SatDINO only - use only SatDINO tokens, ignore basemap
        if self.satdino_only:
            if satdino_fmap is None:
                raise ValueError("satdino_only=True but satdino_fmap is None")
            # Extract SatDINO ROI features: (B, N, P, D)
            img_tokens = self.satdino_extractor(satdino_fmap, coords)
        else:
            # Extract ROI patches: (B, N, C, roi_size, roi_size)
            roi_patches = extract_roi_patches(
                basemap, coords,
                roi_size=self.roi_size,
                img_size=self.img_size,
            )
            
            # Embed patches (basemap branch): (B, N, P, D)
            img_tokens = self.roi_patch_embed(roi_patches)
            
            # Mode 2: Fuse basemap + SatDINO via concatenation + MLP
            if self.use_satdino and self.satdino_extractor is not None and satdino_fmap is not None:
                # Extract SatDINO ROI features: (B, N, P, D)
                satdino_tokens = self.satdino_extractor(satdino_fmap, coords)
                # Concatenation + MLP fusion: preserves information from both modalities
                # Concat: (B, N, P, D) + (B, N, P, D) -> (B, N, P, 2D)
                fused = torch.cat([img_tokens, satdino_tokens], dim=-1)
                # Project back: (B, N, P, 2D) -> (B, N, P, D)
                img_tokens = self.satdino_fusion(fused)
        
        # Process with image encoder (self-attention on patches)
        # Reshape: (B, N, P, D) -> (B*N, P, D)
        P = img_tokens.size(2)
        img_flat = img_tokens.view(B * N, P, -1)
        
        for layer in self.img_encoder:
            img_flat = layer(img_flat)
        
        # Reshape back: (B, N, P, D)
        img_tokens = img_flat.view(B, N, P, -1)
        
        return img_tokens
    
    def encode_graph(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Encode graph nodes.
        
        Args:
            coords: (B, N, 2) node coordinates
            
        Returns:
            graph_nodes: (B, N, D) node embeddings
        """
        return self.graph_encoder(coords)
    
    def fuse(
        self,
        img_tokens: torch.Tensor,
        graph_nodes: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse image tokens with visible graph nodes.
        
        Args:
            img_tokens: (B, N, P, D) patch tokens
            graph_nodes: (B, N, D) graph node embeddings
            topk_indices: (B, N, K) precomputed indices of K nearest visible nodes
            topk_valid_mask: (B, N, K) precomputed valid mask for topk
            
        Returns:
            fused_img: (B, N, P, D) fused patch tokens
        """
        # Apply fusion layers with precomputed topk indices
        fused_img = img_tokens
        for fusion_layer in self.fusion_layers:
            fused_img = fusion_layer(fused_img, graph_nodes, topk_indices, topk_valid_mask)
        
        return fused_img
    
    def forward(
        self,
        basemap: torch.Tensor,
        coords: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_geom: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_valid_mask: torch.Tensor,
        satdino_fmap: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.
        
        Args:
            basemap: (B, C, H, W) basemap tensor
            coords: (B, N, 2) node coordinates in [0, 1]
            src: (B, E) source node indices for edges
            dst: (B, E) destination node indices for edges
            edge_geom: (B, E, G) geometric edge features
            topk_indices: (B, N, K) precomputed indices of K nearest visible nodes
            topk_valid_mask: (B, N, K) precomputed valid mask for topk
            satdino_fmap: (B, C_s, H_f, W_f) optional SatDINO spatial feature map
                         Typically (B, 384, 14, 14) for vit_small. When provided and
                         use_satdino=True, fused with basemap features for semantic enrichment.
            
        Returns:
            pred: dict with 'reg' and optionally 'bin_logits'
        """
        # Encode image (with optional SatDINO fusion)
        img_tokens = self.encode_image(basemap, coords, satdino_fmap)
        
        # Encode graph
        graph_nodes = self.encode_graph(coords)
        
        # Fuse with precomputed topk indices
        fused_img = self.fuse(img_tokens, graph_nodes, topk_indices, topk_valid_mask)
        
        # Predict edges - different paths for different edge heads
        if self.use_directional_head:
            # DirectionalEdgeHead: pass patches directly for direction-aware aggregation
            # fused_img: (B, N, P, D) -> edge_head handles per-edge patch selection
            pred = self.edge_head(fused_img, src, dst, edge_geom)
        else:
            # ROIEdgeHead: aggregate patches to node embeddings first
            node_emb = self.edge_head.aggregate_patches(fused_img)
            pred = self.edge_head(node_emb, src, dst, edge_geom)
        
        return pred
    
    def get_fused_node_embeddings(
        self,
        basemap: torch.Tensor,
        coords: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_valid_mask: torch.Tensor,
        satdino_fmap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get fused node embeddings (for downstream use).
        
        Note: When use_directional_head=True, this returns mean-pooled embeddings
        for compatibility. For edge-specific features, use forward() instead.
        
        Args:
            basemap: (B, C, H, W) basemap tensor
            coords: (B, N, 2) node coordinates
            topk_indices: (B, N, K) precomputed indices of K nearest visible nodes
            topk_valid_mask: (B, N, K) precomputed valid mask for topk
            satdino_fmap: (B, C_s, H_f, W_f) optional SatDINO spatial feature map
            
        Returns:
            node_emb: (B, N, D) fused node embeddings
        """
        img_tokens = self.encode_image(basemap, coords, satdino_fmap)
        graph_nodes = self.encode_graph(coords)
        fused_img = self.fuse(img_tokens, graph_nodes, topk_indices, topk_valid_mask)
        
        if self.use_directional_head:
            # DirectionalEdgeHead doesn't have aggregate_patches, use mean pooling
            node_emb = fused_img.mean(dim=2)  # (B, N, D)
        else:
            node_emb = self.edge_head.aggregate_patches(fused_img)
        return node_emb
    
    def get_fused_patches(
        self,
        basemap: torch.Tensor,
        coords: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_valid_mask: torch.Tensor,
        satdino_fmap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get fused patch features (for direction-aware downstream use).
        
        This is useful when you want to access the full spatial structure
        of fused features, e.g., for DirectionalEdgeHead or visualization.
        
        Args:
            basemap: (B, C, H, W) basemap tensor
            coords: (B, N, 2) node coordinates
            topk_indices: (B, N, K) precomputed indices of K nearest visible nodes
            topk_valid_mask: (B, N, K) precomputed valid mask for topk
            satdino_fmap: (B, C_s, H_f, W_f) optional SatDINO spatial feature map
            
        Returns:
            fused_img: (B, N, P, D) fused patch features per node
        """
        img_tokens = self.encode_image(basemap, coords, satdino_fmap)
        graph_nodes = self.encode_graph(coords)
        fused_img = self.fuse(img_tokens, graph_nodes, topk_indices, topk_valid_mask)
        return fused_img


# ============================================================
# Loss Functions
# ============================================================

# ============================================================
# Metric Learning Components (Pairwise Ranking)
# ============================================================

def build_confusing_pairs_vectorized(
    src: torch.Tensor,
    eu_edges: torch.Tensor,
    gt_dist_edges: torch.Tensor,
    edge_valid: torch.Tensor,
    eu_epsilon: float = 0.05,
    gt_delta: float = 0.2,
    easy_ratio: float = 0.0,
    easy_gt_delta: float = 0.3,
) -> torch.Tensor:
    """
    Vectorized construction of mixed pairs for metric learning.
    
    Hard pairs: Euclidean distance similar, but GT distance very different.
    Easy pairs: GT distance different (optional, for maintaining baseline).
    
    Args:
        src: (B, E) Source node indices
        eu_edges: (B, E) Euclidean distances
        gt_dist_edges: (B, E) Ground Truth distances
        edge_valid: (B, E) Valid edge mask
        eu_epsilon: Threshold for "similar Euclidean distance" (hard pairs)
        gt_delta: Threshold for "different GT distance" (hard pairs)
        easy_ratio: Ratio of easy pairs relative to hard pairs (0 = disabled)
        easy_gt_delta: GT difference threshold for easy pairs
        
    Returns:
        batch_pairs: (N_pairs, 3) tensor where each row is [batch_idx, closer_edge_idx, farther_edge_idx]
    """
    B, E = src.shape
    device = src.device
    
    # Expand to (B, E, E) to compare all edges against all edges within the same sample
    
    # 1. Same Source Mask: (B, E, E)
    same_src_mask = src.unsqueeze(2) == src.unsqueeze(1)
    
    # 2. Valid Edge Mask: (B, E, E) - Both edges must be valid
    valid_mask = edge_valid.unsqueeze(2) & edge_valid.unsqueeze(1)
    
    # 3. Compute differences
    eu_diff = (eu_edges.unsqueeze(2) - eu_edges.unsqueeze(1)).abs()
    gt_diff = (gt_dist_edges.unsqueeze(2) - gt_dist_edges.unsqueeze(1)).abs()
    
    # 4. Order Mask: D_i < D_j (i is closer, j is farther)
    gt_order_mask = gt_dist_edges.unsqueeze(2) < gt_dist_edges.unsqueeze(1)
    
    # Base mask (same source, valid, ordered)
    base_mask = same_src_mask & valid_mask & gt_order_mask
    
    # ========== Hard Pairs ==========
    # Condition: Euclidean similar + GT different
    hard_mask = base_mask & (eu_diff < eu_epsilon) & (gt_diff > gt_delta)
    hard_pairs = torch.nonzero(hard_mask)
    
    # ========== Easy Pairs (optional) ==========
    if easy_ratio > 0:
        # Easy pairs: GT different, but Euclidean also different (normal cases)
        # This helps model maintain baseline: "when eu is different, gt is usually also different"
        easy_mask = base_mask & (gt_diff > easy_gt_delta) & (eu_diff >= eu_epsilon)
        easy_candidates = torch.nonzero(easy_mask)
        
        if easy_candidates.size(0) > 0:
            # Sample easy pairs based on hard pairs count
            num_hard = hard_pairs.size(0)
            num_easy_target = int(num_hard * easy_ratio)
            
            if num_easy_target > 0 and easy_candidates.size(0) > 0:
                # Random sampling
                num_easy = min(num_easy_target, easy_candidates.size(0))
                perm = torch.randperm(easy_candidates.size(0), device=device)[:num_easy]
                easy_pairs = easy_candidates[perm]
                
                # Combine hard and easy pairs
                if hard_pairs.size(0) > 0:
                    batch_pairs = torch.cat([hard_pairs, easy_pairs], dim=0)
                else:
                    batch_pairs = easy_pairs
                return batch_pairs
    
    return hard_pairs


def pairwise_margin_loss(
    pred_log_detour: torch.Tensor,
    eu_edges: torch.Tensor,
    pairs: torch.Tensor,
    margin: float = 0.1,
) -> torch.Tensor:
    """
    Compute Pairwise Margin Ranking Loss.
    
    Goal: pred_dist[closer] < pred_dist[farther] - margin
    
    Args:
        pred_log_detour: (B, E) Model predicted log_detour
        eu_edges: (B, E) Euclidean distances for edges
        pairs: (N, 3) [batch_idx, closer_idx, farther_idx]
        margin: Margin for ranking loss
        
    Returns:
        Margin ranking loss
    """
    if pairs.size(0) == 0:
        return torch.tensor(0.0, device=pred_log_detour.device, requires_grad=True)
    
    # 1. Convert log detour to predicted physical distance
    # pred_dist = exp(log_detour) * euclidean_dist
    pred_dist = torch.exp(pred_log_detour) * eu_edges
    
    # 2. Extract values for pairs
    b_idx, close_idx, far_idx = pairs[:, 0], pairs[:, 1], pairs[:, 2]
    
    score_closer = pred_dist[b_idx, close_idx]
    score_farther = pred_dist[b_idx, far_idx]
    
    # 3. Compute Margin Ranking Loss
    # PyTorch: loss(x1, x2, y) = max(0, -y * (x1 - x2) + margin)
    # With y=1, x1=score_farther, x2=score_closer:
    # loss = max(0, -(farther - closer) + margin) = max(0, closer - farther + margin)
    # If closer < farther - margin (correct prediction with sufficient margin), loss is 0
    
    target = torch.ones_like(score_closer)
    loss = F.margin_ranking_loss(score_farther, score_closer, target, margin=margin)
    
    return loss


def listnet_ranking_loss(
    pred_dist: torch.Tensor,
    gt_dist: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_valid: torch.Tensor,
    num_nodes: int,
    temperature: float = 0.1,
) -> torch.Tensor:
    """
    ListNet Ranking Loss computed per source node.
    
    For each source node i, ranks all its outgoing edges (i->j) separately,
    then computes KL divergence between predicted and ground truth rankings.
    
    This is more meaningful than ranking all edges together because:
    - We want to learn the relative ordering of neighbors for each node
    - Comparing edges from different source nodes is not meaningful
    
    Args:
        pred_dist: (B, E) predicted distances (NOT log-detour, but actual distances)
        gt_dist: (B, E) ground truth distances
        src: (B, E) source node indices
        dst: (B, E) destination node indices
        edge_valid: (B, E) valid edge mask
        num_nodes: number of nodes N
        temperature: softmax temperature (smaller = sharper distribution)
    
    Returns:
        Average KL divergence loss across all source nodes with valid edges
    """
    B, E = pred_dist.shape
    N = num_nodes
    device = pred_dist.device
    dtype = pred_dist.dtype
    
    if edge_valid.sum() == 0:
        return pred_dist.sum() * 0.0
    
    # 1. Convert to dense matrices (B, N, N)
    # Invalid positions filled with inf (will become 0 after softmax of -dist)
    pred_dense = torch.full((B, N, N), float('inf'), device=device, dtype=dtype)
    gt_dense = torch.full((B, N, N), float('inf'), device=device, dtype=dtype)
    
    # Build batch index
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(src)
    
    # Fill valid edges only
    valid_b = batch_idx[edge_valid]
    valid_s = src[edge_valid]
    valid_d = dst[edge_valid]
    pred_dense[valid_b, valid_s, valid_d] = pred_dist[edge_valid]
    gt_dense[valid_b, valid_s, valid_d] = gt_dist[edge_valid]
    
    # 2. Create mask for valid edges (B, N, N)
    valid_mask = torch.zeros((B, N, N), device=device, dtype=torch.bool)
    valid_mask[valid_b, valid_s, valid_d] = True
    
    # 3. Distance -> Score (negate, smaller distance = higher score)
    pred_score = -pred_dense
    gt_score = -gt_dense
    
    # Mask invalid with -inf for softmax
    pred_score[~valid_mask] = float('-inf')
    gt_score[~valid_mask] = float('-inf')
    
    # 4. Softmax per source node (along dim=-1, the neighbor dimension)
    pred_prob = F.softmax(pred_score / temperature, dim=-1)
    gt_prob = F.softmax(gt_score / temperature, dim=-1)
    
    # 5. Compute KL divergence per row (per source node)
    eps = 1e-10
    kl_per_row = (gt_prob * (torch.log(gt_prob + eps) - torch.log(pred_prob + eps))).sum(dim=-1)  # (B, N)
    
    # 6. Only average over source nodes that have at least 2 valid outgoing edges
    # (ranking makes sense only with 2+ edges to compare)
    valid_src_count = valid_mask.sum(dim=-1)  # (B, N)
    valid_src_mask = valid_src_count >= 2  # (B, N)
    
    if valid_src_mask.sum() == 0:
        return pred_dist.sum() * 0.0
    
    return kl_per_row[valid_src_mask].mean()


def roi_mem_loss(
    pred: Dict[str, torch.Tensor],
    target_reg: torch.Tensor,
    mask: torch.Tensor,
    num_bins: int = 16,
    bin_min: float = 0.0,
    bin_max: float = 4.0,
    lambda_reg: float = 1.0,
    lambda_cls: float = 1.0,
    # Ranking loss parameters (optional)
    eu_edges: Optional[torch.Tensor] = None,
    gt_dist_edges: Optional[torch.Tensor] = None,
    src: Optional[torch.Tensor] = None,
    dst: Optional[torch.Tensor] = None,
    num_nodes: int = 0,
    ranking_loss_weight: float = 0.0,
    ranking_temperature: float = 0.1,
    # Pairwise metric learning parameters (optional)
    pairwise_loss_weight: float = 0.0,
    pairwise_pairs: Optional[torch.Tensor] = None,
    pairwise_margin: float = 0.1,
    return_components: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    MEM loss computed only on masked edges, with optional ranking and pairwise losses.

    Args:
        pred["reg"]: (B,E) predicted log-detour
        pred["bin_logits"]: (B,E,num_bins) optional bin classification logits
        target_reg: (B,E) log-detour ground truth
        mask: (B,E) bool where True means valid edge (needs prediction)
        lambda_reg: weight for regression loss (Smooth L1)
        lambda_cls: weight for classification loss (Cross Entropy)
        eu_edges: (B,E) Euclidean distances for edges (for ranking loss)
        gt_dist_edges: (B,E) ground truth actual distances (for ranking loss)
        src: (B,E) source node indices (for per-source ranking loss)
        dst: (B,E) destination node indices (for per-source ranking loss)
        num_nodes: number of nodes N (for per-source ranking loss)
        ranking_loss_weight: weight for ListNet ranking loss (0 = disabled)
        ranking_temperature: temperature for ListNet softmax
        pairwise_loss_weight: weight for Pairwise Margin Ranking loss (0 = disabled)
        pairwise_pairs: (N, 3) confusing pairs [batch_idx, closer_idx, farther_idx]
        pairwise_margin: margin for pairwise ranking loss
        return_components: if True, return dict with individual loss components
        
    Returns:
        If return_components=False: total weighted loss (Tensor)
        If return_components=True: dict with keys 'total', 'reg', 'cls', 'rank', 'pairwise'
    """
    # Initialize loss components dict
    components = {
        'total': None,
        'reg': torch.tensor(0.0, device=pred["reg"].device),
        'cls': torch.tensor(0.0, device=pred["reg"].device),
        'rank': torch.tensor(0.0, device=pred["reg"].device),
        'pairwise': torch.tensor(0.0, device=pred["reg"].device),
    }
    
    # If no valid edges, return a zero that still has grad_fn to avoid backward() error
    # Using pred["reg"].sum() * 0.0 maintains the gradient chain
    if mask.sum() == 0:
        zero_loss = pred["reg"].sum() * 0.0
        if return_components:
            components['total'] = zero_loss
            return components
        return zero_loss

    device = target_reg.device
    
    # Regression loss
    reg_pred = pred["reg"][mask]
    reg_tgt = target_reg[mask]
    loss_reg = F.smooth_l1_loss(reg_pred, reg_tgt, reduction='mean')
    components['reg'] = loss_reg

    loss = lambda_reg * loss_reg

    if "bin_logits" in pred and pred["bin_logits"] is not None and num_bins > 0 and lambda_cls > 0:
        # Bin classification (optional stabilizer)
        edges = torch.linspace(bin_min, bin_max, steps=num_bins + 1, device=device)
        bin_idx = torch.bucketize(reg_tgt.clamp(bin_min, bin_max - 1e-6), edges) - 1
        bin_idx = bin_idx.clamp(0, num_bins - 1)
        logits = pred["bin_logits"][mask]
        loss_bin = F.cross_entropy(logits, bin_idx, reduction='mean')
        components['cls'] = loss_bin
        loss = loss + lambda_cls * loss_bin

    # Ranking loss (optional) - helps model learn correct ordering of distances per source node
    if ranking_loss_weight > 0 and eu_edges is not None and gt_dist_edges is not None:
        if src is None or dst is None or num_nodes == 0:
            raise ValueError("src, dst, and num_nodes are required for ranking loss")
        # Restore predicted distance: pred_dist = exp(pred_log_detour) * euclidean_dist
        pred_dist = torch.exp(pred["reg"]) * eu_edges
        loss_rank = listnet_ranking_loss(
            pred_dist, gt_dist_edges, src, dst, mask, num_nodes, ranking_temperature
        )
        components['rank'] = loss_rank
        loss = loss + ranking_loss_weight * loss_rank

    # Pairwise metric learning loss (optional) - focuses on confusing pairs
    if pairwise_loss_weight > 0 and pairwise_pairs is not None and eu_edges is not None:
        loss_pair = pairwise_margin_loss(
            pred["reg"], eu_edges, pairwise_pairs, margin=pairwise_margin
        )
        components['pairwise'] = loss_pair
        loss = loss + pairwise_loss_weight * loss_pair

    if return_components:
        components['total'] = loss
        return components
    
    return loss


# ============================================================
# Fast GPU-based Ranking Evaluation Metrics
# ============================================================

def sparse_to_dense(src, dst, values, batch_size, num_nodes, fill_value=float('inf'), edge_valid=None):
    """
    Convert sparse edge data to dense matrix (B, N, N).
    
    Args:
        src: (B, E) source node indices
        dst: (B, E) destination node indices
        values: (B, E) edge values (distances)
        batch_size: batch size B
        num_nodes: number of nodes N
        fill_value: fill value for invalid edges (use inf for min operations)
        edge_valid: (B, E) optional valid edge mask. If provided, only valid edges
                    are written to dense matrix and mask.
        
    Returns:
        dense_matrix: (B, N, N)
        mask: (B, N, N) indicating valid edges
    """
    device = src.device
    dtype = values.dtype
    
    # Initialize dense matrix
    dense = torch.full((batch_size, num_nodes, num_nodes), fill_value, device=device, dtype=dtype)
    
    # Build batch index: (B, E) -> 0,0,0...; 1,1,1...
    batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand_as(src)
    
    # Create mask: valid filled positions are True
    mask = torch.zeros((batch_size, num_nodes, num_nodes), device=device, dtype=torch.bool)
    
    if edge_valid is None:
        # No edge_valid provided: write all edges (original behavior)
        dense[batch_idx, src, dst] = values
        mask[batch_idx, src, dst] = True
    else:
        # Only write valid edges to avoid polluting mask with padding edges
        dense[batch_idx[edge_valid], src[edge_valid], dst[edge_valid]] = values[edge_valid]
        mask[batch_idx[edge_valid], src[edge_valid], dst[edge_valid]] = True
    
    return dense, mask


def fast_spearman_rank_correlation(preds, targets, mask):
    """
    Compute Spearman correlation on GPU in parallel.
    Spearman = Pearson(Rank(preds), Rank(targets))
    
    Args:
        preds: (B, N, N) predicted distance matrix (contains inf for invalid)
        targets: (B, N, N) ground truth distance matrix (contains inf for invalid)
        mask: (B, N, N) valid edge mask
        
    Returns:
        avg_correlation: scalar tensor
        std_correlation: scalar tensor
        num_valid: number of valid nodes
    """
    # 1. Compute ranks (0, 1, 2, ...)
    rank_preds = preds.argsort(dim=-1).argsort(dim=-1).float()
    rank_targets = targets.argsort(dim=-1).argsort(dim=-1).float()
    
    # 2. Apply mask, only keep valid neighbors
    mask_f = mask.float()
    num_valid = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, N, 1)
    
    # Compute mean
    pred_mean = (rank_preds * mask_f).sum(dim=-1, keepdim=True) / num_valid
    target_mean = (rank_targets * mask_f).sum(dim=-1, keepdim=True) / num_valid
    
    # Center the data
    pred_diff = (rank_preds - pred_mean) * mask_f
    target_diff = (rank_targets - target_mean) * mask_f
    
    # Compute covariance (numerator)
    cov = (pred_diff * target_diff).sum(dim=-1)  # (B, N)
    
    # Compute std product (denominator)
    pred_var = (pred_diff ** 2).sum(dim=-1)
    target_var = (target_diff ** 2).sum(dim=-1)
    denominator = torch.sqrt(pred_var * target_var).clamp_min(1e-8)
    
    # Correlation coefficient
    corr = cov / denominator  # (B, N)
    
    # Filter invalid nodes (nodes with < 2 valid neighbors)
    valid_nodes_mask = (mask_f.sum(dim=-1) > 1)  # (B, N)
    
    if valid_nodes_mask.sum() == 0:
        return torch.tensor(0.0, device=preds.device), torch.tensor(0.0, device=preds.device), 0
    
    valid_corrs = corr[valid_nodes_mask]
    # Filter NaN values
    valid_corrs = valid_corrs[~torch.isnan(valid_corrs)]
    
    if valid_corrs.numel() == 0:
        return torch.tensor(0.0, device=preds.device), torch.tensor(0.0, device=preds.device), 0
    
    avg_corr = valid_corrs.mean()
    std_corr = valid_corrs.std() if valid_corrs.numel() > 1 else torch.tensor(0.0, device=preds.device)
    
    return avg_corr, std_corr, valid_corrs.numel()


def fast_topk_accuracy(pred_dense, gt_dense, mask, k=5):
    """
    GPU parallel Top-K Hit Rate computation.
    
    Args:
        pred_dense: (B, N, N) predicted distance matrix
        gt_dense: (B, N, N) ground truth distance matrix
        mask: (B, N, N) valid edge mask
        k: number of top neighbors to consider
        
    Returns:
        accuracy: scalar tensor (percentage)
    """
    B, N, _ = pred_dense.shape
    device = pred_dense.device
    
    # Count valid neighbors per node
    num_valid_neighbors = mask.sum(dim=-1)  # (B, N)
    
    # Only evaluate nodes with at least k valid neighbors
    valid_nodes = num_valid_neighbors >= k  # (B, N)
    
    if valid_nodes.sum() == 0:
        return torch.tensor(0.0, device=device)
    
    # 1. Find predicted Top-K indices (smallest distances)
    _, pred_indices = torch.topk(pred_dense, k=k, dim=-1, largest=False)  # (B, N, k)
    
    # 2. Find ground truth Top-K indices
    _, gt_indices = torch.topk(gt_dense, k=k, dim=-1, largest=False)  # (B, N, k)
    
    # 3. Compute intersection (Hit Rate)
    target_mask = torch.zeros_like(pred_dense, dtype=torch.bool)  # (B, N, N)
    target_mask.scatter_(2, gt_indices, True)
    
    # Check if pred_indices fall in target_mask
    hits = torch.gather(target_mask, 2, pred_indices)  # (B, N, k)
    
    # Count hits per node
    hits_count = hits.sum(dim=-1).float()  # (B, N)
    topk_acc = hits_count / k  # (B, N)
    
    # Only average over valid nodes
    avg_acc = topk_acc[valid_nodes].mean() * 100
    
    return avg_acc


def compute_ranking_metrics_fast(
    pred_log_detour: torch.Tensor,
    eu_edges: torch.Tensor,
    gt_dist_edges: torch.Tensor,
    edge_valid: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    num_nodes: int,
) -> dict:
    """
    Fast GPU-based ranking metrics computation.
    
    Converts sparse edge data to dense matrices and uses vectorized
    PyTorch operations instead of Python loops.
    
    Args:
        pred_log_detour: (B, E) model predicted log-detour
        eu_edges: (B, E) Euclidean distance for edges
        gt_dist_edges: (B, E) ground truth actual distance for edges
        edge_valid: (B, E) valid edge mask
        src: (B, E) source node indices
        dst: (B, E) destination node indices
        num_nodes: number of nodes N
        
    Returns:
        dict with all ranking metrics
    """
    # 1. Convert log-detour to predicted actual distance
    pred_detour_ratio = torch.exp(pred_log_detour)
    pred_dist = pred_detour_ratio * eu_edges
    
    # 2. Get batch size
    B = src.shape[0]
    
    # 3. Set invalid edges to inf
    pred_vals = pred_dist.clone()
    pred_vals[~edge_valid] = float('inf')
    
    gt_vals = gt_dist_edges.clone()
    gt_vals[~edge_valid] = float('inf')
    
    eu_vals = eu_edges.clone()
    eu_vals[~edge_valid] = float('inf')
    
    # 4. Convert to dense matrices (pass edge_valid to avoid polluting mask with padding edges)
    pred_dense, mask = sparse_to_dense(src, dst, pred_vals, B, num_nodes, edge_valid=edge_valid)
    gt_dense, _ = sparse_to_dense(src, dst, gt_vals, B, num_nodes, edge_valid=edge_valid)
    eu_dense, _ = sparse_to_dense(src, dst, eu_vals, B, num_nodes, edge_valid=edge_valid)
    
    # 5. Compute Spearman correlations
    spearman_model, spearman_model_std, num_valid_model = fast_spearman_rank_correlation(pred_dense, gt_dense, mask)
    spearman_eu, spearman_eu_std, num_valid_eu = fast_spearman_rank_correlation(eu_dense, gt_dense, mask)
    
    # 6. Compute Top-K accuracy (K=3, 5)
    top3_model = fast_topk_accuracy(pred_dense, gt_dense, mask, k=3)
    top3_eu = fast_topk_accuracy(eu_dense, gt_dense, mask, k=3)
    
    top5_model = fast_topk_accuracy(pred_dense, gt_dense, mask, k=5)
    top5_eu = fast_topk_accuracy(eu_dense, gt_dense, mask, k=5)
    
    # Convert to Python floats
    spearman_model_val = spearman_model.item()
    spearman_eu_val = spearman_eu.item()
    
    results = {
        'spearman_model': spearman_model_val,
        'spearman_euclidean': spearman_eu_val,
        'spearman_model_std': spearman_model_std.item(),
        'spearman_euclidean_std': spearman_eu_std.item(),
        'ranking_improvement': (spearman_model_val - spearman_eu_val) / max(abs(spearman_eu_val), 1e-6) * 100,
        'num_valid_nodes': num_valid_model,
        
        'topk3_model': top3_model.item(),
        'topk3_euclidean': top3_eu.item(),
        'topk3_improvement': (top3_model.item() - top3_eu.item()),
        
        'topk5_model': top5_model.item(),
        'topk5_euclidean': top5_eu.item(),
        'topk5_improvement': (top5_model.item() - top5_eu.item()),
    }
    
    return results


# ============================================================
# Simplified SatDINO Edge Prediction Model
# ============================================================
# A much simpler architecture that:
# 1. Extracts ROI patches from SatDINO feature map per node
# 2. Applies self-attention within each ROI's patches
# 3. Bilinear samples node center feature
# 4. Uses MLP to predict edge log-detour
# ============================================================

class SatDINOROIPatchExtractor(nn.Module):
    """
    Extract ROI patches from SatDINO feature map for each node.
    
    SatDINO produces 14x14 spatial features for images.
    For each node, we extract a grid of patches centered at the node position.
    
    Anti-overfitting features:
    - Instance Normalization: Normalizes each sample's features independently,
      removing global style/lighting fingerprints that could leak map identity.
    """
    
    def __init__(
        self,
        satdino_dim: int = 384,
        roi_grid_size: int = 7,
        img_size: int = 128,
        fmap_size: int = 14,
        # Anti-overfitting parameters
        use_instance_norm: bool = True,
    ):
        """
        Args:
            satdino_dim: SatDINO feature dimension (384 for vit_small)
            roi_grid_size: Grid size for ROI patches (7 = 7x7 = 49 patches to match ~7x7 ROI in 14x14 fmap)
            img_size: Original image size in pixels (128)
            fmap_size: SatDINO feature map spatial size (14)
            use_instance_norm: If True, apply instance normalization to remove global style
        """
        super().__init__()
        
        self.satdino_dim = satdino_dim
        self.roi_grid_size = roi_grid_size
        self.num_patches = roi_grid_size ** 2  # 16
        self.img_size = img_size
        self.fmap_size = fmap_size
        self.use_instance_norm = use_instance_norm
        
        # ROI span in feature map coordinates
        # ROI 64x64 in 128x128 image -> 7x7 in 14x14 feature map
        # We sample roi_grid_size x roi_grid_size points within this area
        self.roi_span_fmap = (64.0 / img_size) * fmap_size  # ~7 for 64/128*14
        
        # Positional embedding for patches within ROI
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, satdino_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def forward(
        self,
        satdino_fmap: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract ROI patches from SatDINO feature map.
        
        Args:
            satdino_fmap: (B, C, H_f, W_f) SatDINO spatial feature map
                         Typically (B, 384, 14, 14)
            coords: (B, N, 2) node coordinates in [0, 1]
                   Using IMAGE coordinate convention: coords[..., 0] = row (H), coords[..., 1] = col (W)
        
        Returns:
            patches: (B, N, P, D) extracted patches with positional embedding
            patch_positions: (B, N, P, 2) normalized positions of patches in [0, 1]
        """
        B, C, H_f, W_f = satdino_fmap.shape
        N = coords.size(1)
        device = satdino_fmap.device
        dtype = satdino_fmap.dtype
        
        G = self.roi_grid_size
        
        # Build sampling grid for ROI
        # Sample at patch centers within ROI span
        # For G=4, sample at positions: -1.5, -0.5, 0.5, 1.5 (relative to center, in patch units)
        half_span = self.roi_span_fmap / 2.0  # ~3.5 patches
        
        # Offsets in feature map coordinates (centered at 0)
        # We want G evenly spaced points within [-half_span, half_span]
        offsets_1d = torch.linspace(-half_span + half_span/G, half_span - half_span/G, G, 
                                     device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(offsets_1d, offsets_1d, indexing='ij')  # (G, G)
        offsets_grid = torch.stack([grid_y, grid_x], dim=-1)  # (G, G, 2)
        offsets_flat = offsets_grid.view(1, 1, self.num_patches, 2)  # (1, 1, P, 2)
        
        # Convert node coords to feature map coordinates
        # coords in [0, 1] -> feature map in [0, H_f-1] for align_corners=True
        node_fmap_pos = coords * (self.fmap_size - 1)  # (B, N, 2)
        node_fmap_pos = node_fmap_pos.unsqueeze(2)  # (B, N, 1, 2)
        
        # Sample positions: node center + offsets
        sample_fmap_pos = node_fmap_pos + offsets_flat  # (B, N, P, 2)
        
        # Convert to grid_sample coordinates [-1, 1]
        # align_corners=True: coordinate 0 -> -1, coordinate (size-1) -> 1
        grid_x = sample_fmap_pos[..., 1] / (W_f - 1) * 2.0 - 1.0  # W direction
        grid_y = sample_fmap_pos[..., 0] / (H_f - 1) * 2.0 - 1.0  # H direction
        grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, N, P, 2)
        
        # Reshape for grid_sample: (B, N*P, 1, 2)
        grid_flat = grid.view(B, N * self.num_patches, 1, 2)
        
        # Sample from feature map
        # Output: (B, C, N*P, 1)
        sampled = F.grid_sample(
            satdino_fmap,
            grid_flat,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )
        
        # Reshape: (B, C, N*P, 1) -> (B, N, P, C)
        sampled = sampled.squeeze(-1)  # (B, C, N*P)
        sampled = sampled.view(B, C, N, self.num_patches)  # (B, C, N, P)
        patches = sampled.permute(0, 2, 3, 1)  # (B, N, P, C)
        
        # [Anti-overfitting] Instance Normalization: normalize per sample
        # This removes global style/lighting fingerprints that could leak map identity
        # Each sample is normalized independently, so the model sees relative patterns
        # instead of absolute feature values that could identify specific maps
        if self.use_instance_norm:
            # Compute per-sample mean and std across all patches and dimensions
            # patches: (B, N, P, C) -> compute stats over (N, P, C) for each batch item
            mean = patches.mean(dim=(1, 2, 3), keepdim=True)  # (B, 1, 1, 1)
            std = patches.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)  # (B, 1, 1, 1)
            patches = (patches - mean) / std
        
        # Add positional embedding
        patches = patches + self.pos_embed
        
        # Return patch positions in normalized [0, 1] for later bilinear sampling
        patch_positions = sample_fmap_pos / (self.fmap_size - 1)  # (B, N, P, 2)
        
        return patches, patch_positions


class ROISelfAttention(nn.Module):
    """
    Self-attention within ROI patches.
    
    Each node's ROI patches attend to each other independently.
    This allows patches to share context within the ROI.
    """
    
    def __init__(
        self,
        dim: int = 384,
        num_layers: int = 2,
        num_heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
    ):
        """
        Args:
            dim: Feature dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            mlp_ratio: MLP hidden dim ratio
        """
        super().__init__()
        
        self.dim = dim
        self.num_layers = num_layers
        
        # Use standard TransformerEncoderLayer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Apply self-attention within each node's ROI patches.
        
        Args:
            patches: (B, N, P, D) ROI patches per node
            
        Returns:
            patches: (B, N, P, D) attention-enhanced patches
        """
        B, N, P, D = patches.shape
        
        # Reshape: (B, N, P, D) -> (B*N, P, D)
        x = patches.view(B * N, P, D)
        
        # Apply transformer
        x = self.transformer(x)
        
        # Final layer norm
        x = self.norm(x)
        
        # Reshape back: (B*N, P, D) -> (B, N, P, D)
        x = x.view(B, N, P, D)
        
        return x


class NodeFeatureExtractor(nn.Module):
    """
    Extract node features by bilinear sampling at node center position.
    
    After ROI patches have been processed by self-attention,
    we sample the feature at the exact node position using bilinear interpolation.
    """
    
    def __init__(
        self,
        dim: int = 384,
        roi_grid_size: int = 7,
    ):
        """
        Args:
            dim: Feature dimension
            roi_grid_size: ROI grid size (for reshaping patches to 2D grid)
        """
        super().__init__()
        
        self.dim = dim
        self.roi_grid_size = roi_grid_size
        
        # Optional projection layer
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
    
    def forward(
        self,
        patches: torch.Tensor,
        patch_positions: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract node features via bilinear sampling.
        
        Args:
            patches: (B, N, P, D) attention-enhanced ROI patches
            patch_positions: (B, N, P, 2) normalized positions of patches in [0, 1]
            coords: (B, N, 2) node coordinates in [0, 1]
            
        Returns:
            node_features: (B, N, D) features at node positions
        """
        B, N, P, D = patches.shape
        G = self.roi_grid_size
        device = patches.device
        
        # Reshape patches to 2D grid: (B, N, P, D) -> (B*N, D, G, G)
        patches_2d = patches.view(B * N, G, G, D).permute(0, 3, 1, 2)  # (B*N, D, G, G)
        
        # Get patch grid bounds for coordinate mapping
        # patch_positions: (B, N, P, 2) contains actual positions of patches
        # We need to map node coords to the local grid coordinate system
        
        # Reshape patch_positions to (B*N, G, G, 2)
        patch_pos_2d = patch_positions.view(B * N, G, G, 2)
        
        # Get the bounds of the patch grid
        # min and max across the G*G patches
        patch_pos_flat = patch_pos_2d.view(B * N, G * G, 2)
        pos_min = patch_pos_flat.min(dim=1, keepdim=True).values  # (B*N, 1, 2)
        pos_max = patch_pos_flat.max(dim=1, keepdim=True).values  # (B*N, 1, 2)
        
        # Map node coords to local grid coords [-1, 1]
        node_coords_flat = coords.view(B * N, 2)  # (B*N, 2)
        
        # Normalize to [-1, 1] within the patch grid bounds
        # coords_local = (coords - pos_min) / (pos_max - pos_min) * 2 - 1
        pos_range = (pos_max - pos_min).squeeze(1).clamp_min(1e-6)  # (B*N, 2)
        pos_min_sq = pos_min.squeeze(1)  # (B*N, 2)
        
        coords_local = (node_coords_flat - pos_min_sq) / pos_range * 2.0 - 1.0  # (B*N, 2)
        
        # grid_sample expects (x, y) = (W, H), our coords are (row, col) = (H, W)
        # So swap: grid[..., 0] = col (W), grid[..., 1] = row (H)
        grid = torch.stack([coords_local[:, 1], coords_local[:, 0]], dim=-1)  # (B*N, 2)
        grid = grid.view(B * N, 1, 1, 2)  # (B*N, 1, 1, 2)
        
        # Bilinear sample
        sampled = F.grid_sample(
            patches_2d,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )  # (B*N, D, 1, 1)
        
        # Reshape: (B*N, D, 1, 1) -> (B, N, D)
        node_features = sampled.view(B, N, D)
        
        # Project
        node_features = self.proj(node_features)
        
        return node_features


class SimpleEdgeHead(nn.Module):
    """
    Simple MLP head for edge prediction.
    
    Takes node pair features and geometric features to predict log-detour.
    """
    
    def __init__(
        self,
        dim: int = 384,
        geom_dim: int = 5,
        hidden_dim: int = 256,
        num_bins: int = 16,
        dropout: float = 0.1,
    ):
        """
        Args:
            dim: Node feature dimension
            geom_dim: Geometric feature dimension (dx, dy, log_de, dir_sin, dir_cos)
            hidden_dim: MLP hidden dimension
            num_bins: Number of bins for optional classification head
            dropout: Dropout rate
        """
        super().__init__()
        
        self.num_bins = num_bins
        
        # Input: [hi, hj, |hi-hj|, edge_geom] = 3*dim + geom_dim
        input_dim = dim * 3 + geom_dim
        
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Regression head
        self.reg_head = nn.Linear(hidden_dim, 1)
        
        # Optional classification head
        self.bin_head = nn.Linear(hidden_dim, num_bins) if num_bins > 0 else None
    
    def forward(
        self,
        node_features: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_geom: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Predict edge log-detour.
        
        Args:
            node_features: (B, N, D) node features
            src: (B, E) source node indices
            dst: (B, E) destination node indices
            edge_geom: (B, E, G) geometric edge features
            
        Returns:
            pred: dict with 'reg' and optionally 'bin_logits'
        """
        B, N, D = node_features.shape
        _, E = src.shape
        
        # Gather source and destination features
        hi = node_features.gather(1, src.unsqueeze(-1).expand(-1, -1, D))  # (B, E, D)
        hj = node_features.gather(1, dst.unsqueeze(-1).expand(-1, -1, D))  # (B, E, D)
        
        # Build edge features
        x = torch.cat([hi, hj, (hi - hj).abs(), edge_geom], dim=-1)
        
        # MLP
        h = self.backbone(x)
        
        # Predictions
        out = {"reg": self.reg_head(h).squeeze(-1)}  # (B, E)
        
        if self.bin_head is not None:
            out["bin_logits"] = self.bin_head(h)  # (B, E, num_bins)
        
        return out


class SimpleSatDINOEdgeModel(nn.Module):
    """
    Simplified SatDINO-based Edge Prediction Model.
    
    Architecture:
        1. Extract ROI patches from SatDINO feature map per node
        2. Apply self-attention within each ROI's patches
        3. Either:
           a) Bilinear sample at node center -> MLP (default)
           b) Direction-aware cross-attention -> MLP (use_directional_head=True)
        4. MLP predicts edge log-detour from node pair features
    
    This is much simpler than ROIPatchPretrainModel:
    - No GraphEncoder (coordinate-based self-attention)
    - No FusionLayers (cross-modal attention)
    - No ImageEncoder (global image self-attention)
    - Only local ROI self-attention + MLP/DirectionalHead
    
    Edge Head Options:
        - SimpleEdgeHead (default): Bilinear sample at node center -> MLP
        - DirectionalEdgeHead: Cross-attention with edge direction as query
          This preserves spatial information by dynamically aggregating patches
          based on edge direction (where to look for obstacles).
    """
    
    def __init__(
        self,
        # SatDINO parameters
        satdino_dim: int = 384,
        fmap_size: int = 14,
        img_size: int = 128,
        roi_grid_size: int = 7,
        # Model parameters
        embedding_dim: int = 256,
        num_attn_layers: int = 2,
        num_heads: int = 6,
        dropout: float = 0.1,
        # Edge prediction
        geom_dim: int = 5,
        num_bins: int = 16,
        # Directional edge head (new)
        use_directional_head: bool = False,  # If True, use DirectionalEdgeHead
        directional_num_heads: int = 4,  # Attention heads for DirectionalEdgeHead
        # Feature mode for improved generalization
        feature_mode: str = 'relative',  # 'full', 'relative', 'diff_only', 'symmetric'
        # Anti-overfitting parameters
        use_instance_norm: bool = True,  # Instance norm on SatDINO features
        feature_dropout: float = 0.4,  # Dropout after input projection (high to prevent fingerprint learning)
    ):
        """
        Args:
            satdino_dim: SatDINO feature dimension (384 for vit_small)
            fmap_size: SatDINO feature map spatial size (14)
            img_size: Original image size (128)
            roi_grid_size: ROI patch grid size (7 = 7x7 = 49 patches to match ~7x7 ROI in 14x14 fmap)
            embedding_dim: Internal embedding dimension
            num_attn_layers: Number of self-attention layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            geom_dim: Geometric feature dimension
            num_bins: Number of classification bins (0 to disable)
            use_directional_head: If True, use DirectionalEdgeHead for direction-aware aggregation
            directional_num_heads: Number of attention heads for DirectionalEdgeHead
            feature_mode: Feature combination mode for edge prediction (only for DirectionalEdgeHead)
                - 'full': [hi, hj, |hi-hj|, geom] - original, may overfit
                - 'relative': [hi-hj, hi+hj, geom] - only relative relations, better generalization
                - 'diff_only': [|hi-hj|, geom] - simplest, may lose direction info
                - 'symmetric': [|hi-hj|, hi+hj, hi*hj, geom] - rich but no absolute values
            use_instance_norm: If True, apply instance normalization on SatDINO features
                to remove global style/lighting fingerprints that could leak map identity.
            feature_dropout: High dropout rate (0.3-0.5) on input features to prevent
                the model from relying on specific "fingerprint dimensions".
        """
        super().__init__()
        
        self.satdino_dim = satdino_dim
        self.embedding_dim = embedding_dim
        self.roi_grid_size = roi_grid_size
        self.use_directional_head = use_directional_head
        
        # 1. ROI Patch Extractor with optional instance normalization
        self.patch_extractor = SatDINOROIPatchExtractor(
            satdino_dim=satdino_dim,
            roi_grid_size=roi_grid_size,
            img_size=img_size,
            fmap_size=fmap_size,
            use_instance_norm=use_instance_norm,
        )
        
        # 2. Optional projection if embedding_dim != satdino_dim
        # Added high dropout to prevent fingerprint learning
        self.input_proj = None
        if embedding_dim != satdino_dim:
            proj_layers = [
                nn.Linear(satdino_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
            ]
            if feature_dropout > 0:
                proj_layers.append(nn.Dropout(feature_dropout))
            self.input_proj = nn.Sequential(*proj_layers)
        
        # 3. ROI Self-Attention
        self.roi_attention = ROISelfAttention(
            dim=embedding_dim,
            num_layers=num_attn_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # 4. Node Feature Extractor (only needed for non-directional mode)
        self.node_extractor = None
        if not use_directional_head:
            self.node_extractor = NodeFeatureExtractor(
                dim=embedding_dim,
                roi_grid_size=roi_grid_size,
            )
        
        # 5. Edge Prediction Head
        if use_directional_head:
            # DirectionalEdgeHead: preserves spatial structure via cross-attention
            self.edge_head = DirectionalEdgeHead(
                embedding_dim=embedding_dim,
                geom_dim=geom_dim,
                hidden_dim=embedding_dim * 2,
                num_bins=num_bins,
                num_heads=directional_num_heads,
                dropout=dropout,
                feature_mode=feature_mode,  # Control feature combination for generalization
            )
        else:
            # Original SimpleEdgeHead: bilinear sample -> MLP
            self.edge_head = SimpleEdgeHead(
                dim=embedding_dim,
                geom_dim=geom_dim,
                hidden_dim=embedding_dim * 2,
                num_bins=num_bins,
                dropout=dropout,
            )
    
    def forward(
        self,
        satdino_fmap: torch.Tensor,
        coords: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_geom: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.
        
        Args:
            satdino_fmap: (B, C, H_f, W_f) SatDINO spatial feature map
                         Typically (B, 384, 14, 14)
            coords: (B, N, 2) node coordinates in [0, 1]
            src: (B, E) source node indices for edges
            dst: (B, E) destination node indices for edges
            edge_geom: (B, E, G) geometric edge features
            
        Returns:
            pred: dict with 'reg' and optionally 'bin_logits'
        """
        # 1. Extract ROI patches
        patches, patch_positions = self.patch_extractor(satdino_fmap, coords)
        # patches: (B, N, P, D_satdino), patch_positions: (B, N, P, 2)
        
        # 2. Project to embedding dim if needed
        if self.input_proj is not None:
            patches = self.input_proj(patches)
        # patches: (B, N, P, D_embed)
        
        # 3. ROI self-attention
        patches = self.roi_attention(patches)
        # patches: (B, N, P, D_embed)
        
        # 4. Edge prediction - different paths for different heads
        if self.use_directional_head:
            # DirectionalEdgeHead: pass patches directly for direction-aware aggregation
            pred = self.edge_head(patches, src, dst, edge_geom)
        else:
            # SimpleEdgeHead: extract node features via bilinear sampling first
            node_features = self.node_extractor(patches, patch_positions, coords)
            # node_features: (B, N, D_embed)
            pred = self.edge_head(node_features, src, dst, edge_geom)
        
        return pred
    
    def get_node_embeddings(
        self,
        satdino_fmap: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get node embeddings (for downstream use).
        
        Note: When use_directional_head=True, this returns mean-pooled embeddings
        for compatibility. For edge-specific features, use forward() instead.
        
        Args:
            satdino_fmap: (B, C, H_f, W_f) SatDINO spatial feature map
            coords: (B, N, 2) node coordinates in [0, 1]
            
        Returns:
            node_features: (B, N, D) node embeddings
        """
        patches, patch_positions = self.patch_extractor(satdino_fmap, coords)
        
        if self.input_proj is not None:
            patches = self.input_proj(patches)
        
        patches = self.roi_attention(patches)
        
        if self.use_directional_head:
            # DirectionalEdgeHead doesn't have node_extractor, use mean pooling
            node_features = patches.mean(dim=2)  # (B, N, D)
        else:
            node_features = self.node_extractor(patches, patch_positions, coords)
        
        return node_features
    
    def get_roi_patches(
        self,
        satdino_fmap: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get ROI patch features (for direction-aware downstream use).
        
        This is useful when you want to access the full spatial structure
        of ROI features, e.g., for DirectionalEdgeHead or visualization.
        
        Args:
            satdino_fmap: (B, C, H_f, W_f) SatDINO spatial feature map
            coords: (B, N, 2) node coordinates in [0, 1]
            
        Returns:
            patches: (B, N, P, D) ROI patch features per node
        """
        patches, _ = self.patch_extractor(satdino_fmap, coords)
        
        if self.input_proj is not None:
            patches = self.input_proj(patches)
        
        patches = self.roi_attention(patches)
        
        return patches
