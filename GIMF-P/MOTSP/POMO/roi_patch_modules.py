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
    dy = torch.linspace(-r, r-1, steps=roi_size, device=device, dtype=basemap.dtype) * (2.0 / max(1, H - 1))
    dx = torch.linspace(-r, r-1, steps=roi_size, device=device, dtype=basemap.dtype) * (2.0 / max(1, W - 1))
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
    """
    
    def __init__(
        self,
        satdino_dim: int = 384,
        embedding_dim: int = 128,
        roi_grid_size: int = 4,
        roi_size: int = 64,
        img_size: int = 128,
    ):
        """
        Args:
            satdino_dim: SatDINO feature dimension (384 for vit_small)
            embedding_dim: Output embedding dimension (should match basemap embedding)
            roi_grid_size: Grid size for sampling ROI (4 = 4x4 = 16 points to match 16 patches)
            roi_size: ROI window size in original image pixels (for coordinate calculation)
            img_size: Original image size in pixels (for coordinate calculation)
        """
        super().__init__()
        
        self.satdino_dim = satdino_dim
        self.embedding_dim = embedding_dim
        self.roi_grid_size = roi_grid_size
        self.num_patches = roi_grid_size ** 2  # 16
        self.roi_size = roi_size
        self.img_size = img_size
        
        # Projection: satdino_dim -> embedding_dim
        self.proj = nn.Sequential(
            nn.Linear(satdino_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        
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
        # roi_size pixels in img_size image corresponds to this fraction
        roi_span = self.roi_size / self.img_size  # e.g., 64/128 = 0.5
        half_span = roi_span / 2  # 0.25
        
        # Build sampling grid for ROI
        # Create a grid of roi_grid_size x roi_grid_size points centered at each node
        
        # Offsets within ROI in normalized [0, 1] space, centered at 0
        # Range: [-half_span, half_span]
        offsets = torch.linspace(-half_span, half_span, self.roi_grid_size, device=device)
        grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing='ij')  # (G, G)
        offsets_grid = torch.stack([grid_y, grid_x], dim=-1)  # (G, G, 2)
        offsets_flat = offsets_grid.view(1, 1, self.num_patches, 2)  # (1, 1, P, 2)
        
        # Expand coords: (B, N, 2) -> (B, N, 1, 2)
        coords_expanded = coords.unsqueeze(2)  # (B, N, 1, 2)
        
        # Sample points: (B, N, P, 2)
        sample_points = coords_expanded + offsets_flat  # Broadcasting
        
        # Clamp to [0, 1] to handle boundary cases
        sample_points = torch.clamp(sample_points, 0.0, 1.0)
        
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
        sampled = F.grid_sample(
            satdino_fmap, 
            grid_flat,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )
        
        # Reshape: (B, C, N*P, 1) -> (B, N, P, C)
        sampled = sampled.squeeze(-1)  # (B, C, N*P)
        sampled = sampled.view(B, C, N, self.num_patches)  # (B, C, N, P)
        sampled = sampled.permute(0, 2, 3, 1)  # (B, N, P, C)
        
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
    ):
        super().__init__()
        
        # Store config
        self.img_size = img_size
        self.roi_size = roi_size
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.topk_visible = topk_visible
        self.use_satdino = use_satdino
        
        # ROI Patch Embedding (basemap branch)
        self.roi_patch_embed = ROIPatchEmbedding(
            roi_size=roi_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embedding_dim=embedding_dim,
            use_point_channel=use_point_channel,
            basemap_channel_start=basemap_channel_start,
        )
        
        # SatDINO ROI Feature Extractor (optional semantic branch)
        # When enabled, extracts ROI features from precomputed SatDINO spatial feature map
        # and fuses with basemap tokens via addition
        self.satdino_extractor = None
        if use_satdino:
            self.satdino_extractor = SatDINOROIExtractor(
                satdino_dim=satdino_dim,
                embedding_dim=embedding_dim,
                roi_grid_size=roi_size // patch_size,  # 4 for 64/16, matches 16 patches
                roi_size=roi_size,
                img_size=img_size,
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
        
        Args:
            basemap: (B, C, H, W) basemap tensor
            coords: (B, N, 2) node coordinates
            satdino_fmap: (B, C_s, H_f, W_f) optional SatDINO spatial feature map
                         Typically (B, 384, 14, 14) for vit_small
            
        Returns:
            img_tokens: (B, N, P, D) patch tokens (fused with SatDINO if provided)
        """
        B = basemap.size(0)
        N = coords.size(1)
        
        # Extract ROI patches: (B, N, C, roi_size, roi_size)
        roi_patches = extract_roi_patches(
            basemap, coords,
            roi_size=self.roi_size,
            img_size=self.img_size,
        )
        
        # Embed patches (basemap branch): (B, N, P, D)
        img_tokens = self.roi_patch_embed(roi_patches)
        
        # Fuse with SatDINO features (semantic branch) if available
        # This adds semantic information from pretrained SatDINO to complement
        # the geometric information from basemap
        if self.use_satdino and self.satdino_extractor is not None and satdino_fmap is not None:
            # Extract SatDINO ROI features: (B, N, P, D)
            satdino_tokens = self.satdino_extractor(satdino_fmap, coords)
            # Additive fusion: combines geometric (basemap) and semantic (SatDINO) features
            img_tokens = img_tokens + satdino_tokens
        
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
        
        # Aggregate patches to node embeddings
        node_emb = self.edge_head.aggregate_patches(fused_img)
        
        # Predict edges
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
        node_emb = self.edge_head.aggregate_patches(fused_img)
        return node_emb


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
    mask: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """
    ListNet Ranking Loss for distance prediction.
    
    This loss encourages the model to predict correct relative ordering of distances,
    not just accurate absolute values. It converts distances to probability distributions
    via softmax and minimizes KL divergence between predicted and ground truth distributions.
    
    Args:
        pred_dist: (B, E) predicted distances (NOT log-detour, but actual distances)
        gt_dist: (B, E) ground truth distances
        mask: (B, E) valid edge mask
        temperature: softmax temperature (smaller = sharper distribution, focus on top-k)
    
    Returns:
        KL divergence loss between predicted and ground truth rankings
    """
    if mask.sum() == 0:
        return pred_dist.sum() * 0.0
    
    # Distance -> Score: smaller distance = higher score (negate)
    pred_score = -pred_dist.clone()
    gt_score = -gt_dist.clone()
    
    # Mask invalid edges with -inf (will become 0 after softmax)
    pred_score[~mask] = float('-inf')
    gt_score[~mask] = float('-inf')
    
    # Softmax to get probability distributions
    pred_prob = F.softmax(pred_score / temperature, dim=-1)
    gt_prob = F.softmax(gt_score / temperature, dim=-1)
    
    # KL divergence: KL(gt || pred) = sum(gt * log(gt / pred))
    # Avoid log(0) by adding small epsilon
    eps = 1e-10
    kl_div = (gt_prob * (torch.log(gt_prob + eps) - torch.log(pred_prob + eps))).sum(dim=-1)
    
    return kl_div.mean()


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

    # Ranking loss (optional) - helps model learn correct ordering of distances
    if ranking_loss_weight > 0 and eu_edges is not None and gt_dist_edges is not None:
        # Restore predicted distance: pred_dist = exp(pred_log_detour) * euclidean_dist
        pred_dist = torch.exp(pred["reg"]) * eu_edges
        loss_rank = listnet_ranking_loss(pred_dist, gt_dist_edges, mask, ranking_temperature)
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


def build_visible_edges(
    coords: torch.Tensor,
    roi_size: int = 64,
    img_size: int = 128,
    include_self: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build edges only between visible node pairs.
    
    Args:
        coords: (B, N, 2) node coordinates
        roi_size: ROI window size
        img_size: full image size
        include_self: whether to include self-loops
        
    Returns:
        src: (B, E) source indices
        dst: (B, E) destination indices
        edge_mask: (B, N, N) visibility mask used
    """
    B, N, _ = coords.shape
    device = coords.device
    
    # Get visibility mask
    visible_mask = find_visible_nodes_in_roi(coords, roi_size, img_size)  # (B, N, N)
    
    if not include_self:
        # Remove self-loops
        eye = torch.eye(N, dtype=torch.bool, device=device)
        visible_mask = visible_mask & ~eye.unsqueeze(0)
    
    # Convert to edge list
    # For simplicity, we use dense representation and let the caller filter
    # This returns the full set of visible edges
    
    # Find indices where visible_mask is True
    # We'll return a fixed-size edge set by using the mask
    src_list = []
    dst_list = []
    
    for b in range(B):
        src_b, dst_b = torch.where(visible_mask[b])
        src_list.append(src_b)
        dst_list.append(dst_b)
    
    # Pad to same size
    max_edges = max(s.size(0) for s in src_list)
    if max_edges == 0:
        max_edges = 1  # At least 1 edge
    
    src_padded = torch.zeros(B, max_edges, dtype=torch.long, device=device)
    dst_padded = torch.zeros(B, max_edges, dtype=torch.long, device=device)
    edge_valid = torch.zeros(B, max_edges, dtype=torch.bool, device=device)
    
    for b in range(B):
        E_b = src_list[b].size(0)
        if E_b > 0:
            src_padded[b, :E_b] = src_list[b]
            dst_padded[b, :E_b] = dst_list[b]
            edge_valid[b, :E_b] = True
    
    return src_padded, dst_padded, edge_valid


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
