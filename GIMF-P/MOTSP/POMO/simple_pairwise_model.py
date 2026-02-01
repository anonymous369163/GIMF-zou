#!/usr/bin/env python3
"""
Simple Pairwise Comparison Model

Core idea: Given two edges with SIMILAR Euclidean distance,
predict which one has a larger detour (road distance / euclidean distance).

Why this is better:
1. Controls for Euclidean distance - model MUST learn from visual features
2. Binary classification is simpler than regression
3. Focuses on the core task: detecting obstacles that cause detours
4. More robust to map-specific detour distributions

Training pairs:
- Sample pairs (edge_i, edge_j) where |eu_i - eu_j| < epsilon
- Label: 1 if detour_i > detour_j, else 0
- Loss: Binary Cross Entropy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import math


class SimplePairwiseCompareModel(nn.Module):
    """
    Simplified model for pairwise edge comparison.
    
    Given two edges with similar Euclidean distance, predict which has larger detour.
    
    Architecture:
    1. Extract features along each edge path (like V2C)
    2. Compute difference/comparison features
    3. Binary classifier: P(edge1 is more detoured than edge2)
    """
    
    def __init__(
        self,
        satdino_dim: int = 384,
        fmap_size: int = 14,
        num_path_samples: int = 5,
        hidden_dim: int = 64,  # Smaller since task is simpler
        dropout: float = 0.2,
        use_instance_norm: bool = True,
        seg_out_size: Optional[int] = 128,
    ):
        super().__init__()
        
        self.fmap_size = fmap_size
        self.num_path_samples = num_path_samples
        self.seg_out_size = seg_out_size
        
        # Instance norm to remove map-specific style
        self.instance_norm = nn.InstanceNorm2d(satdino_dim, affine=False) if use_instance_norm else None
        
        # Project SatDINO features to smaller dimension
        self.proj = nn.Sequential(
            nn.Linear(satdino_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Edge feature extractor: aggregate along-path samples -> single edge embedding.
        #
        # Previous design flattened (S * D) and used an MLP, which hard-codes sample
        # positions and can overfit to sampling density / local texture statistics.
        #
        # New design uses simple statistics pooling across samples:
        #   - mean: overall along-edge context
        #   - max: strong local evidence (e.g., barrier) anywhere on the edge
        #   - std: variability along the edge
        #
        # This is more robust to small spatial shifts and tends to generalize better.
        self.edge_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Comparison classifier: compare two edge embeddings
        # Input: [edge1_emb, edge2_emb, edge1_emb - edge2_emb, edge1_emb * edge2_emb]
        self.comparator = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),  # Logit: P(edge1 > edge2)
        )

        # Auxiliary: predict a low-res (14x14) cost/obstacle map from SatDINO fmap.
        # This is used as an auxiliary dense supervision signal to improve generalization.
        self.seg_head = nn.Conv2d(satdino_dim, 1, kernel_size=1)
    
    def sample_path_features(self, satdino_fmap, coords, src, dst):
        """Sample features along paths for multiple edges."""
        B, C, H_f, W_f = satdino_fmap.shape
        E = src.size(1)
        
        if self.instance_norm is not None:
            satdino_fmap = self.instance_norm(satdino_fmap)
        
        # Get src/dst coordinates
        src_coords = coords.gather(1, src.unsqueeze(-1).expand(-1, -1, 2))
        dst_coords = coords.gather(1, dst.unsqueeze(-1).expand(-1, -1, 2))
        
        # Interpolation
        t = torch.linspace(0, 1, self.num_path_samples, device=coords.device)
        path_coords = src_coords.unsqueeze(2) * (1 - t.view(1, 1, -1, 1)) + \
                      dst_coords.unsqueeze(2) * t.view(1, 1, -1, 1)
        
        # Convert to feature map coordinates
        path_fmap = path_coords * (self.fmap_size - 1)
        
        # Grid sample
        grid_x = path_fmap[..., 1] / (W_f - 1) * 2 - 1
        grid_y = path_fmap[..., 0] / (H_f - 1) * 2 - 1
        grid = torch.stack([grid_x, grid_y], dim=-1)
        
        grid_flat = grid.view(B, E * self.num_path_samples, 1, 2)
        features = F.grid_sample(satdino_fmap, grid_flat, 
                                 mode='bilinear', padding_mode='zeros',
                                 align_corners=True)
        features = features.view(B, C, E, self.num_path_samples).permute(0, 2, 3, 1)
        
        return features  # (B, E, num_samples, C)
    
    def get_edge_embeddings(self, satdino_fmap, coords, src, dst):
        """Get embeddings for all edges."""
        # Sample path features
        path_features = self.sample_path_features(satdino_fmap, coords, src, dst)
        # (B, E, num_samples, satdino_dim)
        
        # Project
        path_features = self.proj(path_features)
        # (B, E, num_samples, hidden_dim)
        
        # Statistics pooling across the path sample dimension
        # path_features: (B, E, S, D)
        mean_feat = path_features.mean(dim=2)  # (B, E, D)
        max_feat = path_features.amax(dim=2)   # (B, E, D)
        std_feat = path_features.std(dim=2, unbiased=False)  # (B, E, D)
        pooled = torch.cat([mean_feat, max_feat, std_feat], dim=-1)  # (B, E, 3D)

        edge_emb = self.edge_encoder(pooled)
        # (B, E, hidden_dim)
        
        return edge_emb
    
    def compare_edges(self, emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
        """
        Compare two edge embeddings.
        
        Args:
            emb1: (B, P, D) embeddings for first edges in pairs
            emb2: (B, P, D) embeddings for second edges in pairs
        
        Returns:
            logits: (B, P) logits for P(edge1 > edge2)
        """
        # Rich comparison features
        diff = emb1 - emb2
        prod = emb1 * emb2
        
        comparison = torch.cat([emb1, emb2, diff, prod], dim=-1)
        logits = self.comparator(comparison).squeeze(-1)
        
        return logits
    
    def forward(self, satdino_fmap, coords, src, dst, edge_geom=None):
        """
        Standard forward pass for compatibility with existing training code.
        Returns a 'score' for each edge that can be used for ranking.
        """
        # Low-res cost map prediction (optional auxiliary loss during training)
        fmap_for_seg = self.instance_norm(satdino_fmap) if self.instance_norm is not None else satdino_fmap
        seg_logits_14 = self.seg_head(fmap_for_seg)  # (B, 1, H_f, W_f) typically (B, 1, 14, 14)
        seg_logits = seg_logits_14
        if self.seg_out_size is not None:
            target_hw = (int(self.seg_out_size), int(self.seg_out_size))
            if tuple(seg_logits_14.shape[-2:]) != target_hw:
                seg_logits = F.interpolate(seg_logits_14, size=target_hw, mode='bilinear', align_corners=False)

        edge_emb = self.get_edge_embeddings(satdino_fmap, coords, src, dst)
        
        # For standard forward, output a score per edge
        # We'll use the mean embedding norm as a simple score
        # (actual comparison happens in the loss function)
        score = edge_emb.norm(dim=-1)  # (B, E)
        
        return {'reg': score, 'edge_emb': edge_emb, 'seg_logits_14': seg_logits_14, 'seg_logits': seg_logits}


def sample_similar_euclidean_pairs(
    eu_dist: torch.Tensor,
    log_detour: torch.Tensor,
    edge_valid: torch.Tensor,
    epsilon: float = 0.05,
    num_pairs: int = 50,
    min_detour_diff: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample pairs of edges with similar Euclidean distance but different detour.
    
    Args:
        eu_dist: (B, E) Euclidean distances for edges
        log_detour: (B, E) log detour values for edges
        edge_valid: (B, E) validity mask
        epsilon: max difference in Euclidean distance for "similar"
        num_pairs: number of pairs to sample per batch
        min_detour_diff: minimum difference in log_detour for a valid pair
    
    Returns:
        idx1: (total_pairs,) indices of first edges
        idx2: (total_pairs,) indices of second edges
        labels: (total_pairs,) 1 if detour1 > detour2, else 0
        batch_idx: (total_pairs,) batch indices
    """
    B, E = eu_dist.shape
    device = eu_dist.device
    
    all_idx1 = []
    all_idx2 = []
    all_labels = []
    all_batch_idx = []
    
    for b in range(B):
        valid_mask = edge_valid[b].bool()
        valid_indices = valid_mask.nonzero(as_tuple=True)[0]
        
        if len(valid_indices) < 2:
            continue
        
        # Get valid edge data
        eu_b = eu_dist[b, valid_indices]
        detour_b = log_detour[b, valid_indices]
        
        # Find pairs with similar Euclidean distance
        # Compute pairwise Euclidean difference
        eu_diff = (eu_b.unsqueeze(0) - eu_b.unsqueeze(1)).abs()
        detour_diff = detour_b.unsqueeze(0) - detour_b.unsqueeze(1)
        
        # Valid pairs: similar EU, different detour
        valid_pairs = (eu_diff < epsilon) & (detour_diff.abs() > min_detour_diff)
        
        # Get upper triangle to avoid duplicates
        valid_pairs = valid_pairs.triu(diagonal=1)
        
        pair_indices = valid_pairs.nonzero(as_tuple=False)
        
        if len(pair_indices) == 0:
            continue
        
        # Sample pairs
        n_available = len(pair_indices)
        n_sample = min(num_pairs, n_available)
        
        if n_sample < n_available:
            perm = torch.randperm(n_available, device=device)[:n_sample]
            pair_indices = pair_indices[perm]
        
        # Get original indices
        local_idx1 = pair_indices[:, 0]
        local_idx2 = pair_indices[:, 1]
        
        orig_idx1 = valid_indices[local_idx1]
        orig_idx2 = valid_indices[local_idx2]
        
        # Labels: 1 if edge1 has larger detour
        labels = (log_detour[b, orig_idx1] > log_detour[b, orig_idx2]).float()
        
        all_idx1.append(orig_idx1)
        all_idx2.append(orig_idx2)
        all_labels.append(labels)
        all_batch_idx.append(torch.full((len(orig_idx1),), b, device=device, dtype=torch.long))
    
    if not all_idx1:
        # Return empty tensors
        return (
            torch.tensor([], device=device, dtype=torch.long),
            torch.tensor([], device=device, dtype=torch.long),
            torch.tensor([], device=device),
            torch.tensor([], device=device, dtype=torch.long),
        )
    
    return (
        torch.cat(all_idx1),
        torch.cat(all_idx2),
        torch.cat(all_labels),
        torch.cat(all_batch_idx),
    )


def simple_pairwise_loss(
    model,  # Can be SimplePairwiseCompareModel or DDP-wrapped
    satdino_fmap: torch.Tensor,
    coords: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    eu_dist: torch.Tensor,
    log_detour: torch.Tensor,
    edge_valid: torch.Tensor,
    epsilon: float = 0.05,
    num_pairs: int = 100,
    min_detour_diff: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """
    Compute pairwise comparison loss.
    
    For edges with similar Euclidean distance, predict which has larger detour.
    """
    device = satdino_fmap.device
    
    # Handle DDP-wrapped models
    # For forward pass, use model() directly (works with DDP)
    # For method calls like compare_edges, need to access underlying model
    base_model = model.module if hasattr(model, 'module') else model
    
    # Get edge embeddings for all edges (forward pass works with DDP)
    result = model(satdino_fmap, coords, src, dst)
    edge_emb = result['edge_emb']  # (B, E, D)
    seg_logits_14 = result.get('seg_logits_14', None)  # (B,1,14,14) if seg_head enabled
    seg_logits = result.get('seg_logits', None)        # (B,1,H,W) if seg_out_size enabled
    
    # Sample pairs with similar Euclidean distance
    idx1, idx2, labels, batch_idx = sample_similar_euclidean_pairs(
        eu_dist, log_detour, edge_valid,
        epsilon=epsilon,
        num_pairs=num_pairs,
        min_detour_diff=min_detour_diff,
    )
    
    if len(idx1) == 0:
        # No valid pairs found
        return {
            'loss': torch.tensor(0.0, device=device, requires_grad=True),
            'accuracy': torch.tensor(0.5, device=device),
            'num_pairs': torch.tensor(0, device=device),
            'seg_logits_14': seg_logits_14,
            'seg_logits': seg_logits,
        }
    
    # Get embeddings for the pairs
    emb1 = edge_emb[batch_idx, idx1]  # (num_pairs, D)
    emb2 = edge_emb[batch_idx, idx2]  # (num_pairs, D)
    
    # Compare using base_model (not DDP-wrapped)
    logits = base_model.compare_edges(emb1.unsqueeze(0), emb2.unsqueeze(0)).squeeze(0)
    
    # Binary cross entropy loss
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    
    # Accuracy
    with torch.no_grad():
        preds = (logits > 0).float()
        accuracy = (preds == labels).float().mean()
    
    return {
        'loss': loss,
        'accuracy': accuracy,
        'num_pairs': torch.tensor(len(idx1), device=device),
        'seg_logits_14': seg_logits_14,
        'seg_logits': seg_logits,
    }


# ============================================================
# Cost-map only model (no edge comparison)
# ============================================================

class SatDinoCostMapModel(nn.Module):
    """
    Predict a dense cost map from SatDINO feature map.

    This model is intended for cost-map-only training (no edge comparison).
    """

    def __init__(
        self,
        satdino_dim: int = 384,
        use_instance_norm: bool = True,
        seg_out_size: Optional[int] = 128,
    ):
        super().__init__()
        self.seg_out_size = seg_out_size
        self.instance_norm = nn.InstanceNorm2d(satdino_dim, affine=False) if use_instance_norm else None
        self.seg_head = nn.Conv2d(satdino_dim, 1, kernel_size=1)

    def forward(self, satdino_fmap: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.instance_norm(satdino_fmap) if self.instance_norm is not None else satdino_fmap
        seg_logits_14 = self.seg_head(x)  # (B,1,Hf,Wf) typically (B,1,14,14)
        seg_logits = seg_logits_14
        if self.seg_out_size is not None:
            target_hw = (int(self.seg_out_size), int(self.seg_out_size))
            if tuple(seg_logits_14.shape[-2:]) != target_hw:
                seg_logits = F.interpolate(seg_logits_14, size=target_hw, mode='bilinear', align_corners=False)
        return {'seg_logits_14': seg_logits_14, 'seg_logits': seg_logits}


if __name__ == '__main__':
    print("Testing SimplePairwiseCompareModel...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, N, E = 4, 20, 50
    
    # Create model
    model = SimplePairwiseCompareModel().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    
    # Create dummy inputs
    satdino_fmap = torch.randn(B, 384, 14, 14, device=device)
    coords = torch.rand(B, N, 2, device=device)
    src = torch.randint(0, N, (B, E), device=device)
    dst = torch.randint(0, N, (B, E), device=device)
    
    # Create realistic Euclidean distances and detours
    eu_dist = torch.rand(B, E, device=device) * 0.5 + 0.1  # 0.1 to 0.6
    # Some edges have similar EU but different detour
    log_detour = torch.rand(B, E, device=device) * 0.5
    edge_valid = torch.ones(B, E, device=device)
    
    # Forward pass
    output = model(satdino_fmap, coords, src, dst)
    print(f"Output score shape: {output['reg'].shape}")
    print(f"Edge embedding shape: {output['edge_emb'].shape}")
    
    # Test loss
    print("\nTesting loss function...")
    loss_result = simple_pairwise_loss(
        model, satdino_fmap, coords, src, dst,
        eu_dist, log_detour, edge_valid,
        epsilon=0.1,  # Larger epsilon for test
        num_pairs=50,
        min_detour_diff=0.05,
    )
    print(f"Loss: {loss_result['loss'].item():.4f}")
    print(f"Accuracy: {loss_result['accuracy'].item():.4f}")
    print(f"Num pairs: {loss_result['num_pairs'].item()}")
    
    # Test backward
    loss_result['loss'].backward()
    print("Backward pass successful!")
