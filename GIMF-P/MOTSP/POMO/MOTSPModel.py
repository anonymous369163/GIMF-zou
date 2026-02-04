import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple




# ================================================================
# Corridor Sampling Module
# ================================================================

class CorridorSampler(nn.Module):
    """Sample features along edge corridors to capture intermediate road structure.
    
    For each edge (i, j), samples K points along the line connecting i and j,
    extracts features from a spatial feature map at those points, and aggregates
    them into a single corridor embedding.
    
    This helps the edge predictor understand whether there are obstacles
    (rivers, buildings, disconnected roads) between two nodes that would
    cause a detour.
    
    With direction encoding enabled, also incorporates geometric information
    about the edge direction (angle, length) to provide stronger inductive bias.
    
    TUBE MODE (recommended): Instead of sampling only along the center line,
    also samples at perpendicular offsets (±offset) to capture obstacles that
    are slightly off the direct path. This significantly improves detection of
    "looks close but actually requires detour" edges.
    """
    
    def __init__(self, embed_dim: int, num_samples: int = 8, use_attention: bool = True,
                 use_direction: bool = True, use_tube: bool = True, tube_width: float = 0.02):
        """
        Args:
            embed_dim: Dimension of the feature map channels
            num_samples: Number of points to sample along each edge (K)
            use_attention: If True, use attention pooling; if False, use mean pooling
            use_direction: If True, add direction encoding (angle, length, normalized delta)
            use_tube: If True, sample 3 points per position (center + 2 perpendicular offsets)
                     This captures obstacles slightly off the direct path.
            tube_width: Perpendicular offset in normalized coordinates [0,1].
                       Default 0.02 ≈ 2 pixels on a 100-pixel feature map.
                       For 252x252 basemap, 0.02 ≈ 5 pixels.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_samples = num_samples
        self.use_attention = use_attention
        self.use_direction = use_direction
        self.use_tube = use_tube
        self.tube_width = tube_width
        
        # Number of samples per edge position: 1 (line) or 3 (tube)
        self.samples_per_point = 3 if use_tube else 1
        total_samples = num_samples * self.samples_per_point
        
        if use_attention:
            # Small attention module to aggregate sampled features
            self.attn_pool = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
            self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        
        # Position encoding for sample points along the edge (K positions)
        # For tube mode, we share pos_enc across the 3 samples at each position
        self.pos_enc = nn.Parameter(torch.randn(1, num_samples, embed_dim) * 0.02)
        
        # Tube offset encoding: distinguish center vs left vs right samples
        if use_tube:
            # Learnable embedding for [center, +offset, -offset]
            self.tube_offset_enc = nn.Parameter(torch.randn(1, 3, embed_dim) * 0.02)
        
        # Direction encoding: [cos(angle), sin(angle), length, dx_norm, dy_norm]
        if use_direction:
            self.direction_proj = nn.Linear(5, embed_dim)
        
    def forward(
        self, 
        fmap: torch.Tensor, 
        coords_i: torch.Tensor, 
        coords_j: torch.Tensor
    ) -> torch.Tensor:
        """
        Sample corridor features for edges.
        
        Args:
            fmap: [B, C, H, W] Spatial feature map (C should equal embed_dim)
            coords_i: [B, E, 2] Normalized coordinates of edge start nodes (in [0,1])
                     where coords[..., 0] = H (row), coords[..., 1] = W (col)
            coords_j: [B, E, 2] Normalized coordinates of edge end nodes (in [0,1])
            
        Returns:
            [B, E, C] Corridor embeddings for each edge
        """
        B, C, H, W = fmap.shape
        E = coords_i.shape[1]
        K = self.num_samples
        device = fmap.device
        
        # Generate sample points along each edge: t in [0, 1]
        # Use endpoints included to capture node context too
        t = torch.linspace(0, 1, K, device=device).view(1, 1, K, 1)  # [1, 1, K, 1]
        
        # Interpolate coordinates: center_coords[b, e, k, :] = (1-t)*coords_i + t*coords_j
        # coords_i: [B, E, 2] -> [B, E, 1, 2]
        # coords_j: [B, E, 2] -> [B, E, 1, 2]
        center_coords = coords_i.unsqueeze(2) * (1 - t) + coords_j.unsqueeze(2) * t  # [B, E, K, 2]
        
        if self.use_tube:
            # TUBE MODE: sample center + perpendicular offsets
            # Compute edge direction and perpendicular (normal) vector
            delta = coords_j - coords_i  # [B, E, 2] in (H, W) format
            length = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, E, 1]
            
            # Normalized direction: (dh, dw)
            dir_norm = delta / length  # [B, E, 2]
            
            # Perpendicular vector (rotate 90 degrees): (dh, dw) -> (-dw, dh)
            # This is the normal to the edge direction
            perp = torch.stack([-dir_norm[..., 1], dir_norm[..., 0]], dim=-1)  # [B, E, 2]
            
            # Expand perpendicular for each sample point: [B, E, K, 2]
            perp_expanded = perp.unsqueeze(2).expand(B, E, K, 2)
            
            # Generate 3 sample coordinates per point: center, +offset, -offset
            offset = self.tube_width
            coords_center = center_coords  # [B, E, K, 2]
            coords_plus = center_coords + offset * perp_expanded  # [B, E, K, 2]
            coords_minus = center_coords - offset * perp_expanded  # [B, E, K, 2]
            
            # Stack all coordinates: [B, E, K, 3, 2] -> [B, E, K*3, 2]
            # Order: for each k, we have [center_k, plus_k, minus_k]
            sample_coords = torch.stack([coords_center, coords_plus, coords_minus], dim=3)  # [B, E, K, 3, 2]
            sample_coords = sample_coords.view(B, E, K * 3, 2)  # [B, E, K*3, 2]
            total_samples = K * 3
        else:
            # LINE MODE: only sample along center line
            sample_coords = center_coords  # [B, E, K, 2]
            total_samples = K
        
        # Convert from [0, 1] to [-1, 1] for grid_sample
        # CRITICAL: grid_sample expects last dim as (x, y) = (W, H)
        # Our coords are (H, W) format (consistent with sample_basemap_roi), so we must swap!
        # coords[..., 0] -> H (row) -> y
        # coords[..., 1] -> W (col) -> x
        gx = sample_coords[..., 1] * 2 - 1  # W -> x
        gy = sample_coords[..., 0] * 2 - 1  # H -> y
        grid = torch.stack([gx, gy], dim=-1)  # [B, E, total_samples, 2] in (x, y) order
        
        # grid_sample expects grid of shape [B, H_out, W_out, 2]
        # We treat E*total_samples as spatial dimension: [B, E*total_samples, 1, 2]
        grid = grid.view(B, E * total_samples, 1, 2)
        
        # Sample from feature map
        # fmap: [B, C, H, W]
        # grid: [B, E*total_samples, 1, 2]
        # output: [B, C, E*total_samples, 1]
        # Use align_corners=False to be consistent with sample_basemap_roi behavior
        sampled = F.grid_sample(fmap, grid, mode='bilinear', align_corners=False, padding_mode='border')
        
        # Reshape sampled features
        sampled = sampled.squeeze(-1)  # [B, C, E*total_samples]
        
        if self.use_tube:
            # Reshape: [B, C, E*K*3] -> [B, E, K, 3, C]
            sampled = sampled.view(B, C, E, K, 3)  # [B, C, E, K, 3]
            sampled = sampled.permute(0, 2, 3, 4, 1)  # [B, E, K, 3, C]
            
            # Add position encoding (shared across 3 tube samples)
            # pos_enc: [1, K, C] -> [1, 1, K, 1, C]
            sampled = sampled + self.pos_enc.view(1, 1, K, 1, C)  # [B, E, K, 3, C]
            
            # Add tube offset encoding to distinguish center/left/right
            # tube_offset_enc: [1, 3, C] -> [1, 1, 1, 3, C]
            sampled = sampled + self.tube_offset_enc.view(1, 1, 1, 3, C)  # [B, E, K, 3, C]
            
            # Flatten tube samples: [B, E, K, 3, C] -> [B, E, K*3, C]
            sampled = sampled.view(B, E, K * 3, C)
        else:
            # Reshape: [B, C, E*K] -> [B, E, K, C]
            sampled = sampled.view(B, C, E, K)  # [B, C, E, K]
            sampled = sampled.permute(0, 2, 3, 1)  # [B, E, K, C]
            
            # Add positional encoding for sample points
            sampled = sampled + self.pos_enc  # [B, E, K, C]
        
        # Aggregate samples into corridor embedding
        num_samples_to_pool = sampled.shape[2]  # K or K*3
        
        if self.use_attention:
            # Attention pooling: aggregate samples into single embedding
            # Reshape for attention: [B*E, num_samples_to_pool, C]
            sampled_flat = sampled.reshape(B * E, num_samples_to_pool, C)
            query = self.query.expand(B * E, -1, -1)  # [B*E, 1, C]
            
            corridor_emb, _ = self.attn_pool(query, sampled_flat, sampled_flat)  # [B*E, 1, C]
            corridor_emb = corridor_emb.view(B, E, C)  # [B, E, C]
        else:
            # Simple mean pooling
            corridor_emb = sampled.mean(dim=2)  # [B, E, C]
        
        # Add direction encoding: geometric information about edge direction
        # This provides stronger inductive bias for understanding road structure
        if self.use_direction:
            # Compute edge direction features
            delta = coords_j - coords_i  # [B, E, 2]
            length = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, E, 1]
            angle = torch.atan2(delta[..., 1:2], delta[..., 0:1])  # [B, E, 1]
            
            # Direction features: [cos(angle), sin(angle), length, dx_norm, dy_norm]
            direction_feat = torch.cat([
                torch.cos(angle),           # [B, E, 1]
                torch.sin(angle),           # [B, E, 1]
                length,                     # [B, E, 1] - edge length
                delta / length,             # [B, E, 2] - normalized direction
            ], dim=-1)  # [B, E, 5]
            
            direction_emb = self.direction_proj(direction_feat)  # [B, E, C]
            corridor_emb = corridor_emb + direction_emb
        
        return corridor_emb


# ================================================================
# Edge-aware auxiliary head
# ================================================================

class EdgeDetourHead(nn.Module):
    """Predict pairwise *detour* between node pairs.

    This head is designed as a lightweight, dense edge predictor operating on
    *node embeddings* that already fuse satellite/basemap context via the
    encoder fusion layers.

    The recommended training target is **log-detour**:
        log( d_road / (d_euclid + eps) )

    so that the label is scale-invariant and numerically stable.

    Output:
        pred: (B, N, N)  (larger => more detour / harder to travel)

    Notes:
        - For correct detour calculation, use precomputed euclid_distance_matrix 
          that uses the same normalization as road distance_matrix.
        - We symmetrize predictions by default (most road distance matrices are symmetric).
        - With corridor sampling enabled, captures intermediate road structure between nodes.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        use_euclid: bool = True,
        use_roi: bool = False,
        roi_dim: Optional[int] = None,
        # Corridor sampling parameters
        use_corridor: bool = False,
        corridor_dim: Optional[int] = None,
        corridor_samples: int = 8,
        corridor_use_attention: bool = True,
        corridor_use_direction: bool = True,
        corridor_use_tube: bool = True,  # Tube sampling for better obstacle detection
        corridor_tube_width: float = 0.02,  # Perpendicular offset in normalized coords
        # Output parameterization
        use_softplus: bool = False,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_euclid = use_euclid
        self.use_roi = bool(use_roi)
        self.roi_dim = int(roi_dim) if roi_dim is not None else int(embedding_dim)
        self.use_softplus = use_softplus  # Apply softplus to ensure non-negative output
        
        # Corridor sampling for capturing intermediate road structure
        self.use_corridor = bool(use_corridor)
        self.corridor_dim = int(corridor_dim) if corridor_dim is not None else int(embedding_dim)
        
        if self.use_corridor:
            self.corridor_sampler = CorridorSampler(
                embed_dim=self.corridor_dim,
                num_samples=corridor_samples,
                use_attention=corridor_use_attention,
                use_direction=corridor_use_direction,
                use_tube=corridor_use_tube,
                tube_width=corridor_tube_width,
            )
        else:
            self.corridor_sampler = None

        # Input:
        # - base: hi, hj, |hi-hj|, (optional) euclid_dist
        # - optional ROI: ri, rj, |ri-rj|
        # - optional corridor: c_ij (corridor embedding)
        in_dim = embedding_dim * 3 + (1 if use_euclid else 0)
        if self.use_roi:
            in_dim += self.roi_dim * 3
        if self.use_corridor:
            in_dim += self.corridor_dim
            
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        
        # Initialize last layer bias to positive value (e.g., 0.5)
        # This ensures initial edge_pred values are mostly positive,
        # preventing them from being clamped to 0 which would cause
        # ranking loss to be stuck at margin (0.5) with zero gradients.
        with torch.no_grad():
            self.mlp[-1].bias.fill_(0.5)

    @staticmethod
    def compute_euclid_from_coords(problems: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Compute Euclidean distances from normalized coordinates (FALLBACK).
        
        WARNING: This uses normalized coordinates which may have different scale
        than the road distance matrix. Use precomputed euclid_distance_matrix when available.

        Args:
            problems: (B, N, 2*num_objectives)
        Returns:
            (B, N, N)
        """
        coords = problems[..., 0:2]
        diff = coords[:, :, None, :] - coords[:, None, :, :]
        return torch.sqrt((diff ** 2).sum(dim=-1) + eps)

    def forward(
        self,
        node_embed: torch.Tensor,
        problems: torch.Tensor,
        euclid_distance_matrix: Optional[torch.Tensor] = None,
        sparse_idx: Optional[torch.Tensor] = None,
        roi_embed: Optional[torch.Tensor] = None,
        corridor_fmap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with optional sparse mode for large-scale problems.
        
        Args:
            node_embed: (B, N, E) - node embeddings
            problems: (B, N, 2*num_objectives) - node coordinates
            euclid_distance_matrix: (B, N, N) - precomputed Euclidean distance matrix (recommended)
                                    If None, will compute from coordinates (may have scale mismatch!)
            sparse_idx: (B, N, k) - if provided, only compute predictions for these k neighbors per node
                        If None, compute full N×N predictions (backward compatible)
            roi_embed: (B, N, E_roi) - node-aligned ROI embeddings (optional).
                      If self.use_roi=True and roi_embed is None, will use zeros.
            corridor_fmap: (B, C, H, W) - spatial feature map for corridor sampling (optional).
                          If self.use_corridor=True and corridor_fmap is None, corridor features are zeros.
        
        Returns:
            If sparse_idx is None: (B, N, N) - full predicted log-detour matrix
            If sparse_idx is provided: (B, N, k) - sparse predicted log-detour for k neighbors
        """
        B, N, E = node_embed.shape

        # Prepare ROI embedding (optional)
        if self.use_roi:
            if roi_embed is None:
                roi_embed = torch.zeros((B, N, self.roi_dim), device=node_embed.device, dtype=node_embed.dtype)
            else:
                # Allow roi_dim == embedding_dim (recommended). If mismatch, try to adapt by trunc/pad.
                if roi_embed.dim() != 3 or roi_embed.shape[0] != B or roi_embed.shape[1] != N:
                    raise ValueError(f"roi_embed shape must be (B,N,Er), got {tuple(roi_embed.shape)}")
                if roi_embed.shape[2] != self.roi_dim:
                    # lightweight, deterministic adaptation (avoid adding extra parameters)
                    Er = roi_embed.shape[2]
                    if Er > self.roi_dim:
                        roi_embed = roi_embed[:, :, :self.roi_dim]
                    else:
                        pad = torch.zeros((B, N, self.roi_dim - Er), device=roi_embed.device, dtype=roi_embed.dtype)
                        roi_embed = torch.cat([roi_embed, pad], dim=-1)

        # Extract coordinates for corridor sampling (normalized to [0, 1])
        coords = problems[..., 0:2]  # (B, N, 2)

        if sparse_idx is None:
            # ============ Original dense mode (backward compatible) ============
            hi = node_embed[:, :, None, :].expand(B, N, N, E)
            hj = node_embed[:, None, :, :].expand(B, N, N, E)
            habs = (hi - hj).abs()

            feats = [hi, hj, habs]

            if self.use_roi and roi_embed is not None:
                ri = roi_embed[:, :, None, :].expand(B, N, N, self.roi_dim)
                rj = roi_embed[:, None, :, :].expand(B, N, N, self.roi_dim)
                rabs = (ri - rj).abs()
                feats.extend([ri, rj, rabs])
            if self.use_euclid:
                # Use precomputed Euclidean distance if available (correct normalization)
                if euclid_distance_matrix is not None:
                    d_e = euclid_distance_matrix.unsqueeze(-1)  # (B, N, N, 1)
                else:
                    # Fallback: compute from coordinates (may have scale mismatch!)
                    d_e = self.compute_euclid_from_coords(problems).unsqueeze(-1)  # (B, N, N, 1)
                feats.append(d_e)
            
            # Corridor sampling: capture intermediate road structure between nodes
            if self.use_corridor and self.corridor_sampler is not None:
                if corridor_fmap is not None:
                    # Generate all N*N edge coordinates for corridor sampling
                    # coords_i: (B, N, 2) -> (B, N, 1, 2) -> (B, N, N, 2) -> (B, N*N, 2)
                    # coords_j: (B, N, 2) -> (B, 1, N, 2) -> (B, N, N, 2) -> (B, N*N, 2)
                    coords_i = coords.unsqueeze(2).expand(B, N, N, 2).reshape(B, N * N, 2)
                    coords_j = coords.unsqueeze(1).expand(B, N, N, 2).reshape(B, N * N, 2)
                    
                    # Sample corridor features: (B, N*N, corridor_dim)
                    corridor_emb = self.corridor_sampler(corridor_fmap, coords_i, coords_j)
                    corridor_emb = corridor_emb.view(B, N, N, self.corridor_dim)  # (B, N, N, C)
                else:
                    # No feature map provided, use zeros
                    corridor_emb = torch.zeros(
                        (B, N, N, self.corridor_dim), 
                        device=node_embed.device, dtype=node_embed.dtype
                    )
                feats.append(corridor_emb)

            x = torch.cat(feats, dim=-1)
            pred = self.mlp(x).squeeze(-1)  # (B, N, N)

            # Apply softplus for residual parameterization (ensures pred >= 0)
            if self.use_softplus:
                pred = F.softplus(pred)

            # Encourage symmetry
            pred = 0.5 * (pred + pred.transpose(1, 2))

            # Diagonal to 0
            diag = torch.arange(N, device=pred.device)
            pred[:, diag, diag] = 0.0

            return pred
        
        else:
            # ============ Sparse mode: only compute K neighbors per node ============
            # sparse_idx: (B, N, K) - indices of K neighbors for each node
            # Note: Use K (uppercase) to distinguish from ROI kernel size k
            K = sparse_idx.size(-1)
            E = node_embed.size(-1)
            
            # hi: each node's own embedding, repeated K times
            # Shape: (B, N, K, E)
            hi = node_embed.unsqueeze(2).expand(B, N, K, E)
            
            # hj: gather K neighbors' embeddings for each node
            # Efficient O(B*N*K) gather - flatten spatial dims, gather, then reshape
            # This avoids creating the O(B*N*N*E) intermediate tensor
            idx_flat = sparse_idx.long().reshape(B, N * K)  # (B, N*K), ensure long dtype for gather
            hj = node_embed.gather(
                1, idx_flat.unsqueeze(-1).expand(-1, -1, E)  # (B, N*K, E)
            ).reshape(B, N, K, E)  # reshape is safer than view for non-contiguous tensors
            
            habs = (hi - hj).abs()  # (B, N, K, E)
            
            feats = [hi, hj, habs]

            if self.use_roi and roi_embed is not None:
                Er = self.roi_dim
                ri = roi_embed.unsqueeze(2).expand(B, N, K, Er)  # (B,N,K,Er)
                idx_flat_roi = sparse_idx.long().reshape(B, N * K)  # (B, N*K)
                rj = roi_embed.gather(
                    1, idx_flat_roi.unsqueeze(-1).expand(-1, -1, Er)
                ).reshape(B, N, K, Er)
                rabs = (ri - rj).abs()
                feats.extend([ri, rj, rabs])
            
            if self.use_euclid:
                if euclid_distance_matrix is not None:
                    # Gather K neighbors' Euclidean distances
                    d_e_sparse = torch.gather(
                        euclid_distance_matrix, dim=2, index=sparse_idx.long()
                    ).unsqueeze(-1)  # (B, N, K, 1)
                else:
                    # Fallback: compute from coordinates and gather
                    d_e_full = self.compute_euclid_from_coords(problems)  # (B, N, N)
                    d_e_sparse = torch.gather(
                        d_e_full, dim=2, index=sparse_idx.long()
                    ).unsqueeze(-1)  # (B, N, K, 1)
                feats.append(d_e_sparse)
            
            # Corridor sampling in sparse mode
            if self.use_corridor and self.corridor_sampler is not None:
                if corridor_fmap is not None:
                    # coords_i: each node's coordinates, repeated K times
                    # (B, N, 2) -> (B, N, K, 2) -> (B, N*K, 2)
                    coords_i = coords.unsqueeze(2).expand(B, N, K, 2).reshape(B, N * K, 2)
                    
                    # coords_j: gather K neighbors' coordinates
                    # (B, N, 2) -> gather by sparse_idx -> (B, N, K, 2) -> (B, N*K, 2)
                    coords_j = coords.gather(
                        1, sparse_idx.long().unsqueeze(-1).expand(-1, -1, -1, 2).reshape(B, N * K, 2)
                    )
                    # Actually need to reshape sparse_idx properly
                    idx_for_coords = sparse_idx.long().reshape(B, N * K)  # (B, N*K)
                    coords_j = coords.gather(
                        1, idx_for_coords.unsqueeze(-1).expand(-1, -1, 2)
                    )  # (B, N*K, 2)
                    
                    # Sample corridor features: (B, N*K, corridor_dim)
                    corridor_emb = self.corridor_sampler(corridor_fmap, coords_i, coords_j)
                    corridor_emb = corridor_emb.view(B, N, K, self.corridor_dim)  # (B, N, K, C)
                else:
                    corridor_emb = torch.zeros(
                        (B, N, K, self.corridor_dim),
                        device=node_embed.device, dtype=node_embed.dtype
                    )
                feats.append(corridor_emb)
            
            x = torch.cat(feats, dim=-1)  # (B, N, K, 3E+1+corridor_dim)
            pred = self.mlp(x).squeeze(-1)  # (B, N, K)
            
            # Apply softplus for residual parameterization (ensures pred >= 0)
            if self.use_softplus:
                pred = F.softplus(pred)
            
            # Note: In sparse mode, we don't symmetrize or zero diagonal
            # because we only have K neighbors, not the full matrix
            # The ranking loss doesn't require symmetry
            
            return pred  # (B, N, K)


# ================================================================
# Main Model
# ================================================================

class TSPModel(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params

        self.encoder = TSP_Encoder(**model_params)
        self.decoder = TSP_Decoder(**model_params)

        # Edge-aware options (all optional / backward-compatible)
        self.use_edge_head = bool(model_params.get('use_edge_head', False) or model_params.get('use_edge_bias', False))
        self.use_edge_bias = bool(model_params.get('use_edge_bias', False))

        self.edge_head: Optional[EdgeDetourHead] = None
        if self.use_edge_head:
            use_roi = bool(model_params.get('edge_head_use_roi', False))
            roi_dim = model_params.get('edge_head_roi_dim', None)
            # Corridor sampling parameters
            use_corridor = bool(model_params.get('edge_head_use_corridor', False))
            corridor_dim = model_params.get('edge_head_corridor_dim', None)
            corridor_samples = int(model_params.get('edge_head_corridor_samples', 8))
            corridor_use_attention = bool(model_params.get('edge_head_corridor_use_attention', True))
            corridor_use_direction = bool(model_params.get('edge_head_corridor_use_direction', True))
            corridor_use_tube = bool(model_params.get('edge_head_corridor_use_tube', True))
            corridor_tube_width = float(model_params.get('edge_head_corridor_tube_width', 0.02))
            
            use_softplus = bool(model_params.get('edge_head_use_softplus', False))
            
            self.edge_head = EdgeDetourHead(
                embedding_dim=int(model_params['embedding_dim']),
                hidden_dim=int(model_params.get('edge_head_hidden_dim', 256)),
                use_euclid=bool(model_params.get('edge_head_use_euclid', True)),
                use_roi=use_roi,
                roi_dim=roi_dim,
                use_corridor=use_corridor,
                corridor_dim=corridor_dim,
                corridor_samples=corridor_samples,
                corridor_use_attention=corridor_use_attention,
                corridor_use_direction=corridor_use_direction,
                corridor_use_tube=corridor_use_tube,
                corridor_tube_width=corridor_tube_width,
                use_softplus=use_softplus,
            )
        
        # Cache for corridor feature map (set by encoder when use_corridor=True)
        self.corridor_fmap: Optional[torch.Tensor] = None

        # Cached tensors for a loaded batch
        self.encoded_nodes: Optional[torch.Tensor] = None   # (B, N+patches, E)
        self.edge_pred: Optional[torch.Tensor] = None       # (B, N, N) or (B, N, k) in sparse mode
        self.edge_bias: Optional[torch.Tensor] = None       # (B, N, N)
        
        # Sparse mode for large-scale problems
        self.sparse_topk_idx: Optional[torch.Tensor] = None  # (B, N, k) - cached sparse indices
        self.edge_sparse_mode: bool = False                  # Whether current batch uses sparse mode

    def pre_forward(self, reset_state):
        """Encode a new batch and (optionally) pre-compute edge bias.
        
        For large-scale problems (N > edge_sparse_threshold), uses sparse mode
        to only compute edge predictions for top-k Euclidean neighbors.
        """
        # Encode nodes (optionally with SatDINO vision stream)
        # 方案B: 传递距离矩阵到encoder（如果启用）
        distance_matrix = None
        if self.model_params.get('use_distance_in_encoder', False):
            distance_matrix = getattr(reset_state, 'distance_matrix', None)
        
        self.encoded_nodes = self.encoder(
            reset_state.problems,
            reset_state.xy_img,
            satdino_fmap=getattr(reset_state, 'satdino_fmap', None),
            distance_matrix=distance_matrix,  # 方案B: 距离矩阵注入到encoder
        )
        self.decoder.set_kv(self.encoded_nodes, node_size=reset_state.problems.size(1))

        self.edge_pred = None
        self.edge_bias = None
        self.sparse_topk_idx = None
        self.edge_sparse_mode = False

        if self.use_edge_head and self.edge_head is not None:
            node_size = reset_state.problems.size(1)
            node_tokens = self.encoded_nodes[:, :node_size, :]
            # Optional: node-aligned ROI embeddings from encoder (for edge head)
            # When using ROI-Node fusion mode, node_tokens already contain ROI info,
            # so we don't pass separate roi_embed to edge head.
            roi_node_fusion_mode = getattr(self.encoder, 'roi_node_fusion_mode', 'none')
            if roi_node_fusion_mode == 'concat_linear_residual':
                roi_tokens = None  # Node features already fused with ROI
            else:
                roi_tokens = getattr(self.encoder, 'cached_node_roi', None)
            # Pass precomputed Euclidean distance matrix if available (for correct detour calculation)
            euclid_dist = getattr(reset_state, 'euclid_distance_matrix', None)
            
            # Get corridor feature map from encoder (if available)
            # This is the fused spatial feature map used for corridor sampling
            self.corridor_fmap = getattr(self.encoder, 'cached_corridor_fmap', None)
            
            # ============ Sparse mode decision ============
            # Use sparse mode for large-scale problems to reduce O(N²) to O(N*k)
            sparse_threshold = int(self.model_params.get('edge_sparse_threshold', 50))
            sparse_k = int(self.model_params.get('edge_sparse_k', 10))
            use_sparse = node_size > sparse_threshold
            
            if use_sparse:
                # Compute top-k Euclidean neighbors for sparse mode
                if euclid_dist is not None:
                    d_e = euclid_dist
                else:
                    d_e = EdgeDetourHead.compute_euclid_from_coords(reset_state.problems)
                
                # Exclude self by adding large value to diagonal
                d_e_masked = d_e + torch.eye(node_size, device=d_e.device, dtype=d_e.dtype).unsqueeze(0) * 1e6
                
                # Get top-k nearest neighbors (smallest Euclidean distances)
                # k should not exceed N-1
                k = min(sparse_k, node_size - 1)
                self.sparse_topk_idx = torch.topk(d_e_masked, k=k, largest=False, dim=-1).indices  # (B, N, k)
                self.edge_sparse_mode = True
                
                # Compute sparse edge predictions
                self.edge_pred = self.edge_head(
                    node_tokens, reset_state.problems, euclid_dist,
                    sparse_idx=self.sparse_topk_idx,
                    roi_embed=roi_tokens,
                    corridor_fmap=self.corridor_fmap,
                )  # (B, N, k)
            else:
                # Original dense mode
                # Explicitly reset sparse mode state to avoid stale values from previous forward passes
                # (important for curriculum learning or mixed N evaluation in the same process)
                self.edge_sparse_mode = False
                self.sparse_topk_idx = None
                self.edge_pred = self.edge_head(
                    node_tokens, reset_state.problems, euclid_dist,
                    sparse_idx=None,
                    roi_embed=roi_tokens,
                    corridor_fmap=self.corridor_fmap,
                )  # (B, N, N)

            # Detour is theoretically >= 1, hence log-detour >= 0.
            # Clamping helps stabilize logit bias injection and removes rare numerical artifacts.
            if bool(self.model_params.get('edge_pred_nonnegative', True)):
                self.edge_pred = torch.clamp(self.edge_pred, min=0.0)

            # Edge bias (only supported in dense mode currently)
            if self.use_edge_bias:
                if self.edge_sparse_mode:
                    # Sparse mode doesn't support edge_bias injection into decoder
                    # This is acceptable since current config has use_edge_bias=False
                    pass
                else:
                    alpha = float(self.model_params.get('edge_bias_alpha', 1.0))
                    bias = -alpha * self.edge_pred  # larger detour => lower probability

                    clip = self.model_params.get('edge_bias_clip', None)
                    if clip is not None:
                        clip = float(clip)
                        bias = torch.clamp(bias, -clip, clip)

                    self.edge_bias = bias

        self.decoder.set_edge_bias(self.edge_bias)

    def forward(self, state):
        batch_size = state.BATCH_IDX.size(0)
        pomo_size = state.BATCH_IDX.size(1)

        if state.current_node is None:
            selected = torch.arange(pomo_size, device=state.BATCH_IDX.device)[None, :].expand(batch_size, pomo_size)
            prob = torch.ones(size=(batch_size, pomo_size), device=state.BATCH_IDX.device)

            encoded_first_node = _get_encoding(self.encoded_nodes, selected)
            self.decoder.set_q1(encoded_first_node)
        else:
            encoded_last_node = _get_encoding(self.encoded_nodes, state.current_node)
            probs = self.decoder(encoded_last_node, ninf_mask=state.ninf_mask, current_node=state.current_node)

            if self.training or self.model_params.get('eval_type', 'softmax') == 'softmax':
                selected = probs.reshape(batch_size * pomo_size, -1).multinomial(1) \
                    .squeeze(dim=1).reshape(batch_size, pomo_size)

                prob = probs[state.BATCH_IDX, state.POMO_IDX, selected].reshape(batch_size, pomo_size)
            else:
                selected = probs.argmax(dim=2)
                prob = None

        return selected, prob

    # ------------------------
    # Edge auxiliary losses
    # ------------------------

    def get_edge_prediction(self) -> Optional[torch.Tensor]:
        return self.edge_pred

    def compute_edge_supervised_loss(
        self,
        problems: torch.Tensor,
        distance_matrix: torch.Tensor,
        euclid_distance_matrix: Optional[torch.Tensor] = None,
        unreachable_threshold: Optional[float] = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Supervised regression loss for edge prediction.
        
        Target is true log-detour: log(d_road / (d_euclid + eps)), clamped >= 0.
        Uses Smooth L1 (Huber) loss for robustness to outliers.
        Supports both dense and sparse mode.
        
        This method provides backward compatibility with trainer configs that
        enable 'edge_supervised' loss.
        
        Args:
            problems: (B, N, 2*num_objectives) node coordinates
            distance_matrix: (B, N, N) road network distance matrix
            euclid_distance_matrix: (B, N, N) Euclidean distance matrix (optional)
            unreachable_threshold: Threshold for unreachable edges (optional)
            eps: Small epsilon for numerical stability
            
        Returns:
            Supervised loss value
        """
        if self.edge_pred is None:
            return torch.zeros((), device=distance_matrix.device)
        
        B, N, _ = distance_matrix.shape
        
        # Compute Euclidean distance if not provided
        if euclid_distance_matrix is not None:
            d_e = euclid_distance_matrix
        else:
            d_e = EdgeDetourHead.compute_euclid_from_coords(problems, eps=eps)
        
        # Compute true log-detour target
        detour_ratio = distance_matrix / (d_e + eps)
        target = torch.log(detour_ratio.clamp(min=1.0))  # (B, N, N)
        
        # Build valid mask (off-diagonal, reachable edges)
        valid = torch.ones_like(target, dtype=target.dtype)
        # Exclude diagonal (self-loops)
        valid = valid * (1.0 - torch.eye(N, device=target.device, dtype=target.dtype).unsqueeze(0))
        # Exclude unreachable edges if threshold is set
        if unreachable_threshold is not None:
            valid = valid * (distance_matrix < float(unreachable_threshold)).to(target.dtype)
        
        # Handle sparse vs dense mode
        if getattr(self, 'edge_sparse_mode', False) and self.sparse_topk_idx is not None:
            # Sparse mode: only compute loss for sparse edges
            sparse_idx = self.sparse_topk_idx  # (B, N, K)
            pred = self.edge_pred  # (B, N, K)
            
            # Gather target and valid mask for sparse edges
            target_sparse = torch.gather(target, 2, sparse_idx)
            valid_sparse = torch.gather(valid, 2, sparse_idx)
            
            # Smooth L1 loss
            loss_elem = F.smooth_l1_loss(pred, target_sparse, reduction='none')
            return (loss_elem * valid_sparse).sum() / (valid_sparse.sum() + 1e-8)
        else:
            # Dense mode
            pred = self.edge_pred  # (B, N, N)
            
            # Smooth L1 loss
            loss_elem = F.smooth_l1_loss(pred, target, reduction='none')
            return (loss_elem * valid).sum() / (valid.sum() + 1e-8)

    def compute_edge_hard_ranking_loss(
        self,
        problems: torch.Tensor,
        distance_matrix: torch.Tensor,
        euclid_distance_matrix: Optional[torch.Tensor] = None,
        euclid_topk: int = 5,
        margin: float = 0.5,
        unreachable_threshold: Optional[float] = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Hard-negative ranking loss within Euclidean-near neighbors.

        For each node i, among Euclidean top-k nearest candidates, pick:
            pos = road-nearest, neg = road-farthest
        Enforce:
            pred(i,pos) + margin <= pred(i,neg)

        pred is log-detour proxy: larger => worse.
        
        Supports both dense mode (edge_pred: B,N,N) and sparse mode (edge_pred: B,N,k).
        """
        if self.edge_pred is None:
            return torch.zeros((), device=problems.device)

        B, N, _ = distance_matrix.shape
        k = int(min(max(1, euclid_topk), max(1, N - 1)))
        
        # Check if we're in sparse mode
        if getattr(self, 'edge_sparse_mode', False) and self.sparse_topk_idx is not None:
            # ============ Sparse mode ============
            # edge_pred: (B, N, k_sparse)
            # sparse_topk_idx: (B, N, k_sparse) - already sorted by Euclidean distance
            
            sparse_idx = self.sparse_topk_idx  # (B, N, k_sparse) 
            k_sparse = sparse_idx.size(-1)
            
            # Use at most k neighbors from the sparse k_sparse neighbors
            # sparse_topk_idx is already sorted by Euclidean distance (ascending)
            k_use = min(k, k_sparse)
            
            # Take the first k_use (closest Euclidean neighbors)
            topk_idx = sparse_idx[:, :, :k_use]  # (B, N, k_use)
            pred_sparse = self.edge_pred[:, :, :k_use]  # (B, N, k_use)
            
            # Gather road distances for these k neighbors
            d_road_cand = torch.gather(distance_matrix, 2, topk_idx)  # (B, N, k_use)
            
            if unreachable_threshold is not None:
                d_road_cand = d_road_cand.clone()
                d_road_cand[d_road_cand >= float(unreachable_threshold)] = 1e6
            
            # Find pos (road-nearest) and neg (road-farthest) within k neighbors
            pos_in_k = d_road_cand.argmin(dim=-1, keepdim=True)  # (B, N, 1)
            neg_in_k = d_road_cand.argmax(dim=-1, keepdim=True)  # (B, N, 1)
            
            # Gather predictions for pos and neg
            # In sparse mode, we directly index into pred_sparse using pos_in_k/neg_in_k
            pred_pos = torch.gather(pred_sparse, 2, pos_in_k).squeeze(-1)  # (B, N)
            pred_neg = torch.gather(pred_sparse, 2, neg_in_k).squeeze(-1)  # (B, N)
            
        else:
            # ============ Dense mode (original logic) ============
            # edge_pred: (B, N, N)
            
            # Use precomputed Euclidean distance if available (correct normalization)
            if euclid_distance_matrix is not None:
                d_e = euclid_distance_matrix
            else:
                # Fallback: compute from coordinates (may have scale mismatch!)
                d_e = EdgeDetourHead.compute_euclid_from_coords(problems, eps=eps)  # (B,N,N)

            # Exclude self
            d_e = d_e + torch.eye(N, device=d_e.device, dtype=d_e.dtype).unsqueeze(0) * 1e6

            topk_idx = torch.topk(d_e, k=k, largest=False, dim=-1).indices  # (B,N,k)
            d_road_cand = torch.gather(distance_matrix, 2, topk_idx)  # (B,N,k)

            if unreachable_threshold is not None:
                d_road_cand = d_road_cand.clone()
                d_road_cand[d_road_cand >= float(unreachable_threshold)] = 1e6

            pos_in_k = d_road_cand.argmin(dim=-1, keepdim=True)  # (B,N,1)
            neg_in_k = d_road_cand.argmax(dim=-1, keepdim=True)

            pos_j = torch.gather(topk_idx, 2, pos_in_k).squeeze(-1)  # (B,N)
            neg_j = torch.gather(topk_idx, 2, neg_in_k).squeeze(-1)

            pred = self.edge_pred
            pred_pos = torch.gather(pred, 2, pos_j.unsqueeze(-1)).squeeze(-1)  # (B,N)
            pred_neg = torch.gather(pred, 2, neg_j.unsqueeze(-1)).squeeze(-1)

        loss = F.relu(float(margin) + pred_pos - pred_neg)
        return loss.mean()

    def compute_edge_multilevel_ranking_loss(
        self,
        problems: torch.Tensor,
        distance_matrix: torch.Tensor,
        euclid_distance_matrix: Optional[torch.Tensor] = None,
        k_levels: list = [5, 10],
        level_weights: list = None,
        margin: float = 0.5,
        unreachable_threshold: Optional[float] = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Multi-level Hard-negative ranking loss.

        For each node i, at each level k in k_levels:
            - Among Euclidean top-k nearest candidates, pick:
                pos = road-nearest, neg = road-farthest
            - Enforce: pred(i,pos) + margin <= pred(i,neg)

        This learns both fine-grained (small k) and coarse-grained (large k)
        road structure patterns simultaneously.

        Args:
            problems: (B, N, 2*num_objectives) node coordinates
            distance_matrix: (B, N, N) road network distance matrix
            euclid_distance_matrix: (B, N, N) Euclidean distance matrix (optional)
            k_levels: List of k values for multi-level mining, e.g., [5, 10]
            level_weights: Weights for each level (default: equal weights)
            margin: Ranking margin
            unreachable_threshold: Threshold for unreachable edges
            eps: Small epsilon for numerical stability

        Returns:
            Averaged ranking loss across all levels
        """
        if self.edge_pred is None:
            return torch.zeros((), device=problems.device)

        B, N, _ = distance_matrix.shape

        # Default: equal weights
        if level_weights is None:
            level_weights = [1.0] * len(k_levels)

        # Ensure k_levels is sorted and valid
        k_levels = [min(max(1, k), N - 1) for k in sorted(k_levels)]
        k_max = max(k_levels)

        # Check sparse mode
        if getattr(self, 'edge_sparse_mode', False) and self.sparse_topk_idx is not None:
            # Sparse mode: use cached sparse indices
            sparse_idx = self.sparse_topk_idx  # (B, N, k_sparse)
            k_sparse = sparse_idx.size(-1)

            total_loss = torch.zeros((), device=problems.device)

            for i, k in enumerate(k_levels):
                k_use = min(k, k_sparse)
                topk_idx = sparse_idx[:, :, :k_use]
                pred_sparse = self.edge_pred[:, :, :k_use]

                d_road_cand = torch.gather(distance_matrix, 2, topk_idx)

                if unreachable_threshold is not None:
                    d_road_cand = d_road_cand.clone()
                    d_road_cand[d_road_cand >= float(unreachable_threshold)] = 1e6

                pos_in_k = d_road_cand.argmin(dim=-1, keepdim=True)
                neg_in_k = d_road_cand.argmax(dim=-1, keepdim=True)

                pred_pos = torch.gather(pred_sparse, 2, pos_in_k).squeeze(-1)
                pred_neg = torch.gather(pred_sparse, 2, neg_in_k).squeeze(-1)

                loss_k = F.relu(float(margin) + pred_pos - pred_neg).mean()
                total_loss = total_loss + level_weights[i] * loss_k

            return total_loss / sum(level_weights)

        else:
            # Dense mode
            if euclid_distance_matrix is not None:
                d_e = euclid_distance_matrix
            else:
                d_e = EdgeDetourHead.compute_euclid_from_coords(problems, eps=eps)

            # Exclude self
            d_e = d_e + torch.eye(N, device=d_e.device, dtype=d_e.dtype).unsqueeze(0) * 1e6

            # Do topk once for the largest k
            topk_idx_full = torch.topk(d_e, k=k_max, largest=False, dim=-1).indices  # (B, N, k_max)
            d_road_full = torch.gather(distance_matrix, 2, topk_idx_full)  # (B, N, k_max)

            if unreachable_threshold is not None:
                d_road_full = d_road_full.clone()
                d_road_full[d_road_full >= float(unreachable_threshold)] = 1e6

            pred = self.edge_pred
            total_loss = torch.zeros((), device=problems.device)

            for i, k in enumerate(k_levels):
                # Use first k neighbors
                topk_idx = topk_idx_full[:, :, :k]
                d_road_cand = d_road_full[:, :, :k]

                pos_in_k = d_road_cand.argmin(dim=-1, keepdim=True)
                neg_in_k = d_road_cand.argmax(dim=-1, keepdim=True)

                pos_j = torch.gather(topk_idx, 2, pos_in_k).squeeze(-1)
                neg_j = torch.gather(topk_idx, 2, neg_in_k).squeeze(-1)

                pred_pos = torch.gather(pred, 2, pos_j.unsqueeze(-1)).squeeze(-1)
                pred_neg = torch.gather(pred, 2, neg_j.unsqueeze(-1)).squeeze(-1)

                loss_k = F.relu(float(margin) + pred_pos - pred_neg).mean()
                total_loss = total_loss + level_weights[i] * loss_k

            return total_loss / sum(level_weights)

    def compute_edge_symmetry_loss(
        self,
        reduction: str = 'mean',
    ) -> torch.Tensor:
        """Symmetry consistency loss: pred(i,j) should approximately equal pred(j,i).
        
        This encourages the model to learn symmetric edge predictions, which is
        appropriate for undirected road networks where travel cost from A to B
        is similar to B to A.
        
        Args:
            reduction: 'mean' or 'sum'
            
        Returns:
            Symmetry loss (L1 distance between pred[i,j] and pred[j,i])
        """
        if self.edge_pred is None:
            return torch.zeros((), device=next(self.parameters()).device)
        
        # Only works in dense mode (sparse mode predictions are not symmetric by design)
        if getattr(self, 'edge_sparse_mode', False):
            # In sparse mode, we can compute symmetry for the edges we have
            # by comparing pred[i,j] with pred[j,i] where both exist
            if self.sparse_topk_idx is not None:
                B, N, K = self.sparse_topk_idx.shape
                pred = self.edge_pred  # (B, N, K)
                sparse_idx = self.sparse_topk_idx  # (B, N, K)
                
                # For each edge (i, neighbor_k), find if the reverse edge (neighbor_k, i) exists
                # This is computationally expensive for large K, so we sample
                # For simplicity, we skip sparse mode symmetry loss
                return torch.zeros((), device=pred.device)
        
        pred = self.edge_pred  # (B, N, N)
        pred_t = pred.transpose(1, 2)  # (B, N, N)
        
        # L1 symmetry loss
        sym_diff = (pred - pred_t).abs()
        
        # Exclude diagonal (self-loops should be 0 anyway)
        N = pred.size(1)
        mask = 1.0 - torch.eye(N, device=pred.device, dtype=pred.dtype).unsqueeze(0)
        sym_diff = sym_diff * mask
        
        if reduction == 'mean':
            # Mean over all off-diagonal entries
            return sym_diff.sum() / (mask.sum() * pred.size(0) + 1e-8)
        else:
            return sym_diff.sum()
    
    def compute_edge_huber_loss(
        self,
        distance_matrix: torch.Tensor,
        euclid_distance_matrix: Optional[torch.Tensor] = None,
        problems: Optional[torch.Tensor] = None,
        delta: float = 1.0,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Huber (smooth L1) loss for edge prediction supervision.
        
        Computes loss between predicted log-detour and true log-detour.
        Huber loss is more robust to outliers than L2 loss.
        
        Args:
            distance_matrix: (B, N, N) road network distance matrix
            euclid_distance_matrix: (B, N, N) Euclidean distance matrix (optional)
            problems: (B, N, 2*num_objectives) node coordinates (for computing euclid if not provided)
            delta: Huber loss delta parameter
            eps: Small epsilon for numerical stability
            
        Returns:
            Huber loss value
        """
        if self.edge_pred is None:
            return torch.zeros((), device=distance_matrix.device)
        
        B, N, _ = distance_matrix.shape
        
        # Compute Euclidean distance if not provided
        if euclid_distance_matrix is not None:
            d_euclid = euclid_distance_matrix
        elif problems is not None:
            d_euclid = EdgeDetourHead.compute_euclid_from_coords(problems, eps=eps)
        else:
            # Cannot compute detour without Euclidean distance
            return torch.zeros((), device=distance_matrix.device)
        
        # Compute true log-detour: log(d_road / (d_euclid + eps))
        # Detour ratio = d_road / d_euclid, should be >= 1
        detour_ratio = distance_matrix / (d_euclid + eps)
        log_detour_true = torch.log(detour_ratio.clamp(min=1.0))
        
        # Handle sparse vs dense mode
        if getattr(self, 'edge_sparse_mode', False) and self.sparse_topk_idx is not None:
            # Sparse mode: only compute loss for sparse edges
            sparse_idx = self.sparse_topk_idx  # (B, N, K)
            pred = self.edge_pred  # (B, N, K)
            
            # Gather true log-detour for sparse edges
            log_detour_sparse = torch.gather(log_detour_true, 2, sparse_idx)
            
            # Huber loss
            loss = F.smooth_l1_loss(pred, log_detour_sparse, beta=delta)
        else:
            # Dense mode
            pred = self.edge_pred  # (B, N, N)
            
            # Exclude diagonal
            mask = 1.0 - torch.eye(N, device=pred.device, dtype=pred.dtype).unsqueeze(0)
            
            # Huber loss with mask
            diff = pred - log_detour_true
            abs_diff = diff.abs()
            quadratic = torch.clamp(abs_diff, max=delta)
            linear = abs_diff - quadratic
            huber = 0.5 * quadratic ** 2 + delta * linear
            
            # Apply mask and compute mean
            loss = (huber * mask).sum() / (mask.sum() * B + 1e-8)
        
        return loss


def _get_encoding(encoded_nodes, node_index_to_pick):
    # encoded_nodes.shape: (batch, problem, embedding)
    # node_index_to_pick.shape: (batch, pomo)

    batch_size = node_index_to_pick.size(0)
    pomo_size = node_index_to_pick.size(1)
    embedding_dim = encoded_nodes.size(2)

    gathering_index = node_index_to_pick[:, :, None].expand(batch_size, pomo_size, embedding_dim)
    picked_nodes = encoded_nodes.gather(dim=1, index=gathering_index)
    return picked_nodes


########################################
# ENCODER
########################################

def sample_basemap_roi(
    basemap: torch.Tensor,
    coords01: torch.Tensor,
    k: int = 11,
    pool: str = "mean_max",
    boundary_aware: bool = False,
) -> torch.Tensor:
    """
    Sample a KxK ROI around each node.

    Args:
        basemap: (B, C, H, W)
        coords01: (B, N, 2) in [0,1], where coords01[...,0] maps to H, coords01[...,1] maps to W
        k: odd integer ROI size, e.g., 11/15
        pool:
            - "mean" | "max" | "mean_max": pool ROI into (B,N,C) or (B,N,2C)
            - "none": return raw ROI patches (B,N,C,k,k) for richer patch-embedding-style encoding
        boundary_aware: if True, adjust ROI center for edge nodes to maximize valid pixels
                       (shift ROI to stay within image bounds instead of padding)

    Returns:
        If pool != "none": feat: (B, N, C) or (B, N, 2C)
        If pool == "none": patches: (B, N, C, k, k)
    """
    assert k % 2 == 1, "k should be odd"
    B, C, H, W = basemap.shape
    coords01 = torch.clamp(coords01, 0.0, 1.0)

    # ROI half-size in normalized coords
    r = (k - 1) // 2
    # Half-width in normalized [0,1] space
    half_h = r / max(1, (H - 1))
    half_w = r / max(1, (W - 1))

    if boundary_aware:
        # Adjust ROI center to keep ROI within image bounds
        # coords01[..., 0] = row (H), coords01[..., 1] = col (W)
        adj_h = torch.clamp(coords01[..., 0], min=half_h, max=1.0 - half_h)
        adj_w = torch.clamp(coords01[..., 1], min=half_w, max=1.0 - half_w)
        sample_coords = torch.stack([adj_h, adj_w], dim=-1)
    else:
        sample_coords = coords01

    # base grid (B,N,2) in [-1,1], grid_sample expects (x=W, y=H)
    gx = sample_coords[..., 1] * 2.0 - 1.0  # W
    gy = sample_coords[..., 0] * 2.0 - 1.0  # H
    base = torch.stack([gx, gy], dim=-1)  # (B, N, 2)

    # offsets in normalized coords
    dy = torch.linspace(-r, r, steps=k, device=basemap.device, dtype=basemap.dtype) * (2.0 / max(1, (H - 1)))
    dx = torch.linspace(-r, r, steps=k, device=basemap.device, dtype=basemap.dtype) * (2.0 / max(1, (W - 1)))
    oy, ox = torch.meshgrid(dy, dx, indexing="ij")           # (k,k)
    offset = torch.stack([ox, oy], dim=-1)                   # (k,k,2)  (x,y)

    # build ROI grid: (B, N, k, k, 2) -> (B, N, k*k, 2)
    grid = base[:, :, None, None, :] + offset[None, None, :, :, :]
    grid = grid.view(B, -1, k * k, 2)  # (B, N, k*k, 2)

    # sample: output (B, C, N, k*k)
    sampled = F.grid_sample(
        basemap, grid,
        mode="bilinear",
        padding_mode="zeros",  # Use zeros padding (boundary-aware already adjusts center)
        align_corners=False,   # Better for normalized coords
    )

    # reshape to (B,N,C,k,k)
    patches = sampled.view(B, C, -1, k, k).permute(0, 2, 1, 3, 4).contiguous()

    if pool == "none":
        return patches

    if pool == "mean":
        feat = patches.mean(dim=(3, 4))              # (B,N,C)
    elif pool == "max":
        feat = patches.amax(dim=(3, 4))              # (B,N,C)
    elif pool == "mean_max":
        feat_mean = patches.mean(dim=(3, 4))         # (B,N,C)
        feat_max = patches.amax(dim=(3, 4))          # (B,N,C)
        feat = torch.cat([feat_mean, feat_max], dim=-1)  # (B,N,2C)
    else:
        raise ValueError(f"Unknown pool: {pool}")

    return feat


class TSP_Encoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        encoder_layer_num = self.model_params['encoder_layer_num']
        fusion_layer_num = self.model_params['fusion_layer_num']
        num_objectives = self.model_params['num_objectives']

        coord_dim = 2 * num_objectives
        self.embedding = nn.Linear(coord_dim, embedding_dim)
        
        # ================================================================
        # 方案B: 距离矩阵注入到Encoder
        # ================================================================
        self.use_distance_in_encoder = bool(self.model_params.get('use_distance_in_encoder', False))
        # 方案B变体: 在attention score中加距离bias（方式1）
        self.use_distance_in_attention = bool(self.model_params.get('use_distance_in_attention', False))
        if self.use_distance_in_attention:
            self.distance_attention_beta = float(self.model_params.get('distance_attention_beta', 1.0))
        
        if self.use_distance_in_encoder:
            # 将距离矩阵转换为node特征
            # 对每个node i，使用到所有其他节点的距离作为特征
            # 输入: distance_matrix (B, N, N) -> 输出: (B, N, E)
            # 方案：使用MLP将距离矩阵的每一行投影到embedding维度
            self.distance_proj = nn.Sequential(
                nn.Linear(1, embedding_dim // 4),  # 先投影到较小维度
                nn.ReLU(),
                nn.Linear(embedding_dim // 4, embedding_dim),  # 再投影到embedding维度
                nn.LayerNorm(embedding_dim)
            )
            # 或者：直接使用距离矩阵的统计特征（mean, min, max等）
            # 这里使用更简单的方式：对每个节点，取到其他节点的距离的统计特征
            self.distance_stat_proj = nn.Sequential(
                nn.Linear(3, embedding_dim),  # mean, min, max of distances
                nn.LayerNorm(embedding_dim)
            )
            # 选择使用哪种方式（默认使用统计特征，更稳定）
            self.distance_use_stats = bool(self.model_params.get('distance_use_stats', True))
            self.distance_alpha = nn.Parameter(torch.tensor(0.1))  # 可学习的融合权重
        
        # Patch embedding for image branch
        self.embedding_patch = PatchEmbedding(**model_params)
        
        # Cache for corridor feature map (used by edge head for corridor sampling)
        self.cached_corridor_fmap: Optional[torch.Tensor] = None

        # ================================================================
        # SatDINO Vision Stream + Local Visual Anchoring (for costmap-aux fusion)
        # ================================================================
        self.use_satdino_tokens = bool(self.model_params.get('use_precomputed_satdino', False))
        self.satdino_dim = int(self.model_params.get('satdino_dim', 384))
        # Project SatDINO patch tokens (384) to embedding_dim
        self.satdino_token_proj = nn.Sequential(
            nn.Linear(self.satdino_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        # Fixed 14x14 pos embedding for SatDINO fmap tokens
        self.satdino_pos_emb = nn.Parameter(torch.zeros(1, 14 * 14, embedding_dim))
        nn.init.trunc_normal_(self.satdino_pos_emb, std=0.02)

        # Local anchoring: sample satdino_fmap at node coords and inject into node stream
        self.local_anchor_proj = nn.Sequential(
            nn.Linear(self.satdino_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.local_anchor_alpha = nn.Parameter(torch.tensor(0.10))

        # Aux cost-map head (light decoder) from SatDINO fmap -> seg_logits at img_size
        self.enable_costmap_head = bool(self.model_params.get('costmap_aux_enable', False))
        self.costmap_out_size = int(self.model_params.get('img_size', 128))
        # A lightweight upsampling decoder: 14 -> 28 -> 56 -> 112 -> interpolate to img_size
        # Keep channels small to limit overhead.
        self.costmap_decoder = nn.Sequential(
            nn.Conv2d(self.satdino_dim, 128, kernel_size=1),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 14 -> 28
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 28 -> 56
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),    # 56 -> 112
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self._seg_logits: Optional[torch.Tensor] = None
        
        # ================================================================
        # Scheme A: basemap -> node-level semantic feature injection
        # (Skip PatchEmbedding / layers_img in forward; keep modules for ckpt compatibility.)
        #
        # Typical single-objective layout in env:
        #   img[:,0]   : point canvas
        #   img[:,1:]  : basemap / segmentation probabilities
        # ================================================================
        self.use_node_basemap = bool(self.model_params.get('use_node_basemap', False))
        self.basemap_channel_start = int(self.model_params.get('basemap_channel_start', 1))
        self.basemap_dropout_p = float(self.model_params.get('basemap_dropout_p', 0.0))
        self.basemap_smooth_kernel = self.model_params.get('basemap_smooth_kernel', 1)
        # Separate smooth kernel for global tokens (default=1 means no smoothing for global)
        # Rationale: node ROI benefits from smoothing (suppress alias/noise), 
        # but global tokens need sharp road skeleton/connectivity
        self.global_smooth_kernel = self.model_params.get('global_smooth_kernel', 1)
        
        # Whether to include node-location/point channel(s) in *local* node ROI sampling
        # This allows each node's ROI to "see" nearby node distribution, helping learn spatial relationships
        self.local_use_point_channel = bool(self.model_params.get('local_use_point_channel', True))

        # Whether local ROI tokens are allowed to participate in node/img fusion.
        # If False: local ROI is still sampled and cached (for edge head), but:
        #   - NOT injected into node stream
        #   - NOT included as img-stream tokens
        # Only global tokens (if enabled) are fused with node tokens.
        self.local_roi_in_fusion = bool(self.model_params.get('local_roi_in_fusion', True))
        
        # Whether to run image-branch transformer layers even when using node-level basemap scheme
        # This ensures global tokens are feature-extracted before fusion (not just raw statistics)
        self.use_img_layers_when_node_basemap = bool(self.model_params.get('use_img_layers_when_node_basemap', True))
        
        # Inject node ROI image token into node stream at each encoder layer (pre-fusion)
        # Uses lightweight residual injection with learnable scalar alpha per layer
        self.roi_inject_each_layer = bool(self.model_params.get('roi_inject_each_layer', True))
        self.roi_inject_init = float(self.model_params.get('roi_inject_init', 0.10))

        # ================================================================
        # NEW: Treat local ROI as independent image-modality tokens (recommended)
        # - Do NOT inject bm_node into node stream
        # - Put local ROI tokens into img stream, fuse via bottleneck (EncoderFusionLayer)
        # This keeps node tokens purely from coordinates (graph structure clean)
        # and lets the model use cross-attention to selectively read ROI information
        # ================================================================
        self.local_roi_as_img_tokens = bool(self.model_params.get('local_roi_as_img_tokens', False))
        self.local_roi_add_pos = bool(self.model_params.get('local_roi_add_pos', True))
        self.local_roi_add_type = bool(self.model_params.get('local_roi_add_type', True))

        # ================================================================
        # ROI-Node Fusion: Concatenate node features with ROI features,
        # project back to embedding_dim, and add as weighted residual.
        # Applied AFTER pre-fusion self-attention, BEFORE fusion layers.
        # ================================================================
        self.roi_node_fusion_mode = str(self.model_params.get('roi_node_fusion_mode', 'none'))
        self.roi_node_fusion_alpha_init = float(self.model_params.get('roi_node_fusion_alpha_init', 0.1))
        self.roi_node_fusion_use_refined = bool(self.model_params.get('roi_node_fusion_use_refined', False))
        
        # ================================================================
        # Ablation: No Global Image Mode
        # - encoder_drop_img_tokens: Only return node tokens from encoder
        # - use_mean_pool_global_context: Decoder uses mean pooling of nodes
        # ================================================================
        self.encoder_drop_img_tokens = bool(self.model_params.get('encoder_drop_img_tokens', False))

        if self.use_node_basemap:
            in_channels = int(self.model_params.get('in_channels', 1))
            
            # Sanity check: when use_node_basemap=True, we need actual basemap channels
            # (not just point channel) to avoid dimension mismatch in ROI encoding
            assert in_channels > self.basemap_channel_start, (
                f"use_node_basemap=True requires in_channels ({in_channels}) > "
                f"basemap_channel_start ({self.basemap_channel_start}). "
                f"Otherwise there's no basemap data to sample from."
            )
            
            c_bm = in_channels - self.basemap_channel_start  # guaranteed > 0 by assertion above
            # Local ROI can optionally include point/location channel(s)
            # This allows each node's ROI to "see" nearby node distribution
            c_local = c_bm + (self.basemap_channel_start if self.local_use_point_channel else 0)
            hidden = int(self.model_params.get('basemap_node_hidden_dim', embedding_dim))

            # --- ROI encoding mode ---
            # "stats": mean/max/mean_max over ROI (legacy, very compressed)
            # "flat" : ViT-style flatten + Linear on ROI patch (Scheme A)
            # "cnn"  : small CNN + pool + projection on ROI patch (Scheme B)
            self.basemap_roi_embed = str(self.model_params.get('basemap_roi_embed', 'stats')).lower()
            self.basemap_roi_k = int(self.model_params.get('basemap_roi_k', 11))
            self.basemap_roi_pool = str(self.model_params.get('basemap_roi_pool', 'mean_max'))
            # Default scales changed from (1,2,4) to (2,4) for larger receptive field
            # This captures broader road structure while avoiding fine-grained texture noise
            self.basemap_scales = tuple(self.model_params.get('basemap_scales', (2, 4)))

            # Project basemap ROI -> embedding_dim
            # Use c_local (which may include point channel) for local ROI input dimensions
            if self.basemap_roi_embed == 'stats':
                mult = 2 if self.basemap_roi_pool == 'mean_max' else 1
                # IMPORTANT: _build_multiscale_feat() concatenates across scales
                in_dim = c_local * mult * max(1, len(self.basemap_scales))

                self.basemap_node_proj = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden, embedding_dim),
                )
                self.basemap_token_proj = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden, embedding_dim),
                )

            elif self.basemap_roi_embed == 'flat':
                # Downsample ROI to a fixed spatial size before flattening to control params/overfit
                self.basemap_roi_ds = int(self.model_params.get('basemap_roi_ds', min(self.basemap_roi_k, 16)))
                # Use c_local to include point channel if enabled
                in_dim_flat = c_local * self.basemap_roi_ds * self.basemap_roi_ds
                self.roi_flat = nn.Sequential(
                    nn.Linear(in_dim_flat, hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                )

                # Multi-scale fusion (tokens per scale -> token)
                self.basemap_scales_fuse = str(self.model_params.get('basemap_scales_fuse', 'concat_linear')).lower()
                if len(self.basemap_scales) > 1 and self.basemap_scales_fuse == 'concat_linear':
                    self.basemap_scale_fuse_proj = nn.Sequential(
                        nn.Linear(embedding_dim * len(self.basemap_scales), embedding_dim),
                        nn.ReLU(inplace=True),
                        nn.Linear(embedding_dim, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                    )
                else:
                    self.basemap_scale_fuse_proj = None

            elif self.basemap_roi_embed == 'cnn':
                # A small CNN encoder for ROI patch -> embedding token
                hcnn = int(self.model_params.get('basemap_roi_cnn_hidden', max(32, embedding_dim // 4)))
                self.roi_cnn_pool_size = int(self.model_params.get('basemap_roi_cnn_pool_size', 4))
                pool_sz = self.roi_cnn_pool_size
                self._c_local = c_local  # Store for sharing check
                self._hcnn = hcnn        # Store for sharing check
                # Use c_local to include point channel if enabled
                self.roi_cnn = nn.Sequential(
                    nn.Conv2d(c_local, hcnn, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hcnn, hcnn, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hcnn, hcnn, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((pool_sz, pool_sz)),  # (4,4) retains more spatial info than (1,1)
                )
                self.roi_cnn_fc = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(hcnn * pool_sz * pool_sz, embedding_dim),  # hcnn*16 -> embedding_dim
                    nn.LayerNorm(embedding_dim),
                )

                self.basemap_scales_fuse = str(self.model_params.get('basemap_scales_fuse', 'concat_linear')).lower()
                if len(self.basemap_scales) > 1 and self.basemap_scales_fuse == 'concat_linear':
                    self.basemap_scale_fuse_proj = nn.Sequential(
                        nn.Linear(embedding_dim * len(self.basemap_scales), embedding_dim),
                        nn.ReLU(inplace=True),
                        nn.Linear(embedding_dim, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                    )
                else:
                    self.basemap_scale_fuse_proj = None

            else:
                raise ValueError(f"Unknown basemap_roi_embed: {self.basemap_roi_embed}")

            # Whether to perform initial fusion (inject basemap features into node embeddings)
            # When disabled, only per-layer injection is used (roi_inject_each_layer)
            self.use_initial_fusion = bool(self.model_params.get('use_initial_fusion', True))
            
            # Learned alpha to control how much basemap feature is injected into each node
            # use_basemap_gate controls whether to use alpha injection or concat+projection
            self.use_basemap_gate = bool(self.model_params.get('use_basemap_gate', True))
            if self.use_initial_fusion:
                if self.use_basemap_gate:
                    # Use learnable scalar alpha (same as per-layer injection for consistency)
                    # tanh bounds the value to [-1, 1], initialized small for stability
                    self.basemap_alpha = nn.Parameter(torch.tensor(self.roi_inject_init))
                    self.basemap_fusion_proj = None
                else:
                    # No alpha: use concatenation + projection instead of direct addition
                    # This preserves information from both coord_emb and bm_node
                    self.basemap_alpha = None
                    self.basemap_fusion_proj = nn.Sequential(
                        nn.Linear(embedding_dim * 2, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                        nn.ReLU(inplace=True),
                        nn.Linear(embedding_dim, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                    )
            else:
                # No initial fusion: basemap features only injected via per-layer mechanism
                self.basemap_alpha = None
                self.basemap_fusion_proj = None

            # --- Optional: shared global tokens (coarse map context) ---
            self.use_global_tokens = bool(self.model_params.get('use_global_tokens', False))
            self.global_pool_hw = self.model_params.get('global_pool_hw', (96, 96))
            self.global_grid = self.model_params.get('global_grid', (2, 2))
            self.global_pool = str(self.model_params.get('global_pool', self.basemap_roi_pool))
            
            # Whether to include point channel (node positions) in global tokens
            # This allows global tokens to "see" the node distribution pattern
            self.global_use_point_channel = bool(self.model_params.get('global_use_point_channel', False))
            
            # Calculate input channels for global CNN/projection
            # c_bm = basemap channels only; c_global = basemap + optional point channel
            if self.global_use_point_channel:
                c_global = c_bm + self.basemap_channel_start  # basemap + point channel(s)
            else:
                c_global = c_bm
            
            # Separate ROI embed mode for global tokens (default: same as local, or 'cnn')
            # This allows local to use 'flat' while global uses 'cnn'
            self.global_roi_embed = str(self.model_params.get('global_roi_embed', self.basemap_roi_embed)).lower()
            
            if self.global_roi_embed == 'flat':
                self.global_patch_ds = int(self.model_params.get('global_patch_ds', getattr(self, 'basemap_roi_ds', 16)))
            else:
                self.global_patch_ds = int(self.model_params.get('global_patch_ds', 0))  # unused for stats/cnn

            if self.use_global_tokens:
                self.global_pos_proj = nn.Sequential(
                    nn.Linear(2, embedding_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(embedding_dim, embedding_dim),
                )

                if self.global_roi_embed == 'stats':
                    mult_g = 2 if self.global_pool == 'mean_max' else 1
                    in_dim_g = c_global * mult_g  # Use c_global (includes point channel if enabled)
                    self.basemap_global_proj = nn.Sequential(
                        nn.Linear(in_dim_g, hidden),
                        nn.ReLU(inplace=True),
                        nn.Linear(hidden, embedding_dim),
                    )
                elif self.global_roi_embed == 'cnn':
                    # Check if we should share CNN with local ROI
                    self.share_local_global_cnn = bool(self.model_params.get('share_local_global_cnn', False))
                    self.share_local_global_mlp = bool(self.model_params.get('share_local_global_mlp', False))
                    hcnn_g = int(self.model_params.get('global_roi_cnn_hidden', max(32, embedding_dim // 4)))
                    self.global_cnn_pool_size = int(self.model_params.get('global_roi_cnn_pool_size', 4))
                    pool_sz_g = self.global_cnn_pool_size
                    
                    # Check if sharing CNN is possible (same input channels and hidden dim)
                    can_share_cnn = (
                        self.share_local_global_cnn and 
                        self.basemap_roi_embed == 'cnn' and
                        hasattr(self, '_c_local') and 
                        c_global == self._c_local and
                        hcnn_g == self._hcnn
                    )
                    
                    # Check if sharing MLP is possible (same pool size and hidden dim)
                    can_share_mlp = (
                        self.share_local_global_mlp and
                        can_share_cnn and  # MLP sharing requires CNN sharing
                        pool_sz_g == self.roi_cnn_pool_size  # Same pool size
                    )
                    
                    if can_share_cnn:
                        # Share the CNN conv layers with local ROI
                        # Note: We share roi_cnn but use separate pool sizes via adaptive pooling
                        self.global_roi_cnn = None  # Will use self.roi_cnn instead
                        self._global_share_cnn = True
                        # Global needs its own adaptive pool if pool size differs
                        if pool_sz_g != self.roi_cnn_pool_size:
                            self.global_adaptive_pool = nn.AdaptiveAvgPool2d((pool_sz_g, pool_sz_g))
                        else:
                            self.global_adaptive_pool = None
                    else:
                        # Separate CNN for global tokens
                        self._global_share_cnn = False
                        self.global_roi_cnn = nn.Sequential(
                            nn.Conv2d(c_global, hcnn_g, kernel_size=3, padding=1),
                            nn.ReLU(inplace=True),
                            nn.Conv2d(hcnn_g, hcnn_g, kernel_size=3, stride=2, padding=1),
                            nn.ReLU(inplace=True),
                            nn.Conv2d(hcnn_g, hcnn_g, kernel_size=3, stride=2, padding=1),
                            nn.ReLU(inplace=True),
                            nn.AdaptiveAvgPool2d((pool_sz_g, pool_sz_g)),
                        )
                        if self.share_local_global_cnn and not can_share_cnn:
                            import warnings
                            warnings.warn(
                                f"share_local_global_cnn=True but cannot share: "
                                f"c_local={getattr(self, '_c_local', 'N/A')}, c_global={c_global}, "
                                f"hcnn={getattr(self, '_hcnn', 'N/A')}, hcnn_g={hcnn_g}. "
                                f"Using separate CNNs."
                            )
                    
                    # MLP (FC layer) sharing
                    if can_share_mlp:
                        # Share the MLP with local ROI
                        self.global_roi_cnn_fc = None  # Will use self.roi_cnn_fc instead
                        self._global_share_mlp = True
                    else:
                        # Separate MLP for global tokens
                        self._global_share_mlp = False
                        self.global_roi_cnn_fc = nn.Sequential(
                            nn.Flatten(),
                            nn.Linear(hcnn_g * pool_sz_g * pool_sz_g, embedding_dim),
                            nn.LayerNorm(embedding_dim),
                        )
                        if self.share_local_global_mlp and not can_share_mlp:
                            import warnings
                            warnings.warn(
                                f"share_local_global_mlp=True but cannot share: "
                                f"can_share_cnn={can_share_cnn}, "
                                f"pool_sz_local={getattr(self, 'roi_cnn_pool_size', 'N/A')}, pool_sz_global={pool_sz_g}. "
                                f"Using separate MLPs."
                            )
                elif self.global_roi_embed == 'flat':
                    # Global uses flat mode: reuse or create separate flat projection
                    # We'll create a separate one for global to allow different patch sizes
                    in_dim_flat_g = c_global * self.global_patch_ds * self.global_patch_ds  # c_global instead of c_bm
                    self.global_roi_flat = nn.Sequential(
                        nn.Linear(in_dim_flat_g, hidden),
                        nn.ReLU(inplace=True),
                        nn.Linear(hidden, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                    )
                else:
                    self.basemap_global_proj = None

            # ----------------------------------------------------------------
            # NEW: Position/type embeddings for local ROI tokens when treating
            # them as independent img-stream tokens (local_roi_as_img_tokens=True)
            # ----------------------------------------------------------------
            if self.local_roi_as_img_tokens and self.local_roi_add_pos:
                # Give each local ROI token its (x,y) position so img-stream tokens are node-aligned
                # This is crucial for bottleneck fusion to establish node-ROI correspondence
                self.local_pos_proj = nn.Sequential(
                    nn.Linear(2, embedding_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(embedding_dim, embedding_dim),
                )
            else:
                self.local_pos_proj = None

            if self.local_roi_as_img_tokens and self.local_roi_add_type:
                # Distinguish local-ROI tokens vs global-map tokens inside img stream
                # Helps model learn different interaction patterns for local vs global context
                self.local_type_embed = nn.Parameter(torch.zeros(1, 1, embedding_dim))
                self.global_type_embed = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            else:
                self.local_type_embed = None
                self.global_type_embed = None

            # Optional: a light norm helps stabilize early training (esp. RL)
            if self.local_roi_as_img_tokens:
                self.local_img_norm = nn.LayerNorm(embedding_dim)
            else:
                self.local_img_norm = None

        self.layers = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num - fusion_layer_num)])
        self.layers_img = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num - fusion_layer_num)])
        self.fusion_layers = nn.ModuleList([EncoderFusionLayer(**model_params) for _ in range(fusion_layer_num)])
        
        # ------------------------------------------------------------
        # Per-layer injection of node ROI image tokens into node stream
        # This ensures image information persists through graph reasoning layers
        # Uses lightweight residual injection with learnable scalar alpha per layer
        # ------------------------------------------------------------
        self._num_pre_fusion_layers = int(encoder_layer_num - fusion_layer_num)
        if self.use_node_basemap and self.roi_inject_each_layer and self._num_pre_fusion_layers > 0:
            # Learnable scalar per layer (initialized small for stability)
            self.roi_inject_alpha = nn.Parameter(torch.full((self._num_pre_fusion_layers,), self.roi_inject_init))
            # Lightweight projection: LayerNorm + Linear for each layer
            self.roi_inject_proj = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(embedding_dim),
                    nn.Linear(embedding_dim, embedding_dim, bias=True),
                )
                for _ in range(self._num_pre_fusion_layers)
            ])
        else:
            self.roi_inject_alpha = None
            self.roi_inject_proj = None
        
        self.fcp = nn.Parameter(torch.randn(1, self.model_params['bn_num'], embedding_dim))
        self.fcp_img = nn.Parameter(torch.randn(1, self.model_params['bn_img_num'], embedding_dim))
        # Cache for node-aligned ROI tokens (used by edge head)
        self.cached_node_roi: Optional[torch.Tensor] = None

        # ================================================================
        # ROI-Node Fusion Module: Concat + Linear + Residual
        # ================================================================
        if self.roi_node_fusion_mode == 'concat_linear_residual':
            self.roi_node_fusion_proj = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.LayerNorm(embedding_dim),
            )
            self.roi_node_fusion_alpha = nn.Parameter(
                torch.tensor(self.roi_node_fusion_alpha_init)
            )
        else:
            self.roi_node_fusion_proj = None
            self.roi_node_fusion_alpha = None

    def _sample_basemap_roi(self, basemap: torch.Tensor, coords01: torch.Tensor, k: int = 11,
                            pool: str = "mean_max") -> torch.Tensor:
        """Wrapper method that calls the module-level sample_basemap_roi function."""
        return sample_basemap_roi(basemap, coords01, k=k, pool=pool)

    def _embed_patches_to_token(self, patches: torch.Tensor, ds: Optional[int] = None) -> torch.Tensor:
        """Embed ROI patches into tokens with richer info than mean/max.

        Args:
            patches: (B, N, C, H, W)
            ds: if set and basemap_roi_embed=="flat", adaptively pool patch to (ds,ds) before flattening

        Returns:
            tokens: (B, N, E)
        """
        B, N, C, H, W = patches.shape
        x = patches.view(B * N, C, H, W)

        if self.basemap_roi_embed == 'flat':
            # ViT-style: (C,ds,ds) -> flatten -> Linear
            ds_ = int(ds) if ds is not None else int(getattr(self, 'basemap_roi_ds', min(H, W)))
            if (H != ds_) or (W != ds_):
                x = F.adaptive_avg_pool2d(x, output_size=(ds_, ds_))
            x = x.flatten(1)  # (B*N, C*ds*ds)
            tok = self.roi_flat(x)  # (B*N, E)

        elif self.basemap_roi_embed == 'cnn':
            # Small CNN: keep spatial structure then pool
            tok = self.roi_cnn_fc(self.roi_cnn(x))  # (B*N, E)

        else:
            raise ValueError(f"_embed_patches_to_token called with basemap_roi_embed={self.basemap_roi_embed}")

        return tok.view(B, N, -1)

    def _build_multiscale_feat(self, basemap, coords01, k=None, pool=None, scales=None):
        """Build node-aligned basemap representation (either stats features or rich tokens).

        Returns:
            - stats mode: (B, N, feat_dim * len(scales))
            - flat/cnn mode: (B, N, E)
        """
        k = int(k) if k is not None else int(getattr(self, 'basemap_roi_k', 11))
        scales = tuple(scales) if scales is not None else tuple(getattr(self, 'basemap_scales', (1,)))
        boundary_aware = bool(self.model_params.get('basemap_roi_boundary_aware', False))

        if self.basemap_roi_embed == 'stats':
            pool_ = str(pool) if pool is not None else str(getattr(self, 'basemap_roi_pool', 'mean_max'))
            feats = []
            for s in scales:
                s = int(s)
                bm = basemap if s == 1 else F.avg_pool2d(basemap, kernel_size=s, stride=s)
                f = sample_basemap_roi(bm, coords01, k=k, pool=pool_, boundary_aware=boundary_aware)
                feats.append(f)
            return torch.cat(feats, dim=-1)

        # Rich patch embedding modes: produce (B,N,E) per scale then fuse
        tokens = []
        for s in scales:
            s = int(s)
            bm = basemap if s == 1 else F.avg_pool2d(basemap, kernel_size=s, stride=s)
            patches = sample_basemap_roi(bm, coords01, k=k, pool='none', boundary_aware=boundary_aware)  # (B,N,C,k,k)
            tok = self._embed_patches_to_token(patches, ds=getattr(self, 'basemap_roi_ds', None))
            tokens.append(tok)

        if len(tokens) == 1:
            return tokens[0]

        fuse = str(getattr(self, 'basemap_scales_fuse', 'concat_linear')).lower()
        if fuse == 'mean':
            return torch.stack(tokens, dim=0).mean(dim=0)

        # default: concat + projection
        cat = torch.cat(tokens, dim=-1)  # (B,N,E*len(scales))
        proj = getattr(self, 'basemap_scale_fuse_proj', None)
        if proj is not None:
            return proj(cat)
        return torch.stack(tokens, dim=0).mean(dim=0)

    def _build_global_tokens(self, basemap: torch.Tensor, basemap_for_global: torch.Tensor = None,
                             point_channel: torch.Tensor = None) -> torch.Tensor:
        """Build shared coarse-grid global tokens from basemap.

        This provides global structural context and reduces the "node-island" effect.

        Args:
            basemap: original basemap (used as fallback if basemap_for_global is None)
            basemap_for_global: if provided, use this (typically unsmoothed or less smoothed) 
                                basemap for global tokens to preserve road skeleton/connectivity
            point_channel: (B, C_point, H, W) node position indicator image (optional)
                          When global_use_point_channel is True, this will be concatenated with basemap

        Returns:
            global_tokens: (B, G, E), where G = gh*gw (or empty if disabled)
        """
        if not getattr(self, 'use_global_tokens', False):
            return torch.empty((basemap.size(0), 0, self.model_params['embedding_dim']),
                               device=basemap.device, dtype=basemap.dtype)
        
        # Use separate basemap for global tokens if provided (e.g., unsmoothed to preserve structure)
        if basemap_for_global is not None:
            basemap = basemap_for_global

        # Concatenate point channel if enabled (allows global tokens to see node distribution)
        if getattr(self, 'global_use_point_channel', False) and point_channel is not None:
            # Ensure point_channel and basemap have matching spatial dimensions
            if point_channel.shape[2:] != basemap.shape[2:]:
                point_channel = F.interpolate(point_channel, size=basemap.shape[2:], 
                                              mode='bilinear', align_corners=False)
            # Concatenate: basemap (B, C_bm, H, W) + point_channel (B, C_point, H, W) -> (B, C_bm+C_point, H, W)
            basemap = torch.cat([basemap, point_channel], dim=1)

        ph, pw = self.global_pool_hw
        pooled = F.adaptive_avg_pool2d(basemap, output_size=(int(ph), int(pw)))  # (B,C,ph,pw)

        B, C, H, W = pooled.shape
        gh, gw = self.global_grid
        gh, gw = int(gh), int(gw)
        # Make divisible by grid
        patch_h = max(1, H // gh)
        patch_w = max(1, W // gw)
        pooled = pooled[:, :, :patch_h * gh, :patch_w * gw]

        # Split into grid patches -> (B, gh*gw, C, patch_h, patch_w)
        patches = pooled.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)  # (B,C,gh,gw,ph,pw)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous().view(B, gh * gw, C, patch_h, patch_w)

        # Use global_roi_embed (can differ from local basemap_roi_embed)
        global_embed_mode = str(getattr(self, 'global_roi_embed', self.basemap_roi_embed)).lower()
        
        if global_embed_mode == 'stats':
            pool_ = str(getattr(self, 'global_pool', 'mean_max'))
            if pool_ == 'mean':
                feat = patches.mean(dim=(3, 4))  # (B,G,C)
            elif pool_ == 'max':
                feat = patches.amax(dim=(3, 4))  # (B,G,C)
            elif pool_ == 'mean_max':
                feat = torch.cat([patches.mean(dim=(3, 4)), patches.amax(dim=(3, 4))], dim=-1)  # (B,G,2C)
            else:
                raise ValueError(f"Unknown global_pool: {pool_}")
            tok = self.basemap_global_proj(feat)  # (B,G,E)

        elif global_embed_mode == 'cnn':
            # Use CNN (shared with local ROI or separate)
            B_g, G, C_g, H_g, W_g = patches.shape
            x = patches.view(B_g * G, C_g, H_g, W_g)
            
            if getattr(self, '_global_share_cnn', False):
                # Shared mode: use local roi_cnn conv layers (without the final adaptive pool)
                # Apply conv layers manually, then apply global's own adaptive pool
                for i, layer in enumerate(self.roi_cnn):
                    if isinstance(layer, nn.AdaptiveAvgPool2d):
                        # Skip the local adaptive pool, use global's pool size
                        break
                    x = layer(x)
                # Apply global adaptive pool
                pool_sz_g = self.global_cnn_pool_size
                if getattr(self, 'global_adaptive_pool', None) is not None:
                    x = self.global_adaptive_pool(x)
                else:
                    x = F.adaptive_avg_pool2d(x, (pool_sz_g, pool_sz_g))
                # Use shared MLP if available, otherwise use separate global MLP
                if getattr(self, '_global_share_mlp', False):
                    tok = self.roi_cnn_fc(x)  # (B*G, E) - shared MLP
                else:
                    tok = self.global_roi_cnn_fc(x)  # (B*G, E) - separate MLP
            else:
                # Separate CNN mode (also uses separate MLP)
                tok = self.global_roi_cnn_fc(self.global_roi_cnn(x))  # (B*G, E)
            
            tok = tok.view(B_g, G, -1)  # (B, G, E)

        elif global_embed_mode == 'flat':
            # Use global-specific flat projection
            B_g, G, C_g, H_g, W_g = patches.shape
            ds = int(getattr(self, 'global_patch_ds', 16))
            x = patches.view(B_g * G, C_g, H_g, W_g)
            if (H_g != ds) or (W_g != ds):
                x = F.adaptive_avg_pool2d(x, output_size=(ds, ds))
            x = x.flatten(1)  # (B*G, C*ds*ds)
            tok = self.global_roi_flat(x)  # (B*G, E)
            tok = tok.view(B_g, G, -1)  # (B, G, E)

        else:
            raise ValueError(f"Unknown global_roi_embed: {global_embed_mode}")

        # Add global grid positional embedding
        device = basemap.device
        gy, gx = torch.meshgrid(
            torch.arange(gh, device=device),
            torch.arange(gw, device=device),
            indexing='ij'
        )
        xy = torch.stack([gy, gx], dim=-1).reshape(1, gh * gw, 2).float()
        xy[..., 0] = xy[..., 0] / max(1, (gh - 1))
        xy[..., 1] = xy[..., 1] / max(1, (gw - 1))
        tok = tok + self.global_pos_proj(xy)

        return tok

    def forward(self, data, img, satdino_fmap: Optional[torch.Tensor] = None, distance_matrix: Optional[torch.Tensor] = None):
        """Encode nodes and (optionally) basemap context.

        Args:
            data: (B, N, 2*num_objectives) node coords in [0,1]
            img:  (B, C, H, W) xy_img from env
            satdino_fmap: (B, 384, 14, 14) optional SatDINO feature map
            distance_matrix: (B, N, N) optional road distance matrix for encoder injection (方案B)

        Scheme A (use_node_basemap=True):
            - Sample basemap/segmentation outputs at node coords (node-aligned semantic feature)
            - Inject into node tokens with a learned gate
            - Build a lightweight img-branch token stream from the same sampled features
            - Skip PatchEmbedding and layers_img
        """
        embedded_input = self.embedding(data)
        
        # ============ 方案B: 距离矩阵注入到Encoder ============
        if self.use_distance_in_encoder and distance_matrix is not None:
            B, N = data.shape[:2]
            
            if distance_matrix.dim() == 2:
                # (N, N) -> expand to (B, N, N)
                distance_matrix = distance_matrix.unsqueeze(0).expand(B, -1, -1)
            
            if self.distance_use_stats:
                # 方法1: 使用统计特征（mean, min, max）
                # 对每个节点i，计算到其他节点的距离的统计量
                # 排除自己到自己的距离（设为inf或mask掉）
                dist_masked = distance_matrix.clone()
                eye_mask = torch.eye(N, device=distance_matrix.device, dtype=torch.bool).unsqueeze(0)  # (1, N, N)
                dist_masked = dist_masked.masked_fill(eye_mask, float('inf'))
                
                # 计算统计量（排除对角线）
                # Mean: 排除inf后求平均
                dist_valid = dist_masked.masked_fill(eye_mask, 0)  # 将对角线设为0
                dist_sum = dist_valid.sum(dim=-1)  # (B, N)
                dist_mean = dist_sum / (N - 1)  # (B, N) - 除以(N-1)因为排除了自己
                
                # Min/Max: 需要排除inf
                dist_min = dist_masked.masked_fill(eye_mask, float('inf')).min(dim=-1)[0]  # (B, N)
                dist_max = dist_masked.masked_fill(eye_mask, float('-inf')).max(dim=-1)[0]  # (B, N)
                
                # 组合统计特征
                dist_stats = torch.stack([dist_mean, dist_min, dist_max], dim=-1)  # (B, N, 3)
                dist_emb = self.distance_stat_proj(dist_stats)  # (B, N, E)
            else:
                # 方法2: 直接使用距离矩阵的每一行
                # 将距离矩阵reshape并投影
                dist_flat = distance_matrix.unsqueeze(-1)  # (B, N, N, 1)
                dist_emb = self.distance_proj(dist_flat)  # (B, N, N, E)
                dist_emb = dist_emb.mean(dim=2)  # (B, N, E) - 平均池化
            
            # 融合到node embedding（可学习的权重）
            alpha = torch.sigmoid(self.distance_alpha)
            embedded_input = embedded_input + alpha * dist_emb
        
        # ============ 方案B变体: 在attention score中加距离bias ============
        # 缓存距离矩阵用于attention bias（如果启用）
        self._cached_distance_bias = None
        if self.use_distance_in_attention and distance_matrix is not None:
            B, N = data.shape[:2]
            if distance_matrix.dim() == 2:
                distance_matrix = distance_matrix.unsqueeze(0).expand(B, -1, -1)
            
            # 1) bias公式: -β * D (距离越远，attention越低)
            # 2) 形状: (B, N, N) - 会在multi_head_attention中broadcast到(B, H, N, N)
            # 3) 对角线处理: 将D_ii设为0（self-attention不加bias）
            dist_bias = -self.distance_attention_beta * distance_matrix
            eye_mask = torch.eye(N, device=distance_matrix.device, dtype=torch.bool).unsqueeze(0)  # (1, N, N)
            dist_bias = dist_bias.masked_fill(eye_mask, 0.0)  # 对角线设为0
            
            # 4) 数值尺度控制: 归一化bias，避免把softmax"打死"
            # 如果bias的std太大，进行缩放
            bias_std = dist_bias.std()
            if bias_std > 5.0:  # 如果bias std太大，缩放到合理范围
                scale_factor = 5.0 / bias_std
                dist_bias = dist_bias * scale_factor
            
            self._cached_distance_bias = dist_bias  # (B, N, N)
        # Clear cached ROI token and corridor feature map each forward to avoid stale tensors
        self.cached_node_roi = None
        self.cached_corridor_fmap = None

        # ------------------------------------------------------------
        # Build img-branch tokens
        # ------------------------------------------------------------
        # Initialize roi_token for per-layer injection
        roi_token = None
        
        # ============================================================
        # SatDINO token path (preferred when satdino_fmap is provided)
        # - No GT basemap in input
        # - img tokens come from satdino_fmap
        # - optional local anchoring injects node-aligned satdino features
        # ============================================================
        if self.use_satdino_tokens and satdino_fmap is not None:
            # Env returns satdino_fmap as (C, Hf, Wf); expand to (B, C, Hf, Wf) to match batch.
            expected_B = int(data.size(0))
            if satdino_fmap.dim() == 3:
                satdino_fmap = satdino_fmap.unsqueeze(0).expand(expected_B, -1, -1, -1)
            elif satdino_fmap.dim() == 4:
                if int(satdino_fmap.size(0)) != expected_B:
                    if int(satdino_fmap.size(0)) == 1:
                        satdino_fmap = satdino_fmap.expand(expected_B, -1, -1, -1)
                    else:
                        raise ValueError(
                            f"satdino_fmap batch size {int(satdino_fmap.size(0))} != data batch size {expected_B}; "
                            f"satdino_fmap shape={tuple(satdino_fmap.shape)}"
                        )
            else:
                raise ValueError(
                    f"satdino_fmap must be a 3D (C,H,W) or 4D (B,C,H,W) tensor, "
                    f"got dim={satdino_fmap.dim()} shape={tuple(satdino_fmap.shape)}"
                )

            # satdino_fmap: (B, 384, 14, 14)
            B, C, Hf, Wf = satdino_fmap.shape
            # Img tokens: (B, Hf*Wf, C) -> (B, Hf*Wf, E)
            tok = satdino_fmap.flatten(2).transpose(1, 2).contiguous()
            out_img = self.satdino_token_proj(tok)
            if out_img.size(1) == self.satdino_pos_emb.size(1):
                out_img = out_img + self.satdino_pos_emb
            else:
                # Fallback: no pos emb if size mismatch
                pass

            # Local Visual Anchoring: grid_sample at node coords
            coords01 = data[..., 0:2]  # (B, N, 2) in [0,1], (H, W) order
            gx = coords01[..., 1] * 2 - 1  # x
            gy = coords01[..., 0] * 2 - 1  # y
            grid = torch.stack([gx, gy], dim=-1)  # (B, N, 2)
            grid = grid.view(B, -1, 1, 2)  # (B, N, 1, 2)
            sampled = F.grid_sample(satdino_fmap, grid, mode='bilinear', align_corners=False, padding_mode='border')
            local_feat = sampled.squeeze(-1).transpose(1, 2).contiguous()  # (B, N, C)
            alpha = torch.sigmoid(self.local_anchor_alpha)
            embedded_input = embedded_input + alpha * self.local_anchor_proj(local_feat)

            # Cache corridor fmap for edge head (optional): use satdino_fmap directly
            self.cached_corridor_fmap = satdino_fmap

            # Aux cost-map head
            if self.enable_costmap_head:
                seg_logits = self.costmap_decoder(satdino_fmap)  # (B,1,~112,~112)
                if tuple(seg_logits.shape[-2:]) != (self.costmap_out_size, self.costmap_out_size):
                    seg_logits = F.interpolate(seg_logits, size=(self.costmap_out_size, self.costmap_out_size),
                                               mode='bilinear', align_corners=False)
                self._seg_logits = seg_logits
            else:
                self._seg_logits = None

        elif self.use_node_basemap:
            # Single objective: use objective-0 coords for sampling
            coords01 = data[..., 0:2]

            # img: (B,C,H,W) from env. Typically:
            #   img[:, :basemap_channel_start] : point/location canvas (node distribution)
            #   img[:, basemap_channel_start:] : basemap / road segmentation
            img_full = img.unsqueeze(1) if img.dim() == 3 else img  # ensure (B,C,H,W)

            point_channel = img_full[:, :self.basemap_channel_start, :, :]  # (B,Cp,H,W)
            basemap_only = img_full[:, self.basemap_channel_start:, :, :] if img_full.size(1) > self.basemap_channel_start else None

            # Keep raw basemap-only for global tokens (preserve road skeleton/connectivity)
            basemap_raw = basemap_only if basemap_only is not None else point_channel

            # Optional smoothing to reduce aliasing/noise from segmentation outputs
            # Apply smoothing ONLY to basemap channels (keep point/location crisp)
            basemap_smooth = basemap_only
            if basemap_smooth is not None and self.basemap_smooth_kernel is not None and int(self.basemap_smooth_kernel) > 1:
                k = int(self.basemap_smooth_kernel)
                basemap_smooth = F.avg_pool2d(basemap_smooth, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)

            # Local ROI sampling map: optionally include point/location channel(s)
            # This allows each node's ROI to "see" nearby node distribution
            if self.local_use_point_channel:
                basemap = torch.cat([point_channel, basemap_smooth], dim=1) if basemap_smooth is not None else point_channel
            else:
                basemap = basemap_smooth if basemap_smooth is not None else point_channel

            # Prepare basemap for global tokens (separate smoothing, default=1 means no smooth)
            # Rationale: node ROI benefits from smoothing (suppress alias/noise),
            # but global tokens need sharp road skeleton/connectivity - smoothing may blur important structure
            global_smooth_k = int(getattr(self, 'global_smooth_kernel', 1))
            if global_smooth_k > 1:
                basemap_for_global = F.avg_pool2d(
                    basemap_raw, kernel_size=global_smooth_k, stride=1,
                    padding=global_smooth_k // 2, count_include_pad=False
                )
            else:
                basemap_for_global = basemap_raw

            # (B, N, C_bm)
            # bm_feat = self._sample_basemap_at_nodes(basemap, coords01)
            # bm_feat = sample_basemap_roi(
            #     basemap, coords01,
            #     k=int(self.model_params.get("basemap_roi_k", 11)),
            #     pool=str(self.model_params.get("basemap_roi_pool", "mean_max"))
            # )
            bm_rep = self._build_multiscale_feat(
                basemap, coords01,
                k=self.model_params.get("basemap_roi_k", 11),
                pool=self.model_params.get("basemap_roi_pool", "mean_max"),
                scales=self.basemap_scales  # Uses (2,4) by default for larger receptive field
            )

            # Node injection + img-branch tokens
            if self.basemap_roi_embed == 'stats':
                bm_node = self.basemap_node_proj(bm_rep)   # (B,N,E)
                out_img = self.basemap_token_proj(bm_rep)  # (B,N,E)
            else:
                # flat/cnn mode: bm_rep already is (B,N,E)
                bm_node = bm_rep
                out_img = bm_rep

            if self.training and self.basemap_dropout_p > 0.0:
                bm_node = F.dropout(bm_node, p=self.basemap_dropout_p, training=True)

            # Cache node-aligned ROI tokens for downstream modules (e.g., edge head).
            # This is computed from local ROI sampling, independent of whether we inject it into node stream.
            self.cached_node_roi = bm_node

            # ------------------------------------------------------------
            # Option: local ROI is for edge prediction only (no fusion)
            # ------------------------------------------------------------
            if not self.local_roi_in_fusion:
                # Ensure local ROI does not affect node stream at all
                roi_token = None
                # Ensure local ROI does not appear in img stream; keep only global tokens (if enabled)
                out_img = torch.empty((data.size(0), 0, self.model_params['embedding_dim']),
                                      device=embedded_input.device, dtype=embedded_input.dtype)
                # NOTE: we still allow global tokens below to be appended to out_img.
            else:

                # ----------------------------------------------------------------
                # Two fusion modes based on local_roi_as_img_tokens
                # ----------------------------------------------------------------
                if self.local_roi_as_img_tokens:
                    # Mode A: Local ROI as independent img-stream tokens
                    roi_token = None  # Disable per-layer injection (handled via bottleneck fusion instead)

                    # Add node-aligned position embedding to local tokens
                    if self.local_pos_proj is not None:
                        out_img = out_img + self.local_pos_proj(coords01)

                    # Add type embedding to distinguish local vs global tokens
                    if self.local_type_embed is not None:
                        out_img = out_img + self.local_type_embed

                    # LayerNorm for stability
                    if self.local_img_norm is not None:
                        out_img = self.local_img_norm(out_img)

                    # Dropout for img tokens (local ROI tokens)
                    if self.training and self.basemap_dropout_p > 0.0:
                        out_img = F.dropout(out_img, p=self.basemap_dropout_p, training=True)

                else:
                    # Mode B: Injection-based fusion (legacy)
                    roi_token = bm_node  # Enable per-layer injection

                    # Inject basemap features into node embeddings (initial fusion)
                    if self.use_initial_fusion:
                        if self.use_basemap_gate and self.basemap_alpha is not None:
                            alpha = torch.tanh(self.basemap_alpha)
                            embedded_input = embedded_input + alpha * bm_node
                        else:
                            fused = torch.cat([embedded_input, bm_node], dim=-1)  # (B, N, 2E)
                            embedded_input = self.basemap_fusion_proj(fused)       # (B, N, E)

                    if self.training and self.basemap_dropout_p > 0.0:
                        out_img = F.dropout(out_img, p=self.basemap_dropout_p, training=True)

            # ----------------------------------------------------------------
            # Optional shared global tokens (append to img-branch stream)
            # Use basemap_for_global (unsmoothed or less smoothed) to preserve road structure
            # ----------------------------------------------------------------
            if getattr(self, 'use_global_tokens', False):
                # Extract point channel if enabled (node position indicator image)
                point_channel_for_global = None
                if getattr(self, 'global_use_point_channel', False):
                    # img original input: (B, C, H, W), channel 0:basemap_channel_start is point channel
                    img_full_g = img.unsqueeze(1) if img.dim() == 3 else img
                    point_channel_for_global = img_full_g[:, :self.basemap_channel_start, :, :]  # (B, C_point, H, W)
                
                global_tok = self._build_global_tokens(
                    basemap, 
                    basemap_for_global=basemap_for_global,
                    point_channel=point_channel_for_global
                )  # (B,G,E)
                if global_tok.numel() > 0:
                    # Add type embedding for global tokens (if in new mode)
                    if self.local_roi_as_img_tokens and self.global_type_embed is not None:
                        global_tok = global_tok + self.global_type_embed
                    if self.training and self.basemap_dropout_p > 0.0:
                        global_tok = F.dropout(global_tok, p=self.basemap_dropout_p, training=True)
                    out_img = torch.cat([out_img, global_tok], dim=1)
        else:
            # Original path: full patch embedding + img transformer
            out_img = self.embedding_patch(img)
            self._seg_logits = None

        # ------------------------------------------------------------
        # Encode node tokens (and optionally img tokens)
        # ------------------------------------------------------------
        out = embedded_input
        # 获取距离bias（如果启用）
        distance_bias = getattr(self, '_cached_distance_bias', None)
        for i in range(self.model_params['encoder_layer_num'] - self.model_params['fusion_layer_num']):
            out = self.layers[i](out, distance_bias=distance_bias)
            
            # Per-layer injection of node ROI image token into node stream (pre-fusion)
            # This ensures image information persists through graph reasoning layers
            # Uses lightweight residual with tanh-bounded alpha for stability
            if self.use_node_basemap and self.roi_inject_alpha is not None and roi_token is not None:
                alpha = torch.tanh(self.roi_inject_alpha[i])  # tanh bounded for stability
                out = out + alpha * self.roi_inject_proj[i](roi_token)

            # Run image-branch transformer layers even in node-basemap scheme
            # so that global image tokens are feature-extracted before fusion.
            if ((not self.use_node_basemap) or self.use_img_layers_when_node_basemap) and out_img.size(1) > 0:
                out_img = self.layers_img[i](out_img)

        # ------------------------------------------------------------
        # ROI-Node Fusion: Concat + Linear + Residual
        # Applied AFTER pre-fusion self-attention, BEFORE fusion layers.
        # This makes node features "road-network aware" before cross-modal fusion.
        # ------------------------------------------------------------
        if self.roi_node_fusion_mode == 'concat_linear_residual' and self.cached_node_roi is not None:
            # Choose ROI source: refined (out_img[:,:N]) or original (cached_node_roi)
            node_count = data.size(1)  # N
            if self.roi_node_fusion_use_refined and out_img.size(1) >= node_count:
                # Use refined ROI tokens from img stream (local ROI tokens are the first N)
                roi_feat = out_img[:, :node_count, :]  # (B, N, E)
            else:
                # Use original cached_node_roi (before img layers refine)
                roi_feat = self.cached_node_roi  # (B, N, E)
            
            fused_input = torch.cat([out, roi_feat], dim=-1)  # (B, N, 2E)
            proj_out = self.roi_node_fusion_proj(fused_input)  # (B, N, E)
            alpha = torch.sigmoid(self.roi_node_fusion_alpha)  # bounded [0, 1]
            out = out + alpha * proj_out

        # ------------------------------------------------------------
        # Fusion
        # ------------------------------------------------------------
        fcp = self.fcp.repeat(data.shape[0], 1, 1)
        fcp_img = self.fcp_img.repeat(img.shape[0], 1, 1)

        for layer in self.fusion_layers:
            out, out_img, fcp, fcp_img = layer(out, out_img, fcp, fcp_img)

        # ------------------------------------------------------------
        # Output: optionally drop img tokens (for ablation experiments)
        # ------------------------------------------------------------
        if self.encoder_drop_img_tokens:
            # Ablation mode: only return node tokens
            return out
        else:
            # Normal mode: return concat of node and img tokens
            return torch.cat((out, out_img), dim=1)

    def get_seg_logits(self) -> Optional[torch.Tensor]:
        """Return latest auxiliary cost-map logits computed during forward (or None)."""
        return self._seg_logits



class PatchEmbedding(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        self.img_size = self.model_params['img_size']
        self.patch_size = self.model_params['patch_size']
        self.in_channels = self.model_params['in_channels']
        self.embed_dim = self.model_params['embedding_dim']

        self.patches = self.img_size // self.patch_size
        self.proj = nn.Linear(self.patch_size * self.patch_size * self.in_channels, self.embed_dim)

        self.position_proj = nn.Sequential(
            nn.Linear(2, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, x):
        batch_size = x.shape[0]
        device = x.device

        patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(batch_size, self.in_channels, -1, self.patch_size * self.patch_size)
        patches = patches.permute(0, 2, 1, 3).contiguous().view(
            batch_size, -1, self.patch_size * self.patch_size * self.in_channels
        )

        embedded_patches = self.proj(patches)

        # positional embedding on the same device
        grid_x, grid_y = torch.meshgrid(
            torch.arange(self.patches, device=device),
            torch.arange(self.patches, device=device),
            indexing='ij'
        )
        xy = torch.stack([grid_x, grid_y], dim=-1).reshape(1, -1, 2)
        xy = xy / (self.patches - 1)
        embedded_patches = embedded_patches + self.position_proj(xy)
        embedded_patches = self.norm(embedded_patches)     # 目的是缓解“不同 basemap/图像分布导致 embedding 尺度飘”的问题
        return embedded_patches


class EncoderLayer(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.addAndNormalization1 = Add_And_Normalization_Module(**model_params)
        self.feedForward = Feed_Forward_Module(**model_params)
        self.addAndNormalization2 = Add_And_Normalization_Module(**model_params)

    def forward(self, input1, distance_bias=None):
        """
        Args:
            input1: (B, N, E) input embeddings
            distance_bias: (B, N, N) optional distance matrix bias for attention
        """
        head_num = self.model_params['head_num']

        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)

        out_concat = multi_head_attention(q, k, v, distance_bias=distance_bias)
        multi_head_out = self.multi_head_combine(out_concat)

        out1 = self.addAndNormalization1(input1, multi_head_out)
        out2 = self.feedForward(out1)
        out3 = self.addAndNormalization2(out1, out2)

        return out3


class EncoderFusionLayer(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.addAndNormalization1 = Add_And_Normalization_Module(**model_params)
        self.feedForward = Feed_Forward_Module(**model_params)
        self.addAndNormalization2 = Add_And_Normalization_Module(**model_params)

        self.Wq_img = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk_img = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv_img = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine_img = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.addAndNormalization1_img = Add_And_Normalization_Module(**model_params)
        self.feedForward_img = Feed_Forward_Module(**model_params)
        self.addAndNormalization2_img = Add_And_Normalization_Module(**model_params)

    def forward(self, input, input_img, fcp, fcp_img):
        input1 = torch.cat((input, fcp), dim=1)
        input1_img = torch.cat((input_img, fcp_img), dim=1)

        head_num = self.model_params['head_num']

        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(torch.cat((input1, fcp_img), dim=1)), head_num=head_num)
        v = reshape_by_heads(self.Wv(torch.cat((input1, fcp_img), dim=1)), head_num=head_num)

        out_concat = multi_head_attention(q, k, v)
        multi_head_out = self.multi_head_combine(out_concat)

        out1 = self.addAndNormalization1(input1, multi_head_out)
        out2 = self.feedForward(out1)
        out3 = self.addAndNormalization2(out1, out2)

        q_img = reshape_by_heads(self.Wq_img(input1_img), head_num=head_num)
        k_img = reshape_by_heads(self.Wk_img(torch.cat((input1_img, fcp), dim=1)), head_num=head_num)
        v_img = reshape_by_heads(self.Wv_img(torch.cat((input1_img, fcp), dim=1)), head_num=head_num)

        out_concat_img = multi_head_attention(q_img, k_img, v_img)
        multi_head_out_img = self.multi_head_combine_img(out_concat_img)

        out1_img = self.addAndNormalization1_img(input1_img, multi_head_out_img)
        out2_img = self.feedForward_img(out1_img)
        out3_img = self.addAndNormalization2_img(out1_img, out2_img)

        return (
            out3[:, :-self.model_params['bn_num']],
            out3_img[:, :-self.model_params['bn_img_num']],
            out3[:, -self.model_params['bn_num']:],
            out3_img[:, -self.model_params['bn_img_num']:],
        )


########################################
# DECODER
########################################

class TSP_Decoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        # Track whether we're using node-level basemap (affects image token count)
        self.use_node_basemap = bool(self.model_params.get('use_node_basemap', False))
        
        # Ablation: Use mean pooling of node embeddings as global context
        self.use_mean_pool_global_context = bool(self.model_params.get('use_mean_pool_global_context', False))

        # ================================================================
        # Fixed weight layers (replacing hypernetwork for single-objective)
        # Standard attention projections with learnable parameters
        # ================================================================
        self.Wq_first = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wq_last = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim, bias=False)
        
        # Optional: graph embedding projection for mean pooling global context
        if self.use_mean_pool_global_context:
            self.Wq_graph = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        else:
            self.Wq_graph = None

        self.k = None
        self.v = None
        self.single_head_key = None
        self.q_first = None
        self.graph_q = None  # Graph embedding projected to query space

        # Edge bias (B,N,N) injected into logits
        self.edge_bias: Optional[torch.Tensor] = None

    def assign(self, pref):
        """Legacy method for compatibility. No-op in single-objective mode."""
        # In single-objective mode, we use fixed weights, so this is a no-op.
        # Kept for API compatibility with existing training/testing code.
        pass

    def set_kv(self, encoded_nodes, node_size: Optional[int] = None):
        """Cache K/V for decoder attention.

        Args:
            encoded_nodes: (B, N + T_img, E), where first N tokens are node tokens
            node_size: explicit number of node tokens N (recommended when extra img tokens exist)
        """
        head_num = self.model_params['head_num']
        total_tokens = int(encoded_nodes.shape[1])

        if node_size is None:
            if self.use_node_basemap:
                # Backward-compat fallback (works only when img tokens == node tokens and no extra globals)
                node_size = total_tokens // 2
            else:
                num_patches = (self.model_params['img_size'] // self.model_params['patch_size']) * (
                    self.model_params['img_size'] // self.model_params['patch_size']
                )
                node_size = total_tokens - num_patches

        self.node_size = int(node_size)
        self.num_img_tokens = int(total_tokens - self.node_size)

        if self.use_mean_pool_global_context:
            # Ablation mode: only use node tokens as K/V
            node_tokens = encoded_nodes[:, :self.node_size, :]  # (B, N, E)
            self.k = reshape_by_heads(self.Wk(node_tokens), head_num=head_num)
            self.v = reshape_by_heads(self.Wv(node_tokens), head_num=head_num)
            
            # Compute graph embedding (mean of node tokens) and project to query space
            graph_emb = node_tokens.mean(dim=1, keepdim=True)  # (B, 1, E)
            self.graph_q = reshape_by_heads(
                self.Wq_graph(graph_emb), head_num=head_num
            )  # (B, head_num, 1, qkv_dim)
            
            # Set num_img_tokens to 0 since we don't use img tokens
            self.num_img_tokens = 0
        else:
            # Normal mode: use all tokens (node + img)
            self.k = reshape_by_heads(self.Wk(encoded_nodes), head_num=head_num)
            self.v = reshape_by_heads(self.Wv(encoded_nodes), head_num=head_num)
            self.graph_q = None

        self.single_head_key = encoded_nodes[:, :self.node_size].transpose(1, 2)

    def set_q1(self, encoded_q1):
        head_num = self.model_params['head_num']
        self.q_first = reshape_by_heads(self.Wq_first(encoded_q1), head_num=head_num)

    def set_edge_bias(self, edge_bias: Optional[torch.Tensor]):
        self.edge_bias = edge_bias

    def forward(self, encoded_last_node, ninf_mask, current_node: Optional[torch.Tensor] = None):
        # encoded_last_node: (B,P,E)
        # ninf_mask: (B,P,N)

        head_num = self.model_params['head_num']

        q_last = reshape_by_heads(self.Wq_last(encoded_last_node), head_num=head_num)
        q = self.q_first + q_last
        
        # Add graph embedding as global context (POMO classic strategy)
        if self.use_mean_pool_global_context and self.graph_q is not None:
            # graph_q: (B, head_num, 1, qkv_dim) -> expand to (B, head_num, pomo_size, qkv_dim)
            pomo_size = q.size(2)
            q = q + self.graph_q.expand(-1, -1, pomo_size, -1)

        # Number of non-node tokens appended after nodes (patch tokens / node ROIs / global tokens)
        # Note: num_img_tokens=0 is valid when use_mean_pool_global_context=True (no img tokens in K/V)
        num_img_tokens = int(getattr(self, 'num_img_tokens', -1))
        if num_img_tokens < 0:
            # Fallback (should not happen if set_kv() was called correctly)
            if self.use_node_basemap:
                num_img_tokens = ninf_mask.shape[2]
            else:
                num_img_tokens = (self.model_params['img_size'] // self.model_params['patch_size']) * (
                    self.model_params['img_size'] // self.model_params['patch_size']
                )
        zeros = torch.zeros(
            ninf_mask.shape[0], ninf_mask.shape[1], num_img_tokens,
            device=ninf_mask.device, dtype=ninf_mask.dtype
        )
        out_concat = multi_head_attention(q, self.k, self.v, rank3_ninf_mask=torch.cat((ninf_mask, zeros), dim=-1))
        mh_atten_out = self.multi_head_combine(out_concat)

        score = torch.matmul(mh_atten_out, self.single_head_key)

        sqrt_embedding_dim = self.model_params['sqrt_embedding_dim']
        logit_clipping = self.model_params['logit_clipping']

        score_scaled = score / sqrt_embedding_dim
        score_clipped = logit_clipping * torch.tanh(score_scaled)

        # Inject edge bias as explicit logit correction (before masking)
        if self.edge_bias is not None and current_node is not None:
            B, P, N = ninf_mask.shape
            # edge_bias: (B, N, N) - bias from node i to node j
            # current_node: (B, P) - current node index for each POMO
            # We need: (B, P, N) - bias from current_node to all N nodes for each POMO
            # Use gather to select rows: edge_bias[b, current_node[b, p], :] for all b, p
            # Gather from dim=1 (the "from node" dimension) using current_node as indices
            current_node_expanded = current_node.unsqueeze(-1).expand(-1, -1, N)  # (B, P, N)
            bias_row = self.edge_bias.gather(1, current_node_expanded)  # (B, P, N)
            score_clipped = score_clipped + bias_row

        score_masked = score_clipped + ninf_mask
        probs = F.softmax(score_masked, dim=2)
        return probs


########################################
# NN SUB CLASS / FUNCTIONS
########################################

def reshape_by_heads(qkv, head_num):
    batch_s = qkv.size(0)
    n = qkv.size(1)

    q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
    q_transposed = q_reshaped.transpose(1, 2)
    return q_transposed


def multi_head_attention(q, k, v, rank2_ninf_mask=None, rank3_ninf_mask=None, distance_bias=None):
    """
    Multi-head attention with optional distance bias.
    
    Args:
        q, k, v: (B, H, N, d) query, key, value tensors
        rank2_ninf_mask: (B, N) or (B, input_s) mask
        rank3_ninf_mask: (B, N, input_s) mask
        distance_bias: (B, N, N) optional distance matrix bias to add to attention scores
    """
    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)

    input_s = k.size(2)

    score = torch.matmul(q, k.transpose(2, 3))
    score_scaled = score / torch.sqrt(torch.tensor(key_dim, dtype=torch.float, device=score.device))

    # Add distance bias if provided: -β * D (distance越远，attention越低)
    if distance_bias is not None:
        # distance_bias: (B, N, N) -> broadcast to (B, H, N, N)
        distance_bias_expanded = distance_bias[:, None, :, :]  # (B, 1, N, N)
        score_scaled = score_scaled + distance_bias_expanded

    if rank2_ninf_mask is not None:
        score_scaled = score_scaled + rank2_ninf_mask[:, None, None, :].expand(batch_s, head_num, n, input_s)
    if rank3_ninf_mask is not None:
        score_scaled = score_scaled + rank3_ninf_mask[:, None, :, :].expand(batch_s, head_num, n, input_s)

    weights = nn.Softmax(dim=3)(score_scaled)
    out = torch.matmul(weights, v)

    out_transposed = out.transpose(1, 2)
    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    return out_concat


class Add_And_Normalization_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        self.norm = nn.InstanceNorm1d(embedding_dim, affine=True, track_running_stats=False)

    def forward(self, input1, input2):
        added = input1 + input2
        transposed = added.transpose(1, 2)
        normalized = self.norm(transposed)
        return normalized.transpose(1, 2)


class Feed_Forward_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        ff_hidden_dim = model_params['ff_hidden_dim']

        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, input1):
        return self.W2(F.relu(self.W1(input1)))
