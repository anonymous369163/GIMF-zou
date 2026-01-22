import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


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
    """

    def __init__(self, embedding_dim: int, hidden_dim: int = 256, use_euclid: bool = True):
        super().__init__()
        self.use_euclid = use_euclid
        in_dim = embedding_dim * 3 + (1 if use_euclid else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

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

    def forward(self, node_embed: torch.Tensor, problems: torch.Tensor, 
                euclid_distance_matrix: Optional[torch.Tensor] = None,
                sparse_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with optional sparse mode for large-scale problems.
        
        Args:
            node_embed: (B, N, E) - node embeddings
            problems: (B, N, 2*num_objectives) - node coordinates
            euclid_distance_matrix: (B, N, N) - precomputed Euclidean distance matrix (recommended)
                                    If None, will compute from coordinates (may have scale mismatch!)
            sparse_idx: (B, N, k) - if provided, only compute predictions for these k neighbors per node
                        If None, compute full N×N predictions (backward compatible)
        
        Returns:
            If sparse_idx is None: (B, N, N) - full predicted log-detour matrix
            If sparse_idx is provided: (B, N, k) - sparse predicted log-detour for k neighbors
        """
        B, N, E = node_embed.shape

        if sparse_idx is None:
            # ============ Original dense mode (backward compatible) ============
            hi = node_embed[:, :, None, :].expand(B, N, N, E)
            hj = node_embed[:, None, :, :].expand(B, N, N, E)
            habs = (hi - hj).abs()

            feats = [hi, hj, habs]
            if self.use_euclid:
                # Use precomputed Euclidean distance if available (correct normalization)
                if euclid_distance_matrix is not None:
                    d_e = euclid_distance_matrix.unsqueeze(-1)  # (B, N, N, 1)
                else:
                    # Fallback: compute from coordinates (may have scale mismatch!)
                    d_e = self.compute_euclid_from_coords(problems).unsqueeze(-1)  # (B, N, N, 1)
                feats.append(d_e)

            x = torch.cat(feats, dim=-1)
            pred = self.mlp(x).squeeze(-1)  # (B, N, N)

            # Encourage symmetry
            pred = 0.5 * (pred + pred.transpose(1, 2))

            # Diagonal to 0
            diag = torch.arange(N, device=pred.device)
            pred[:, diag, diag] = 0.0

            return pred
        
        else:
            # ============ Sparse mode: only compute k neighbors per node ============
            # sparse_idx: (B, N, k) - indices of k neighbors for each node
            k = sparse_idx.size(-1)
            
            # hi: each node's own embedding, repeated k times
            # Shape: (B, N, k, E)
            hi = node_embed.unsqueeze(2).expand(B, N, k, E)
            
            # hj: gather k neighbors' embeddings for each node
            # sparse_idx: (B, N, k) -> expand to (B, N, k, E) for gathering
            idx_expanded = sparse_idx.unsqueeze(-1).expand(B, N, k, E)
            # Gather from node_embed: (B, N, E) -> need to broadcast properly
            # Use advanced indexing: for each (b, i, j) in sparse_idx, get node_embed[b, sparse_idx[b,i,j], :]
            hj = torch.gather(
                node_embed.unsqueeze(1).expand(B, N, N, E),
                dim=2,
                index=idx_expanded
            )  # (B, N, k, E)
            
            habs = (hi - hj).abs()  # (B, N, k, E)
            
            feats = [hi, hj, habs]
            
            if self.use_euclid:
                if euclid_distance_matrix is not None:
                    # Gather k neighbors' Euclidean distances
                    d_e_sparse = torch.gather(
                        euclid_distance_matrix, dim=2, index=sparse_idx
                    ).unsqueeze(-1)  # (B, N, k, 1)
                else:
                    # Fallback: compute from coordinates and gather
                    d_e_full = self.compute_euclid_from_coords(problems)  # (B, N, N)
                    d_e_sparse = torch.gather(
                        d_e_full, dim=2, index=sparse_idx
                    ).unsqueeze(-1)  # (B, N, k, 1)
                feats.append(d_e_sparse)
            
            x = torch.cat(feats, dim=-1)  # (B, N, k, 3E+1)
            pred = self.mlp(x).squeeze(-1)  # (B, N, k)
            
            # Note: In sparse mode, we don't symmetrize or zero diagonal
            # because we only have k neighbors, not the full matrix
            # The ranking loss doesn't require symmetry
            
            return pred  # (B, N, k)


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
            self.edge_head = EdgeDetourHead(
                embedding_dim=int(model_params['embedding_dim']),
                hidden_dim=int(model_params.get('edge_head_hidden_dim', 256)),
                use_euclid=bool(model_params.get('edge_head_use_euclid', True)),
            )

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
        self.encoded_nodes = self.encoder(reset_state.problems, reset_state.xy_img)
        self.decoder.set_kv(self.encoded_nodes, node_size=reset_state.problems.size(1))

        self.edge_pred = None
        self.edge_bias = None
        self.sparse_topk_idx = None
        self.edge_sparse_mode = False

        if self.use_edge_head and self.edge_head is not None:
            node_size = reset_state.problems.size(1)
            node_tokens = self.encoded_nodes[:, :node_size, :]
            # Pass precomputed Euclidean distance matrix if available (for correct detour calculation)
            euclid_dist = getattr(reset_state, 'euclid_distance_matrix', None)
            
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
                d_e_masked = d_e + torch.eye(node_size, device=d_e.device).unsqueeze(0) * 1e6
                
                # Get top-k nearest neighbors (smallest Euclidean distances)
                # k should not exceed N-1
                k = min(sparse_k, node_size - 1)
                self.sparse_topk_idx = torch.topk(d_e_masked, k=k, largest=False, dim=-1).indices  # (B, N, k)
                self.edge_sparse_mode = True
                
                # Compute sparse edge predictions
                self.edge_pred = self.edge_head(
                    node_tokens, reset_state.problems, euclid_dist,
                    sparse_idx=self.sparse_topk_idx
                )  # (B, N, k)
            else:
                # Original dense mode
                self.edge_pred = self.edge_head(node_tokens, reset_state.problems, euclid_dist)  # (B, N, N)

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
        reduction: str = 'mean',
    ) -> torch.Tensor:
        """Supervised regression loss for edge predictions.

        Target is log-detour = log(d_road / (d_euclid+eps)).

        Args:
            problems: (B, N, 2*num_objectives)
            distance_matrix: (B, N, N) - road distance matrix
            euclid_distance_matrix: (B, N, N) - precomputed Euclidean distance matrix (recommended)
                                    If None, will compute from coordinates (may have scale mismatch!)
            unreachable_threshold: if provided, edges with d_road >= threshold are ignored
        """
        if self.edge_pred is None:
            return torch.zeros((), device=problems.device)

        d_road = distance_matrix
        
        # Use precomputed Euclidean distance if available (correct normalization)
        if euclid_distance_matrix is not None:
            d_euclid = euclid_distance_matrix
        else:
            # Fallback: compute from coordinates (may have scale mismatch!)
            d_euclid = EdgeDetourHead.compute_euclid_from_coords(problems, eps=eps)
        
        ratio = d_road / (d_euclid + eps)
        ratio = torch.clamp(ratio, min=1.0)
        target = torch.log(ratio + eps)

        # mask invalid
        B, N, _ = target.shape
        mask = torch.ones((B, N, N), dtype=torch.bool, device=target.device)
        diag = torch.arange(N, device=target.device)
        mask[:, diag, diag] = False
        if unreachable_threshold is not None:
            mask &= (d_road < float(unreachable_threshold))

        pred = self.edge_pred
        if pred.shape != target.shape:
            pred = pred[:, :N, :N]

        if mask.sum() == 0:
            return torch.zeros((), device=problems.device)

        loss = F.smooth_l1_loss(pred[mask], target[mask], reduction=reduction)
        return loss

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
            d_e = d_e + torch.eye(N, device=d_e.device).unsqueeze(0) * 1e6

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

    Returns:
        If pool != "none": feat: (B, N, C) or (B, N, 2C)
        If pool == "none": patches: (B, N, C, k, k)
    """
    assert k % 2 == 1, "k should be odd"
    B, C, H, W = basemap.shape
    coords01 = torch.clamp(coords01, 0.0, 1.0)

    # base grid (B,N,2) in [-1,1], grid_sample expects (x=W, y=H)
    gx = coords01[..., 1] * 2.0 - 1.0  # W
    gy = coords01[..., 0] * 2.0 - 1.0  # H
    base = torch.stack([gx, gy], dim=-1)  # (B, N, 2)

    # offsets in normalized coords
    r = (k - 1) // 2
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
        padding_mode="border",
        align_corners=True,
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
        self.pretrained_satdino = bool(model_params.get('pretrained_satdino', False))
        if self.pretrained_satdino:
            self.embedding_patch = SatDINOPatchEmbedding(**model_params)   # 这块是将预训练Dino用来处理卫星图，得到表征信息 目前不打算使用，备用
        else:
            self.embedding_patch = PatchEmbedding(**model_params)
        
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

        if self.use_node_basemap:
            in_channels = int(self.model_params.get('in_channels', 1))
            c_bm = max(1, in_channels - self.basemap_channel_start)
            hidden = int(self.model_params.get('basemap_node_hidden_dim', embedding_dim))

            # --- ROI encoding mode ---
            # "stats": mean/max/mean_max over ROI (legacy, very compressed)
            # "flat" : ViT-style flatten + Linear on ROI patch (Scheme A)
            # "cnn"  : small CNN + pool + projection on ROI patch (Scheme B)
            self.basemap_roi_embed = str(self.model_params.get('basemap_roi_embed', 'stats')).lower()
            self.basemap_roi_k = int(self.model_params.get('basemap_roi_k', 11))
            self.basemap_roi_pool = str(self.model_params.get('basemap_roi_pool', 'mean_max'))
            self.basemap_scales = tuple(self.model_params.get('basemap_scales', (1, 2, 4)))

            # Project basemap ROI -> embedding_dim
            if self.basemap_roi_embed == 'stats':
                mult = 2 if self.basemap_roi_pool == 'mean_max' else 1
                # IMPORTANT: _build_multiscale_feat() concatenates across scales
                in_dim = c_bm * mult * max(1, len(self.basemap_scales))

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
                in_dim_flat = c_bm * self.basemap_roi_ds * self.basemap_roi_ds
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
                self.roi_cnn = nn.Sequential(
                    nn.Conv2d(c_bm, hcnn, kernel_size=3, padding=1),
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

            # Learned gate to control how much basemap feature is injected into each node
            self.use_basemap_gate = bool(self.model_params.get('use_basemap_gate', True))
            if self.use_basemap_gate:
                self.basemap_gate = nn.Sequential(
                    nn.Linear(embedding_dim * 2, embedding_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(embedding_dim, 1),
                )
                self.basemap_fusion_proj = None
                # Statistics for monitoring gate behavior (debug)
                self.gate_stats = {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
            else:
                # No gating: use concatenation + projection instead of direct addition
                # This preserves information from both coord_emb and bm_node
                self.basemap_gate = None
                self.basemap_fusion_proj = nn.Sequential(
                    nn.Linear(embedding_dim * 2, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                )

            # --- Optional: shared global tokens (coarse map context) ---
            self.use_global_tokens = bool(self.model_params.get('use_global_tokens', False))
            self.global_pool_hw = self.model_params.get('global_pool_hw', (96, 96))
            self.global_grid = self.model_params.get('global_grid', (2, 2))
            self.global_pool = str(self.model_params.get('global_pool', self.basemap_roi_pool))
            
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
                    in_dim_g = c_bm * mult_g
                    self.basemap_global_proj = nn.Sequential(
                        nn.Linear(in_dim_g, hidden),
                        nn.ReLU(inplace=True),
                        nn.Linear(hidden, embedding_dim),
                    )
                elif self.global_roi_embed == 'cnn':
                    # Separate CNN for global tokens (may have different patch sizes than local ROI)
                    hcnn_g = int(self.model_params.get('global_roi_cnn_hidden', max(32, embedding_dim // 4)))
                    self.global_cnn_pool_size = int(self.model_params.get('global_roi_cnn_pool_size', 4))
                    pool_sz_g = self.global_cnn_pool_size
                    self.global_roi_cnn = nn.Sequential(
                        nn.Conv2d(c_bm, hcnn_g, kernel_size=3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(hcnn_g, hcnn_g, kernel_size=3, stride=2, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(hcnn_g, hcnn_g, kernel_size=3, stride=2, padding=1),
                        nn.ReLU(inplace=True),
                        nn.AdaptiveAvgPool2d((pool_sz_g, pool_sz_g)),
                    )
                    self.global_roi_cnn_fc = nn.Sequential(
                        nn.Flatten(),
                        nn.Linear(hcnn_g * pool_sz_g * pool_sz_g, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                    )
                elif self.global_roi_embed == 'flat':
                    # Global uses flat mode: reuse or create separate flat projection
                    # We'll create a separate one for global to allow different patch sizes
                    in_dim_flat_g = c_bm * self.global_patch_ds * self.global_patch_ds
                    self.global_roi_flat = nn.Sequential(
                        nn.Linear(in_dim_flat_g, hidden),
                        nn.ReLU(inplace=True),
                        nn.Linear(hidden, embedding_dim),
                        nn.LayerNorm(embedding_dim),
                    )
                else:
                    self.basemap_global_proj = None

        self.layers = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num - fusion_layer_num)])
        self.layers_img = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num - fusion_layer_num)])
        self.fusion_layers = nn.ModuleList([EncoderFusionLayer(**model_params) for _ in range(fusion_layer_num)])
        self.fcp = nn.Parameter(torch.randn(1, self.model_params['bn_num'], embedding_dim))
        self.fcp_img = nn.Parameter(torch.randn(1, self.model_params['bn_img_num'], embedding_dim))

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

        if self.basemap_roi_embed == 'stats':
            pool_ = str(pool) if pool is not None else str(getattr(self, 'basemap_roi_pool', 'mean_max'))
            feats = []
            for s in scales:
                s = int(s)
                bm = basemap if s == 1 else F.avg_pool2d(basemap, kernel_size=s, stride=s)
                f = sample_basemap_roi(bm, coords01, k=k, pool=pool_)
                feats.append(f)
            return torch.cat(feats, dim=-1)

        # Rich patch embedding modes: produce (B,N,E) per scale then fuse
        tokens = []
        for s in scales:
            s = int(s)
            bm = basemap if s == 1 else F.avg_pool2d(basemap, kernel_size=s, stride=s)
            patches = sample_basemap_roi(bm, coords01, k=k, pool='none')  # (B,N,C,k,k)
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

    def _build_global_tokens(self, basemap: torch.Tensor, basemap_for_global: torch.Tensor = None) -> torch.Tensor:
        """Build shared coarse-grid global tokens from basemap.

        This provides global structural context and reduces the "node-island" effect.

        Args:
            basemap: original basemap (used as fallback if basemap_for_global is None)
            basemap_for_global: if provided, use this (typically unsmoothed or less smoothed) 
                                basemap for global tokens to preserve road skeleton/connectivity

        Returns:
            global_tokens: (B, G, E), where G = gh*gw (or empty if disabled)
        """
        if not getattr(self, 'use_global_tokens', False):
            return torch.empty((basemap.size(0), 0, self.model_params['embedding_dim']),
                               device=basemap.device, dtype=basemap.dtype)
        
        # Use separate basemap for global tokens if provided (e.g., unsmoothed to preserve structure)
        if basemap_for_global is not None:
            basemap = basemap_for_global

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
            # Use global-specific CNN (separate from local ROI CNN)
            B_g, G, C_g, H_g, W_g = patches.shape
            x = patches.view(B_g * G, C_g, H_g, W_g)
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

    def forward(self, data, img):
        """Encode nodes and (optionally) basemap context.

        Args:
            data: (B, N, 2*num_objectives) node coords in [0,1]
            img:  (B, C, H, W) xy_img from env

        Scheme A (use_node_basemap=True):
            - Sample basemap/segmentation outputs at node coords (node-aligned semantic feature)
            - Inject into node tokens with a learned gate
            - Build a lightweight img-branch token stream from the same sampled features
            - Skip PatchEmbedding and layers_img
        """
        embedded_input = self.embedding(data)

        # ------------------------------------------------------------
        # Build img-branch tokens
        # ------------------------------------------------------------
        if self.use_node_basemap:
            # Single objective: use objective-0 coords for sampling
            coords01 = data[..., 0:2]

            basemap = img
            if basemap.dim() == 3:
                basemap = basemap.unsqueeze(1)

            # Prefer basemap channels (skip point channel by default)
            if basemap.size(1) > self.basemap_channel_start:
                basemap = basemap[:, self.basemap_channel_start:, :, :]

            # Keep raw basemap for global tokens (preserve road skeleton/connectivity)
            basemap_raw = basemap

            # Optional smoothing to reduce aliasing/noise from segmentation outputs
            # This smoothed version is used for node ROI features
            if self.basemap_smooth_kernel is not None and int(self.basemap_smooth_kernel) > 1:
                k = int(self.basemap_smooth_kernel)
                basemap = F.avg_pool2d(basemap, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)

            # Prepare basemap for global tokens (separate smoothing, default=1 means no smooth)
            # Rationale: node ROI benefits from smoothing (suppress alias/noise),
            # but global tokens need sharp road skeleton/connectivity - smoothing may blur important structure
            global_smooth_k = int(getattr(self, 'global_smooth_kernel', 1))
            if global_smooth_k > 1:
                basemap_for_global = F.avg_pool2d(basemap_raw, kernel_size=global_smooth_k, stride=1, 
                                                   padding=global_smooth_k // 2, count_include_pad=False)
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
                scales=self.model_params.get("basemap_scales", (1, 2, 4))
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

            # Inject basemap features into node embeddings
            if self.use_basemap_gate and self.basemap_gate is not None:
                # Learned gate: adaptive injection amount per node
                gate = torch.sigmoid(self.basemap_gate(torch.cat([embedded_input, bm_node], dim=-1)))  # (B,N,1)
                embedded_input = embedded_input + gate * bm_node
                
                # Record gate statistics for monitoring (detach to avoid affecting gradients)
                with torch.no_grad():
                    self.gate_stats = {
                        'mean': gate.mean().item(),
                        'std': gate.std().item(),
                        'min': gate.min().item(),
                        'max': gate.max().item(),
                    }
            else:
                # Concatenation + projection: preserves full information from both sources
                # coord_emb: (B, N, E) - positional/coordinate information
                # bm_node: (B, N, E) - basemap/visual semantic features
                # Output: (B, N, E) - fused representation
                fused = torch.cat([embedded_input, bm_node], dim=-1)  # (B, N, 2E)
                embedded_input = self.basemap_fusion_proj(fused)       # (B, N, E)

            if self.training and self.basemap_dropout_p > 0.0:
                out_img = F.dropout(out_img, p=self.basemap_dropout_p, training=True)

            # Optional shared global tokens (append to img-branch stream)
            # Use basemap_for_global (unsmoothed or less smoothed) to preserve road structure
            if getattr(self, 'use_global_tokens', False):
                global_tok = self._build_global_tokens(basemap, basemap_for_global=basemap_for_global)  # (B,G,E)
                if global_tok.numel() > 0:
                    if self.training and self.basemap_dropout_p > 0.0:
                        global_tok = F.dropout(global_tok, p=self.basemap_dropout_p, training=True)
                    out_img = torch.cat([out_img, global_tok], dim=1)
        else:
            # Original path: full patch embedding + img transformer
            out_img = self.embedding_patch(img)

        # ------------------------------------------------------------
        # Encode node tokens (and optionally img tokens)
        # ------------------------------------------------------------
        out = embedded_input
        for i in range(self.model_params['encoder_layer_num'] - self.model_params['fusion_layer_num']):
            out = self.layers[i](out)
            if not self.use_node_basemap:
                out_img = self.layers_img[i](out_img)

        # ------------------------------------------------------------
        # Fusion
        # ------------------------------------------------------------
        fcp = self.fcp.repeat(data.shape[0], 1, 1)
        fcp_img = self.fcp_img.repeat(img.shape[0], 1, 1)

        for layer in self.fusion_layers:
            out, out_img, fcp, fcp_img = layer(out, out_img, fcp, fcp_img)

        return torch.cat((out, out_img), dim=1)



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

    def forward(self, input1):
        head_num = self.model_params['head_num']

        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)

        out_concat = multi_head_attention(q, k, v)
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
        num_objectives = self.model_params['num_objectives']

        # Track whether we're using node-level basemap (affects image token count)
        self.use_node_basemap = bool(self.model_params.get('use_node_basemap', False))

        hyper_input_dim = num_objectives
        hyper_hidden_embd_dim = self.model_params['hyper_hidden_dim']
        self.embd_dim = max(2, num_objectives)
        self.hyper_output_dim = 5 * self.embd_dim

        self.hyper_fc1 = nn.Linear(hyper_input_dim, hyper_hidden_embd_dim, bias=True)
        self.hyper_fc2 = nn.Linear(hyper_hidden_embd_dim, hyper_hidden_embd_dim, bias=True)
        self.hyper_fc3 = nn.Linear(hyper_hidden_embd_dim, self.hyper_output_dim, bias=True)

        self.hyper_Wq_first = nn.Linear(self.embd_dim, embedding_dim * head_num * qkv_dim, bias=False)
        self.hyper_Wq_last = nn.Linear(self.embd_dim, embedding_dim * head_num * qkv_dim, bias=False)
        self.hyper_Wk = nn.Linear(self.embd_dim, embedding_dim * head_num * qkv_dim, bias=False)
        self.hyper_Wv = nn.Linear(self.embd_dim, embedding_dim * head_num * qkv_dim, bias=False)
        self.hyper_multi_head_combine = nn.Linear(self.embd_dim, head_num * qkv_dim * embedding_dim, bias=False)

        self.Wq_last_para = None
        self.multi_head_combine_para = None

        self.k = None
        self.v = None
        self.single_head_key = None
        self.q_first = None

        # Edge bias (B,N,N) injected into logits
        self.edge_bias: Optional[torch.Tensor] = None

    def assign(self, pref):
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        hyper_embd = self.hyper_fc1(pref)
        hyper_embd = self.hyper_fc2(hyper_embd)
        mid_embd = self.hyper_fc3(hyper_embd)

        self.Wq_first_para = self.hyper_Wq_first(mid_embd[:self.embd_dim]).reshape(embedding_dim, head_num * qkv_dim)
        self.Wq_last_para = self.hyper_Wq_last(mid_embd[self.embd_dim:2 * self.embd_dim]).reshape(embedding_dim, head_num * qkv_dim)
        self.Wk_para = self.hyper_Wk(mid_embd[2 * self.embd_dim: 3 * self.embd_dim]).reshape(embedding_dim, head_num * qkv_dim)
        self.Wv_para = self.hyper_Wv(mid_embd[3 * self.embd_dim: 4 * self.embd_dim]).reshape(embedding_dim, head_num * qkv_dim)
        self.multi_head_combine_para = self.hyper_multi_head_combine(mid_embd[4 * self.embd_dim: 5 * self.embd_dim]).reshape(head_num * qkv_dim, embedding_dim)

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

        self.k = reshape_by_heads(F.linear(encoded_nodes, self.Wk_para), head_num=head_num)
        self.v = reshape_by_heads(F.linear(encoded_nodes, self.Wv_para), head_num=head_num)

        self.single_head_key = encoded_nodes[:, :self.node_size].transpose(1, 2)

    def set_q1(self, encoded_q1):
        head_num = self.model_params['head_num']
        self.q_first = reshape_by_heads(F.linear(encoded_q1, self.Wq_first_para), head_num=head_num)

    def set_edge_bias(self, edge_bias: Optional[torch.Tensor]):
        self.edge_bias = edge_bias

    def forward(self, encoded_last_node, ninf_mask, current_node: Optional[torch.Tensor] = None):
        # encoded_last_node: (B,P,E)
        # ninf_mask: (B,P,N)

        head_num = self.model_params['head_num']

        q_last = reshape_by_heads(F.linear(encoded_last_node, self.Wq_last_para), head_num=head_num)
        q = self.q_first + q_last

        # Number of non-node tokens appended after nodes (patch tokens / node ROIs / global tokens)
        num_img_tokens = int(getattr(self, 'num_img_tokens', 0))
        if num_img_tokens <= 0:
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
        mh_atten_out = F.linear(out_concat, self.multi_head_combine_para)

        score = torch.matmul(mh_atten_out, self.single_head_key)

        sqrt_embedding_dim = self.model_params['sqrt_embedding_dim']
        logit_clipping = self.model_params['logit_clipping']

        score_scaled = score / sqrt_embedding_dim
        score_clipped = logit_clipping * torch.tanh(score_scaled)

        # Inject edge bias as explicit logit correction (before masking)
        if self.edge_bias is not None and current_node is not None:
            B, P, N = ninf_mask.shape
            bias_row = self.edge_bias.gather(1, current_node.unsqueeze(-1).expand(B, P, N))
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


def multi_head_attention(q, k, v, rank2_ninf_mask=None, rank3_ninf_mask=None):
    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)

    input_s = k.size(2)

    score = torch.matmul(q, k.transpose(2, 3))
    score_scaled = score / torch.sqrt(torch.tensor(key_dim, dtype=torch.float, device=score.device))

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

 
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Add SatDINO parent directory to path so 'satdino' module can be found
satdino_parent_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../SatDINO/SatDINO-main"))
if satdino_parent_path not in sys.path:
    sys.path.insert(0, satdino_parent_path)
try:
    from satdino.vision_transformer_satdino import vit_small
    SATDINO_AVAILABLE = True
except ImportError:
    SATDINO_AVAILABLE = False
    vit_small = None  # Will raise error if used when not available

class SatDINOBackboneHook(nn.Module):
    """
    用 hook 抓某个 transformer block 的 tokens 输出。
    """
    def __init__(self, ckpt_path: str, device: torch.device,
                 layer_idx: int = -1, freeze: bool = True):
        super().__init__()
        if not SATDINO_AVAILABLE:
            raise ImportError("SatDINO module not available. Please ensure SatDINO is properly installed.")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.backbone = vit_small(patch_size=16)
        self.backbone.load_state_dict(ckpt["teacher"], strict=True)

        self.layer_idx = layer_idx if layer_idx >= 0 else (len(self.backbone.blocks) - 1)
        self._cache = {}
        self._hook = self.backbone.blocks[self.layer_idx].register_forward_hook(self._hook_fn)

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.backbone.to(device)

    def _hook_fn(self, module, inp, out):
        # out: [B, 1+N, C]
        self._cache["tokens"] = out

    def forward(self, x):
        self._cache.clear()
        _ = self.backbone(x)
        return self._cache["tokens"]  # [B, 1+N, C]


class SatDINOPatchEmbedding(nn.Module):
    """
    用 SatDINO 替代原 PatchEmbedding：
    输出 (B, num_patches, embedding_dim) 以兼容你现有 layers_img / fusion / decoder。
    """
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params

        self.img_size = int(model_params["img_size"])
        self.patch_size = int(model_params["patch_size"])
        self.embed_dim = int(model_params["embedding_dim"])

        # 你 decoder 里用这个算 num_patches，因此这里也必须对齐
        self.patches = self.img_size // self.patch_size  # p
        self.num_patches = self.patches * self.patches

        # --- SatDINO 配置 ---
        ckpt_path = model_params.get("satdino_ckpt_path", None)
        if ckpt_path is None:
            raise ValueError("Please set model_params['satdino_ckpt_path'] to your satdino .pth checkpoint.")

        layer_idx = int(model_params.get("satdino_layer_idx", -1))
        freeze = bool(model_params.get("satdino_freeze", True))

        # 归一化（建议你把你数据集统计的 mean/std 填进 model_params）
        mean = model_params.get("satdino_mean", (0.485, 0.456, 0.406))
        std = model_params.get("satdino_std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1,3,1,1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1,3,1,1), persistent=False)

        # 注意：这里不在 init 里拿 device，forward 时用输入的 device
        self._ckpt_path = ckpt_path
        self._layer_idx = layer_idx
        self._freeze = freeze
        self.sat = None  # lazy init

        # SatDINO vit_small embed_dim=384
        self.sat_dim = 384
        self.proj = nn.Linear(self.sat_dim, self.embed_dim)

        # 保留你原来的 position_proj（很推荐）
        self.position_proj = nn.Sequential(
            nn.Linear(2, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, self.embed_dim)
        )

        # 用于把 SatDINO 的 patch 网格自适应到 (p,p)
        self.pool = nn.AdaptiveAvgPool2d((self.patches, self.patches))

    def _lazy_build(self, device):
        if self.sat is None:
            self.sat = SatDINOBackboneHook(
                ckpt_path=self._ckpt_path,
                device=device,
                layer_idx=self._layer_idx,
                freeze=self._freeze
            )

    def forward(self, x):
        """
        x: (B, C, H, W) 期望 C=3（若不是，建议你在数据侧/前处理先改成 3）
        return: (B, p*p, embedding_dim)
        """
        self._lazy_build(x.device)

        # 1) 可选：把输入 resize 到 SatDINO 更熟悉的尺度（你也可以在数据管道里做）
        # 这里不强制 224，直接让 backbone 处理；若其内部不支持插值 pos embed，
        # 你就把 img_size 设成 224 或在数据侧 resize 到 224。
        # x = F.interpolate(x, size=(224,224), mode="bilinear", align_corners=False)

        # 2) 归一化到 SatDINO 训练分布
        x = (x - self.mean) / (self.std + 1e-6)

        # 3) 取中间层 tokens: [B, 1+N, 384]
        tokens = self.sat(x)

        # 4) 去掉 CLS -> patch tokens [B, N, 384]
        patch = tokens[:, 1:, :]

        # 5) reshape 成 feature map [B, 384, Ht, Wt]
        B, N, C = patch.shape
        s = int(N ** 0.5)
        if s * s != N:
            raise ValueError(f"SatDINO patch tokens N={N} is not square; cannot reshape.")
        fmap = patch.transpose(1, 2).contiguous().view(B, C, s, s)

        # 6) 自适应池化到 (p,p)，确保 num_patches 对齐 decoder 的计算
        fmap = self.pool(fmap)  # [B,384,p,p]

        # 7) flatten 回 tokens [B, p*p, 384] -> proj -> [B, p*p, E]
        patch2 = fmap.flatten(2).transpose(1, 2).contiguous()  # [B,p*p,384]
        out = self.proj(patch2)  # [B,p*p,E]

        # 8) 加回空间位置编码（与你原 PatchEmbedding 一致）
        device = x.device
        grid_x, grid_y = torch.meshgrid(
            torch.arange(self.patches, device=device),
            torch.arange(self.patches, device=device),
            indexing='ij'
        )
        xy = torch.stack([grid_x, grid_y], dim=-1).reshape(1, -1, 2).float()
        xy = xy / max(1, (self.patches - 1))
        out = out + self.position_proj(xy)

        return out
