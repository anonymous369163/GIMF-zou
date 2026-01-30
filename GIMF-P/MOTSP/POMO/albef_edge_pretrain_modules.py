
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


# ============================================================
# Utilities
# ============================================================

def pairwise_euclidean(coords: torch.Tensor) -> torch.Tensor:
    """
    Args:
        coords: (B, N, 2) in normalized coordinates [0,1] (or any consistent scale)
    Returns:
        dist: (B, N, N)
    """
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
    return dist


def build_knn_edges(euclid_dist: torch.Tensor, k: int, include_self: bool = False) -> torch.Tensor:
    """
    Build directed KNN edges per node.

    Args:
        euclid_dist: (B, N, N)
        k: neighbors per node
        include_self: if False, excludes self edge

    Returns:
        knn_idx: (B, N, k) indices of neighbors for each node
    """
    B, N, _ = euclid_dist.shape
    k = min(k, N if include_self else (N - 1))
    d = euclid_dist.clone()
    if not include_self:
        # mask diagonal to avoid selecting self
        idx = torch.arange(N, device=euclid_dist.device)
        d[:, idx, idx] = float('inf')
    _, knn_idx = torch.topk(d, k=k, largest=False, dim=-1)  # (B,N,k)
    return knn_idx


def edges_to_flat_indices(src: torch.Tensor, dst: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert batched (B,E) src/dst to flat indices (B*E) over flattened nodes (B*N).
    """
    B, E = src.shape
    base = (torch.arange(B, device=src.device) * N).unsqueeze(1)  # (B,1)
    src_flat = (src + base).reshape(-1)
    dst_flat = (dst + base).reshape(-1)
    return src_flat, dst_flat


def gather_edge_values(mat: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    Gather mat[b, i, j] for edges (i=src, j=dst)

    Args:
        mat: (B,N,N)
        src: (B,E)
        dst: (B,E)
    Returns:
        val: (B,E)
    """
    B, E = src.shape
    b_idx = torch.arange(B, device=mat.device).unsqueeze(1).expand(B, E)
    return mat[b_idx, src, dst]


def make_edge_geom_features(coords: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, euclid_dist: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Geometric edge features that are always available at inference.

    Features:
        dx, dy, log(de), dir_sin, dir_cos
    Shape:
        (B,E,Fg)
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
        de = gather_edge_values(euclid_dist, src, dst).clamp_min(1e-6)  # (B,E)
    log_de = torch.log(de + 1e-6)
    # Direction encoding
    norm = torch.sqrt(dx * dx + dy * dy + 1e-6)
    dir_cos = dx / norm
    dir_sin = dy / norm

    feat = torch.stack([dx, dy, log_de, dir_sin, dir_cos], dim=-1)  # (B,E,5)
    return feat


# ============================================================
# Graph Encoder (edge-as-text modality)
# ============================================================

class GraphEdgeEncoder(nn.Module):
    """
    Lightweight message passing encoder that can consume:
      - geom edge features (always available)
      - semantic edge features (train-only) which can be masked (MEM)
    Designed to be scalable: O(B * E) where E ~ N*K.

    Input graph is directed (src -> dst).
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_layers: int = 3,
        edge_geom_dim: int = 5,
        edge_sem_dim: int = 1,
        edge_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_sem_token: bool = True,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.edge_geom_dim = edge_geom_dim
        self.edge_sem_dim = edge_sem_dim
        self.edge_hidden_dim = edge_hidden_dim
        self.dropout = dropout
        self.use_sem_token = use_sem_token

        self.node_in = nn.Linear(2, embedding_dim)

        # Edge feature embedding: [geom, sem_or_mask] -> edge_hidden
        self.edge_in = nn.Sequential(
            nn.Linear(edge_geom_dim + edge_sem_dim, edge_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(edge_hidden_dim, edge_hidden_dim),
        )

        if use_sem_token:
            self.sem_mask_token = nn.Parameter(torch.zeros(edge_sem_dim))
            nn.init.normal_(self.sem_mask_token, std=0.02)
        else:
            self.register_parameter("sem_mask_token", None)

        # Message passing blocks
        self.msg_mlps = nn.ModuleList()
        self.upd_mlps = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.msg_mlps.append(
                nn.Sequential(
                    nn.Linear(embedding_dim + edge_hidden_dim, edge_hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(edge_hidden_dim, embedding_dim),
                )
            )
            self.upd_mlps.append(
                nn.Sequential(
                    nn.Linear(embedding_dim * 2, edge_hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(edge_hidden_dim, embedding_dim),
                )
            )
            self.norms.append(nn.LayerNorm(embedding_dim))

    def forward(
        self,
        coords: torch.Tensor,         # (B,N,2)
        src: torch.Tensor,            # (B,E)
        dst: torch.Tensor,            # (B,E)
        edge_geom: torch.Tensor,      # (B,E,Fg)
        edge_sem: Optional[torch.Tensor] = None,        # (B,E,Fs) train-only
        sem_mask: Optional[torch.Tensor] = None,        # (B,E) bool, True=masked (geom-only)
        detach_sem_input: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            edge_sem: semantic edge features (e.g., log-detour) only available in training
            sem_mask: if provided, edges with sem_mask=True will have semantic feature replaced by mask token (or 0)
            detach_sem_input: if True, detach semantic input (teacher forcing without leaking gradient through labels)

        Returns:
            node_emb: (B,N,embedding_dim)
        """
        B, N, _ = coords.shape
        _, E = src.shape
        device = coords.device

        h = self.node_in(coords)  # (B,N,D)
        h = F.dropout(h, p=self.dropout, training=self.training)

        if edge_sem is None:
            edge_sem_in = torch.zeros(B, E, self.edge_sem_dim, device=device, dtype=edge_geom.dtype)
        else:
            edge_sem_in = edge_sem
            if detach_sem_input:
                edge_sem_in = edge_sem_in.detach()

        if sem_mask is not None:
            # sem_mask True => use geom-only (mask out semantic)
            if self.use_sem_token and self.sem_mask_token is not None:
                token = self.sem_mask_token.view(1, 1, -1).to(edge_geom.dtype)
                edge_sem_in = torch.where(sem_mask.unsqueeze(-1), token, edge_sem_in)
            else:
                edge_sem_in = torch.where(sem_mask.unsqueeze(-1), torch.zeros_like(edge_sem_in), edge_sem_in)

        e_feat = torch.cat([edge_geom, edge_sem_in], dim=-1)  # (B,E,Fg+Fs)
        e_emb = self.edge_in(e_feat)  # (B,E,Eh)
        e_emb = F.dropout(e_emb, p=self.dropout, training=self.training)

        # Flatten for scatter aggregation
        src_flat, dst_flat = edges_to_flat_indices(src, dst, N)  # (B*E,)
        h_flat = h.reshape(B * N, -1)                             # (B*N,D)
        e_flat = e_emb.reshape(B * E, -1)                         # (B*E,Eh)

        # Precompute in-degree for mean aggregation (stable across varying k)
        deg = torch.zeros(B * N, device=device, dtype=h_flat.dtype)
        deg.index_add_(0, dst_flat, torch.ones(B * E, device=device, dtype=h_flat.dtype))
        deg = deg.clamp_min(1.0).unsqueeze(-1)  # (B*N, 1), avoid div-by-zero

        for l in range(self.num_layers):
            # messages: m = MLP([h_src, e])
            hs = h_flat.index_select(0, src_flat)                 # (B*E,D)
            m_in = torch.cat([hs, e_flat], dim=-1)                # (B*E,D+Eh)
            m = self.msg_mlps[l](m_in)                            # (B*E,D)
            m = F.dropout(m, p=self.dropout, training=self.training)

            # aggregate to dst (mean aggregation with degree normalization)
            agg = torch.zeros_like(h_flat)                        # (B*N,D)
            agg.index_add_(0, dst_flat, m)
            agg = agg / deg  # normalize by in-degree for stable scale

            # update
            upd_in = torch.cat([h_flat, agg], dim=-1)             # (B*N,2D)
            dh = self.upd_mlps[l](upd_in)                         # (B*N,D)
            h_flat = self.norms[l](h_flat + F.dropout(dh, p=self.dropout, training=self.training))

        return h_flat.reshape(B, N, -1)


# ============================================================
# Edge Projector / Heads
# ============================================================

class EdgeProjector(nn.Module):
    """
    Project pairwise node embeddings into an edge embedding for ITC.
    
    Supports edge_geom=None for Image projector (forces learning from pure visual features).
    """
    def __init__(self, embedding_dim: int, proj_dim: int = 128, geom_dim: int = 5, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.geom_dim = geom_dim
        
        # MLP with geometry features
        self.mlp_with_geom = nn.Sequential(
            nn.Linear(embedding_dim * 3 + geom_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        
        # MLP without geometry features (for Image projector)
        self.mlp_no_geom = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        
        self.ln = nn.LayerNorm(proj_dim)

    def forward(self, node_emb: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_geom: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            node_emb: (B,N,D)
            src,dst: (B,E)
            edge_geom: (B,E,G) or None. If None, uses mlp_no_geom (for Image projector).
        Returns:
            z: (B,E,proj_dim) L2-normalized
        """
        B, N, D = node_emb.shape
        _, E = src.shape
        hi = node_emb.gather(1, src.unsqueeze(-1).expand(-1, -1, D))
        hj = node_emb.gather(1, dst.unsqueeze(-1).expand(-1, -1, D))
        
        # Base features: [hi, hj, |hi - hj|]
        base_feat = torch.cat([hi, hj, (hi - hj).abs()], dim=-1)
        
        if edge_geom is not None:
            # Include geometry features
            feat = torch.cat([base_feat, edge_geom], dim=-1)
            z = self.mlp_with_geom(feat)
        else:
            # No geometry features (forces learning from node embeddings only)
            z = self.mlp_no_geom(base_feat)
        
        z = self.ln(z)
        z = F.normalize(z, dim=-1)
        return z


class MemEdgeHead(nn.Module):
    """
    Predict masked semantic edge value (detour) from node embeddings.
    Supports:
      - bin classification (optional)
      - regression (log-detour)
    """
    def __init__(self, embedding_dim: int, geom_dim: int = 5, hidden_dim: int = 256, num_bins: int = 16, dropout: float = 0.1):
        super().__init__()
        self.num_bins = num_bins

        self.backbone = nn.Sequential(
            nn.Linear(embedding_dim * 3 + geom_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.bin_head = nn.Linear(hidden_dim, num_bins) if num_bins > 0 else None
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, node_emb: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_geom: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, D = node_emb.shape
        hi = node_emb.gather(1, src.unsqueeze(-1).expand(-1, -1, D))
        hj = node_emb.gather(1, dst.unsqueeze(-1).expand(-1, -1, D))
        x = torch.cat([hi, hj, (hi - hj).abs(), edge_geom], dim=-1)
        h = self.backbone(x)
        out = {"reg": self.reg_head(h).squeeze(-1)}  # (B,E)
        if self.bin_head is not None:
            out["bin_logits"] = self.bin_head(h)     # (B,E,num_bins)
        return out


# ============================================================
# Cross-modal fusion (optional, ALBEF-style)
# ============================================================

class CrossAttnFusionBlock(nn.Module):
    """
    One block: image nodes attend to graph nodes (graph is "text/edge" modality proxy).
    """
    def __init__(self, embedding_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = dropout

    def forward(self, img_nodes: torch.Tensor, graph_nodes: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # img_nodes: (B,N,D), graph_nodes: (B,N,D)
        attn_out, _ = self.attn(img_nodes, graph_nodes, graph_nodes, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm1(img_nodes + F.dropout(attn_out, p=self.dropout, training=self.training))
        f = self.ffn(x)
        x = self.norm2(x + F.dropout(f, p=self.dropout, training=self.training))
        return x


class CrossModalFusion(nn.Module):
    def __init__(self, embedding_dim: int, num_layers: int = 2, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([CrossAttnFusionBlock(embedding_dim, num_heads, dropout) for _ in range(num_layers)])

    def forward(self, img_nodes: torch.Tensor, graph_nodes: torch.Tensor) -> torch.Tensor:
        x = img_nodes
        for blk in self.blocks:
            x = blk(x, graph_nodes)
        return x


# ============================================================
# Losses
# ============================================================

def itc_inbatch_loss(z_img: torch.Tensor, z_graph: torch.Tensor, tau: float = 0.07, max_edges: int = 4096) -> torch.Tensor:
    """
    InfoNCE with in-batch negatives, edge-level.

    Args:
        z_img: (B,E,D) normalized
        z_graph: (B,E,D) normalized
    """
    B, E, D = z_img.shape
    device = z_img.device
    M = B * E
    Zi = z_img.reshape(M, D)
    Zg = z_graph.reshape(M, D)

    if M > max_edges:
        idx = torch.randperm(M, device=device)[:max_edges]
        Zi = Zi.index_select(0, idx)
        Zg = Zg.index_select(0, idx)
        M = Zi.shape[0]

    logits = (Zi @ Zg.t()) / tau  # (M,M)
    labels = torch.arange(M, device=device)

    loss_i2g = F.cross_entropy(logits, labels)
    loss_g2i = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_i2g + loss_g2i)


class GatherLayer(torch.autograd.Function):
    """
    Gather tensors from all ranks with gradient support.
    Backprop passes gradient only to local rank's portion.
    """
    @staticmethod
    def forward(ctx, x):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        ctx.rank = rank
        ctx.batch_size = x.size(0)
        
        # Gather from all ranks
        gathered = [torch.zeros_like(x) for _ in range(world_size)]
        dist.all_gather(gathered, x.contiguous())
        return torch.cat(gathered, dim=0)
    
    @staticmethod
    def backward(ctx, grad_output):
        # Only backprop gradient to this rank's portion
        rank = ctx.rank
        batch_size = ctx.batch_size
        return grad_output[rank * batch_size : (rank + 1) * batch_size]


def itc_inbatch_loss_ddp(
    z_img: torch.Tensor, 
    z_graph: torch.Tensor, 
    tau: float = 0.07, 
    max_edges: int = 4096,
    use_ddp_gather: bool = True
) -> torch.Tensor:
    """
    InfoNCE with in-batch negatives, edge-level.
    Supports DDP all_gather for more negatives across ranks.

    Args:
        z_img: (B,E,D) normalized
        z_graph: (B,E,D) normalized
        tau: temperature for softmax
        max_edges: max edges to use (for memory efficiency)
        use_ddp_gather: if True and DDP is active, gather from all ranks
    """
    B, E, D = z_img.shape
    device = z_img.device
    M = B * E
    Zi = z_img.reshape(M, D)
    Zg = z_graph.reshape(M, D)

    # Subsample if too many edges
    if M > max_edges:
        idx = torch.randperm(M, device=device)[:max_edges]
        Zi = Zi.index_select(0, idx)
        Zg = Zg.index_select(0, idx)
        M = Zi.shape[0]

    # DDP all_gather for more negatives
    if use_ddp_gather and dist.is_initialized() and dist.get_world_size() > 1:
        # Gather embeddings from all ranks
        Zi_all = GatherLayer.apply(Zi)  # (world_size * M, D)
        Zg_all = GatherLayer.apply(Zg)  # (world_size * M, D)
        
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        M_all = Zi_all.size(0)
        
        # Compute logits: local queries vs all keys
        logits_i2g = (Zi @ Zg_all.t()) / tau  # (M, world_size*M)
        logits_g2i = (Zg @ Zi_all.t()) / tau  # (M, world_size*M)
        
        # Labels: diagonal block for this rank
        labels = torch.arange(M, device=device) + rank * M
        
        loss_i2g = F.cross_entropy(logits_i2g, labels)
        loss_g2i = F.cross_entropy(logits_g2i, labels)
    else:
        # Single GPU or DDP disabled: standard in-batch
        logits = (Zi @ Zg.t()) / tau  # (M,M)
        labels = torch.arange(M, device=device)

        loss_i2g = F.cross_entropy(logits, labels)
        loss_g2i = F.cross_entropy(logits.t(), labels)
    
    return 0.5 * (loss_i2g + loss_g2i)


def mem_loss(
    pred: Dict[str, torch.Tensor],
    target_reg: torch.Tensor,
    mask: torch.Tensor,
    num_bins: int = 16,
    bin_min: float = 0.0,
    bin_max: float = 4.0,
    lambda_reg: float = 1.0,
) -> torch.Tensor:
    """
    MEM loss computed only on masked edges.

    Args:
        pred["reg"]: (B,E)
        pred["bin_logits"]: (B,E,num_bins) optional
        target_reg: (B,E) log-detour ground truth
        mask: (B,E) bool where True means masked (needs prediction)
    """
    device = target_reg.device
    if mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    # Regression loss
    reg_pred = pred["reg"][mask]
    reg_tgt = target_reg[mask]
    loss_reg = F.smooth_l1_loss(reg_pred, reg_tgt, reduction='mean')

    loss = lambda_reg * loss_reg

    if "bin_logits" in pred and pred["bin_logits"] is not None and num_bins > 0:
        # Bin classification (optional stabilizer)
        # bucketize target into [0,num_bins-1]
        edges = torch.linspace(bin_min, bin_max, steps=num_bins + 1, device=device)
        # torch.bucketize returns in [0, len(edges)]
        bin_idx = torch.bucketize(reg_tgt.clamp(bin_min, bin_max - 1e-6), edges) - 1
        bin_idx = bin_idx.clamp(0, num_bins - 1)
        logits = pred["bin_logits"][mask]  # (M,num_bins)
        loss_bin = F.cross_entropy(logits, bin_idx, reduction='mean')
        loss = loss + loss_bin

    return loss


# ============================================================
# Pure Image Encoder (no coords embedding, no node self-attention)
# ============================================================

def sample_basemap_roi(
    basemap: torch.Tensor,
    coords01: torch.Tensor,
    k: int = 11,
    pool: str = "mean_max",
    boundary_aware: bool = True,
) -> torch.Tensor:
    """
    Sample a KxK ROI around each node.

    Args:
        basemap: (B, C, H, W)
        coords01: (B, N, 2) in [0,1], where coords01[...,0] maps to H, coords01[...,1] maps to W
        k: odd integer ROI size
        pool: "mean" | "max" | "mean_max" | "none"
        boundary_aware: if True, shift ROI center to keep entire ROI within image bounds (no zero padding)

    Returns:
        If pool != "none": feat: (B, N, C) or (B, N, 2C)
        If pool == "none": patches: (B, N, C, k, k)
    """
    assert k % 2 == 1, "k should be odd"
    B, C, H, W = basemap.shape
    coords01 = torch.clamp(coords01, 0.0, 1.0)

    r = (k - 1) // 2
    
    if boundary_aware:
        # Shift ROI center to ensure entire ROI stays within image bounds
        # In [0,1] coords, the valid range for center is [r/(H-1), 1 - r/(H-1)] for row
        # and [r/(W-1), 1 - r/(W-1)] for col
        r_norm_h = r / max(1, H - 1)
        r_norm_w = r / max(1, W - 1)
        
        # Clamp coords to valid range where ROI won't exceed boundaries
        coords01_row = torch.clamp(coords01[..., 0], r_norm_h, 1.0 - r_norm_h)
        coords01_col = torch.clamp(coords01[..., 1], r_norm_w, 1.0 - r_norm_w)
        coords01 = torch.stack([coords01_row, coords01_col], dim=-1)
    
    # base grid (B,N,2) in [-1,1], grid_sample expects (x=W, y=H)
    gx = coords01[..., 1] * 2.0 - 1.0  # W
    gy = coords01[..., 0] * 2.0 - 1.0  # H
    base = torch.stack([gx, gy], dim=-1)  # (B, N, 2)

    # offsets in normalized coords
    dy = torch.linspace(-r, r, steps=k, device=basemap.device, dtype=basemap.dtype) * (2.0 / max(1, (H - 1)))
    dx = torch.linspace(-r, r, steps=k, device=basemap.device, dtype=basemap.dtype) * (2.0 / max(1, (W - 1)))
    oy, ox = torch.meshgrid(dy, dx, indexing="ij")
    offset = torch.stack([ox, oy], dim=-1)  # (k,k,2)

    grid = base[:, :, None, None, :] + offset[None, None, :, :, :]
    grid = grid.view(B, -1, k * k, 2)

    sampled = F.grid_sample(
        basemap, grid,
        mode="bilinear",
        padding_mode="zeros",  # Won't be used if boundary_aware=True
        align_corners=False,
    )

    patches = sampled.view(B, C, -1, k, k).permute(0, 2, 1, 3, 4).contiguous()

    if pool == "none":
        return patches
    if pool == "mean":
        return patches.mean(dim=(3, 4))
    if pool == "max":
        return patches.amax(dim=(3, 4))
    if pool == "mean_max":
        return torch.cat([patches.mean(dim=(3, 4)), patches.amax(dim=(3, 4))], dim=-1)
    raise ValueError(f"Unknown pool: {pool}")


class ImageSelfAttnLayer(nn.Module):
    """Simple self-attention layer for image tokens."""
    def __init__(self, embedding_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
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
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + F.dropout(attn_out, p=self.dropout, training=self.training))
        f = self.ffn(x)
        x = self.norm2(x + F.dropout(f, p=self.dropout, training=self.training))
        return x


class PureImageEncoder(nn.Module):
    """
    Pure Image Encoder: ROI Sampling + Image Self-Attention
    
    Key design:
    - Does NOT include coords embedding (no coords self-attention)
    - Defaults to removing point channel (channel 0) to prevent coords leakage
    - Does NOT add position embedding by default (prevents "coords shortcut" in ITC)
    - Uses ROI sampling to extract node-aligned features from basemap
    - Supports two ROI embedding modes:
      - "stats": mean/max/mean_max pooling (legacy, very compressed)
      - "cnn": small CNN to extract features with spatial structure preserved
    - Applies Image Self-Attention to these features
    
    IMPORTANT: ROI sampling uses coords to determine WHERE to sample, but the
    coords themselves are NOT encoded into the output features. This forces
    the model to learn from visual content, not geometric shortcuts.
    """
    def __init__(self, model_params: dict):
        super().__init__()
        self.model_params = model_params
        
        embedding_dim = int(model_params.get('embedding_dim', 128))
        num_layers = int(model_params.get('pure_img_layers', 3))
        num_heads = int(model_params.get('head_num', 8))
        dropout = float(model_params.get('dropout', 0.1))
        
        # ROI sampling parameters
        self.roi_k = int(model_params.get('basemap_roi_k', 11))
        self.roi_pool = str(model_params.get('basemap_roi_pool', 'mean_max'))
        
        # ROI embedding mode: "stats" (mean_max pooling) or "cnn" (CNN feature extraction)
        self.roi_embed = str(model_params.get('basemap_roi_embed', 'stats')).lower()
        
        # Hard constraint: default to NOT using point channel (prevents coords leakage)
        self.use_point_channel = bool(model_params.get('use_point_channel', False))
        self.basemap_channel_start = int(model_params.get('basemap_channel_start', 1))
        
        # Position embedding switch: default OFF to prevent coords shortcut in ITC
        # Only enable for ablation experiments
        self.add_pos_embedding = bool(model_params.get('img_add_pos_embedding', False))
        
        # Input channels for ROI projection
        in_channels = int(model_params.get('in_channels', 8))
        if not self.use_point_channel:
            # Remove point channel(s)
            in_channels = in_channels - self.basemap_channel_start
        self.in_channels = in_channels
        
        if self.roi_embed == 'cnn':
            # CNN mode: extract features with spatial structure preserved
            # CNN architecture: 3 conv layers with stride=2, then adaptive pool to 4x4
            hcnn = int(model_params.get('basemap_roi_cnn_hidden', max(32, embedding_dim // 4)))
            self.roi_cnn_pool_size = int(model_params.get('basemap_roi_cnn_pool_size', 4))
            pool_sz = self.roi_cnn_pool_size
            
            self.roi_cnn = nn.Sequential(
                nn.Conv2d(in_channels, hcnn, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hcnn, hcnn, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hcnn, hcnn, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((pool_sz, pool_sz)),  # (4,4) retains spatial info
            )
            self.roi_cnn_fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(hcnn * pool_sz * pool_sz, embedding_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embedding_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
            )
            self.roi_proj = None  # Not used in CNN mode
        else:
            # Stats mode (legacy): mean_max pooling
            # ROI feature projection
            # mean_max pool doubles the channels
            roi_feat_dim = in_channels * 2 if self.roi_pool == 'mean_max' else in_channels
            self.roi_proj = nn.Sequential(
                nn.Linear(roi_feat_dim, embedding_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embedding_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
            )
            self.roi_cnn = None
            self.roi_cnn_fc = None
        
        # Image Self-Attention layers
        self.layers = nn.ModuleList([
            ImageSelfAttnLayer(embedding_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Position embedding (only used if add_pos_embedding=True, for ablation)
        if self.add_pos_embedding:
            self.pos_proj = nn.Sequential(
                nn.Linear(2, embedding_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embedding_dim, embedding_dim),
            )
        else:
            self.pos_proj = None
        
    def forward(self, xy_img: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xy_img: (B, C, H, W) image tensor
            coords: (B, N, 2) node coordinates in [0,1], used ONLY for ROI sampling position
            
        Returns:
            img_nodes: (B, N, E) pure image features (NO coords info encoded!)
        """
        B, _, _, _ = xy_img.shape
        N = coords.size(1)
        
        # Hard constraint: default to removing point channel
        if not self.use_point_channel:
            # Only use basemap/road prob channels, skip channel 0 (point/node heatmap)
            xy_img = xy_img[:, self.basemap_channel_start:, :, :]
        
        # ROI sampling at node positions
        # NOTE: coords is used ONLY to determine sampling location, NOT encoded into features
        coords01 = coords[..., 0:2]  # Use first 2 dims as (row, col) in [0,1]
        
        if self.roi_embed == 'cnn':
            # CNN mode: sample full patches then apply CNN
            roi_patches = sample_basemap_roi(xy_img, coords01, k=self.roi_k, pool="none")
            # roi_patches: (B, N, C, k, k)
            
            # Reshape for CNN: (B*N, C, k, k)
            C = roi_patches.size(2)
            roi_patches = roi_patches.view(B * N, C, self.roi_k, self.roi_k)
            
            # Apply CNN
            cnn_feat = self.roi_cnn(roi_patches)  # (B*N, hcnn, pool_sz, pool_sz)
            x = self.roi_cnn_fc(cnn_feat)  # (B*N, E)
            x = x.view(B, N, -1)  # (B, N, E)
        else:
            # Stats mode: pooled features
            roi_feat = sample_basemap_roi(xy_img, coords01, k=self.roi_k, pool=self.roi_pool)
            # roi_feat: (B, N, C) or (B, N, 2C) depending on pool
            
            # Project ROI features to embedding dim
            x = self.roi_proj(roi_feat)  # (B, N, E)
        
        # Position embedding: DISABLED by default to prevent "coords shortcut"
        # Only enable for ablation experiments (--img_add_pos_embedding)
        if self.add_pos_embedding and self.pos_proj is not None:
            x = x + self.pos_proj(coords01)
        
        # Image Self-Attention (permutation equivariant, no position info)
        for layer in self.layers:
            x = layer(x)
        
        return x


# ============================================================
# Edge Sampling for MEM (from KNN edge set)
# ============================================================

def sample_edges_for_mem_from_knn(
    euclid_on_knn: torch.Tensor,
    detour_on_knn: torch.Tensor,
    k_near: int = 64,
    k_far: int = 32,
    k_hard: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample edges for MEM from within the KNN edge set.
    
    Args:
        euclid_on_knn: (B, E) Euclidean distance for KNN edges
        detour_on_knn: (B, E) log-detour for KNN edges
        k_near: number of nearest edges to sample
        k_far: number of farthest edges to sample (within KNN)
        k_hard: number of high-detour edges to sample
        
    Returns:
        near_idx, far_idx, hard_idx: (B, k) indices within [0, E)
    """
    B, E = euclid_on_knn.shape
    
    # Clamp k values to not exceed E
    k_near = min(k_near, E)
    k_far = min(k_far, E)
    k_hard = min(k_hard, E)
    
    # near: smallest Euclidean distance
    _, near_idx = torch.topk(euclid_on_knn, k=k_near, largest=False, dim=-1)
    
    # far: largest Euclidean distance (within KNN, so relatively far)
    _, far_idx = torch.topk(euclid_on_knn, k=k_far, largest=True, dim=-1)
    
    # hard: largest log-detour (most difficult edges)
    _, hard_idx = torch.topk(detour_on_knn, k=k_hard, largest=True, dim=-1)
    
    return near_idx, far_idx, hard_idx


def merge_edge_indices(near_idx: torch.Tensor, far_idx: torch.Tensor, hard_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Merge edge indices and create a mask for unique elements.
    More stable than torch.unique(..., dim=-1).
    
    Args:
        near_idx, far_idx, hard_idx: (B, k_*) edge indices
        
    Returns:
        sorted_idx: (B, k_total) sorted indices
        unique_mask: (B, k_total) bool mask where True = unique (first occurrence)
    """
    B = near_idx.size(0)
    all_idx = torch.cat([near_idx, far_idx, hard_idx], dim=-1)  # (B, k_total)
    
    # Sort to group duplicates
    sorted_idx, _ = torch.sort(all_idx, dim=-1)
    
    # Detect unique elements (first occurrence after sort)
    diff = torch.diff(sorted_idx, dim=-1)
    unique_mask = torch.cat([
        torch.ones(B, 1, device=all_idx.device, dtype=torch.bool),
        diff != 0
    ], dim=-1)
    
    return sorted_idx, unique_mask
