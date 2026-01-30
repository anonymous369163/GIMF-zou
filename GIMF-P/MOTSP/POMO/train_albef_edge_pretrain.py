#!/usr/bin/env python3
"""
ALBEF-style Edge Pretraining for MOTSP

Core idea:
  - Treat EDGE as "text-like" modality (Graph branch), and basemap as Image modality.
  - Graph branch consumes:
        e_geom (always available) + e_sem (train-only, log-detour), with MEM masking on e_sem.
  - Image branch consumes:
        basemap/segmentation image + coords -> node embeddings.
  - ITC (InfoNCE) aligns edge embeddings between two branches (using teacher graph embeddings).
  - MEM reconstructs masked edge semantics (log-detour) from graph embeddings (masked graph pass).
  - (Optional) Fusion: image nodes attend to graph nodes, and fused nodes regress log-detour on sampled edges.

Inference usage:
  - You can run graph branch with geom-only edges (i.e., all e_sem masked),
    reuse fusion layers, and output fused/image embeddings to your TSP solver.

This script reuses the same dataset/env utilities as train_edge_prediction_only.py.
"""

import argparse
import os
import sys
import glob
import random
import logging
import shutil
from datetime import datetime

# Setup path BEFORE importing project modules
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

# Project imports (same as your edge-only script)
from MOTSPEnv import TSPEnv
from MOTSProblemDef import MultiDatasetLoader
from utils.utils import copy_all_src  # For saving source code

from albef_edge_pretrain_modules import (
    pairwise_euclidean,
    build_knn_edges,
    gather_edge_values,
    make_edge_geom_features,
    GraphEdgeEncoder,
    EdgeProjector,
    MemEdgeHead,
    CrossModalFusion,
    itc_inbatch_loss,
    itc_inbatch_loss_ddp,
    mem_loss,
    PureImageEncoder,
    sample_edges_for_mem_from_knn,
    merge_edge_indices,
)

# Experiment tracking
from experiment_manager import add_experiment, update_experiment_metrics

# ============================================================
# Helper: compute log-detour target
# ============================================================

def compute_log_detour(dist_mat: torch.Tensor, euclid_dist: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dist_mat = dist_mat.clamp_min(eps)
    euclid_dist = euclid_dist.clamp_min(eps)
    ratio = dist_mat / euclid_dist
    return torch.log(ratio.clamp_min(1.0))  # log-detour >= 0


def compute_pearson_correlation(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute Pearson correlation coefficient using PyTorch.

    Args:
        pred: (N,) predicted values
        target: (N,) target values

    Returns:
        Pearson correlation coefficient (scalar tensor)
    """
    if pred.numel() < 2:
        return torch.tensor(0.0, device=pred.device)

    pred_centered = pred - pred.mean()
    target_centered = target - target.mean()

    numerator = (pred_centered * target_centered).sum()
    denominator = torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum())

    if denominator < 1e-8:
        return torch.tensor(0.0, device=pred.device)

    return numerator / denominator


def compute_spearman_correlation(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute Spearman rank correlation coefficient using PyTorch.
    
    Args:
        pred: (N,) predicted values
        target: (N,) target values
    
    Returns:
        Spearman correlation coefficient (scalar tensor)
    """
    if pred.numel() < 2:
        return torch.tensor(0.0, device=pred.device)
    
    # Convert to ranks
    def to_rank(x):
        # argsort gives indices that would sort x
        # argsort of argsort gives the rank of each element
        return torch.argsort(torch.argsort(x)).float()
    
    pred_rank = to_rank(pred)
    target_rank = to_rank(target)
    
    # Pearson correlation on ranks = Spearman correlation
    pred_centered = pred_rank - pred_rank.mean()
    target_centered = target_rank - target_rank.mean()
    
    numerator = (pred_centered * target_centered).sum()
    denominator = torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum())
    
    if denominator < 1e-8:
        return torch.tensor(0.0, device=pred.device)
    
    return numerator / denominator


def compute_ranking_metrics(pred: torch.Tensor, target: torch.Tensor, 
                            mask: torch.Tensor = None) -> dict:
    """
    Compute various ranking metrics for MEM prediction.
    
    Args:
        pred: (B, E) predicted values
        target: (B, E) target values
        mask: (B, E) boolean mask, only compute on True positions
    
    Returns:
        dict with spearman, pairwise_acc, top_k_acc metrics
    """
    device = pred.device
    B = pred.size(0)
    
    spearman_sum = 0.0
    pearson_sum = 0.0
    pairwise_correct = 0
    pairwise_total = 0
    top10_correct = 0
    top10_total = 0
    
    for b in range(B):
        if mask is not None:
            sample_mask = mask[b]
            p = pred[b][sample_mask]
            t = target[b][sample_mask]
        else:
            p = pred[b]
            t = target[b]
        
        n = p.numel()
        if n < 2:
            continue
        
        # Spearman correlation
        spearman = compute_spearman_correlation(p, t)
        spearman_sum += spearman.item()

        # Pearson correlation (value correlation, not rank)
        pearson = compute_pearson_correlation(p, t)
        pearson_sum += pearson.item()
        
        # Pairwise accuracy (sample pairs for efficiency)
        n_pairs = min(100, n * (n - 1) // 2)
        if n_pairs > 0:
            idx_i = torch.randint(0, n, (n_pairs,), device=device)
            idx_j = torch.randint(0, n, (n_pairs,), device=device)
            valid = idx_i != idx_j
            idx_i, idx_j = idx_i[valid], idx_j[valid]
            
            if idx_i.numel() > 0:
                actual_order = torch.sign(t[idx_i] - t[idx_j])
                pred_order = torch.sign(p[idx_i] - p[idx_j])
                # Count correct (including ties)
                correct = ((actual_order == pred_order) | (actual_order == 0)).sum().item()
                pairwise_correct += correct
                pairwise_total += idx_i.numel()
        
        # Top-10 accuracy
        k = min(10, n)
        if k > 0:
            # Keep everything on-device to avoid GPU->CPU sync overhead.
            # Using topk is faster than full argsort for small k.
            actual_top_k = torch.topk(t, k=k, largest=True).indices  # (k,)
            pred_top_k = torch.topk(p, k=k, largest=True).indices    # (k,)
            # Count intersection size between two index sets (both unique).
            overlap = (pred_top_k.unsqueeze(1) == actual_top_k.unsqueeze(0)).any(dim=1).sum().item()
            top10_correct += overlap
            top10_total += k
    
    return {
        'spearman': spearman_sum / max(B, 1),
        'pearson': pearson_sum / max(B, 1),
        'pairwise_acc': pairwise_correct / max(pairwise_total, 1),
        'top10_acc': top10_correct / max(top10_total, 1),
    }


# ============================================================
# Datasets scanning helpers (copied/minimized from train_edge_prediction_only.py)
# ============================================================

# Region mapping: city name -> coordinate string
REGION_MAPPING = {
    'haikou': '19.940688_110.276704',
    'nanning': '22.823258_108.374618',
    'guangzhou': '23.203150_113.352068',
    'kunming': '24.984335_102.683337',
    'fuzhou': '26.062311_119.304663',
    'guiyang': '26.592264_106.671947',
    'changsha': '28.196750_112.977367',
    'chongqing': '29.558731_106.522964',
    'lasa': '29.657377_91.117333',
    'hangzhou': '30.256330_120.159448',
    'wuhan': '30.596069_114.297691',
    'chengdu': '30.657398_104.065859',
    'shanghai': '31.240186_121.496062',
    'hefei': '31.844155_117.280057',
    'xian': '34.269888_108.947180',
    'zhengzhou': '34.746600_113.625300',
    'lanzhou': '36.085171_103.709368',
    'xining': '36.628353_101.765799',
    'jinan': '36.675109_117.022236',
    'taiyuan': '37.849791_112.548392',
    'shijiazhuang': '38.042805_114.514893',
    'yinchuan': '38.484236_106.226103',
    'tianjin': '39.132612_117.199202',
    'beijing': '39.906357_116.391299',
    'hohhot': '40.801862_111.680011',
    'shenyang': '41.796906_123.410659',
    'urumqi': '43.858585_87.577676',
    'changchun': '43.887200_125.320755',
    'harbin': '45.750000_126.633331',
}

COORD_TO_NAME = {v: k for k, v in REGION_MAPPING.items()}


def get_all_regions_from_dataset(dataset_root):
    """Scan dataset directory to get all available region coordinates."""
    if not os.path.exists(dataset_root):
        return []
    regions = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        if os.path.isdir(item_path) and '_' in item and item.replace('.', '').replace('_', '').replace('-', '').isdigit():
            regions.append(item)
    return sorted(regions)


def get_selected_regions(regions_arg, dataset_root=None):
    """Parse regions argument and return list of region coordinates."""
    if isinstance(regions_arg, list):
        # If already a list, check if it's ['all'] or specific regions
        if len(regions_arg) == 1 and regions_arg[0].lower() == 'all':
            regions_arg = 'all'
        else:
            # Convert city names to coordinates if needed
            result = []
            for r in regions_arg:
                r = r.strip().lower()
                if r in REGION_MAPPING:
                    result.append(REGION_MAPPING[r])
                elif '_' in r:
                    result.append(r)
            return result if result else list(REGION_MAPPING.values())
    
    regions_arg = regions_arg.lower().strip()
    
    if regions_arg == 'all':
        if dataset_root and os.path.exists(dataset_root):
            scanned = get_all_regions_from_dataset(dataset_root)
            if scanned:
                return scanned
        return list(REGION_MAPPING.values())
    
    selected = []
    for region in regions_arg.split(','):
        region = region.strip()
        if region in REGION_MAPPING:
            selected.append(REGION_MAPPING[region])
        elif '_' in region:
            selected.append(region)
    return selected if selected else list(REGION_MAPPING.values())


def build_datasets_with_random_split(dataset_root, regions, split_seed=None, npz_suffix='p20'):
    """Build train and test datasets with random split per city."""
    import random as rnd
    if split_seed is not None:
        rnd.seed(split_seed)

    train_datasets = []
    test_datasets = []

    for region_coord in regions:
        region_path = os.path.join(dataset_root, region_coord)
        region_name = COORD_TO_NAME.get(region_coord, region_coord[:10])

        if not os.path.exists(region_path):
            continue

        subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*_*')))
        valid = []
        for subfolder in subfolders:
            folder_name = os.path.basename(subfolder)
            try:
                folder_idx = int(folder_name.split('_')[0])
            except (ValueError, IndexError):
                continue

            npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_train_*_{npz_suffix}.npz'))
            if not npz_files:
                npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_all_*_{npz_suffix}.npz'))
            basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
            if not npz_files or not basemap_files:
                continue

            satdino_emb_files = glob.glob(os.path.join(subfolder, 'satdino_emb_*.npy'))
            satdino_fmap_files = glob.glob(os.path.join(subfolder, 'satdino_fmap_*.npy'))

            valid.append({
                'subfolder': subfolder,
                'folder_name': folder_name,
                'npz_path': npz_files[0],
                'basemap_path': basemap_files[0],
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'satdino_fmap_path': satdino_fmap_files[0] if satdino_fmap_files else None,
                'region': region_coord,
                'folder_idx': folder_idx,
            })

        if len(valid) < 2:
            # too few, all go to train
            for it in valid:
                parts = it['folder_name'].split('_')
                loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else it['folder_name']
                it['name'] = f'{region_name}_{loc_name}'
                train_datasets.append(it)
            continue

        rnd.shuffle(valid)
        split = max(1, int(0.8 * len(valid)))
        train_part = valid[:split]
        test_part = valid[split:]

        for it in train_part:
            parts = it['folder_name'].split('_')
            loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else it['folder_name']
            it['name'] = f'{region_name}_{loc_name}'
            train_datasets.append(it)

        for it in test_part:
            parts = it['folder_name'].split('_')
            loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else it['folder_name']
            it['name'] = f'{region_name}_{loc_name}'
            test_datasets.append(it)

    return train_datasets, test_datasets


# ============================================================
# Model: Image encoder + Graph encoder + ITC + MEM (+ optional fusion/aux)
# ============================================================

class ALBEFEdgePretrainModel(nn.Module):
    """
    ALBEF-style Edge Pretraining Model (V2)
    
    Key changes from V1:
    - Uses PureImageEncoder (no coords embedding, removes point channel by default)
    - Image projector does NOT receive edge_geom (forces learning from pure visual)
    - Graph encoder runs twice: teacher (full) for ITC, masked for fusion+MEM
    - MEM is computed on fused features (Image + Graph_masked)
    - Edge sampling for MEM: near/far/hard within KNN edges
    """
    def __init__(self, model_params: dict, cfg: dict):
        super().__init__()
        self.model_params = model_params
        self.cfg = cfg

        emb_dim = int(model_params['embedding_dim'])

        # 1) Pure Image encoder (no coords embedding, no point channel by default)
        self.image_encoder = PureImageEncoder(model_params)

        # 2) Graph encoder (edge-as-text branch)
        self.graph_encoder = GraphEdgeEncoder(
            embedding_dim=emb_dim,
            num_layers=int(cfg.get('graph_layers', 3)),
            edge_geom_dim=5,
            edge_sem_dim=1,
            edge_hidden_dim=int(cfg.get('graph_edge_hidden', 128)),
            dropout=float(cfg.get('dropout', 0.1)),
            use_sem_token=True,
        )

        # 3) Edge projectors for ITC
        proj_dim = int(cfg.get('proj_dim', 128))
        self.edge_proj_img = EdgeProjector(embedding_dim=emb_dim, proj_dim=proj_dim, geom_dim=5, hidden_dim=int(cfg.get('proj_hidden', 256)))
        self.edge_proj_graph = EdgeProjector(embedding_dim=emb_dim, proj_dim=proj_dim, geom_dim=5, hidden_dim=int(cfg.get('proj_hidden', 256)))

        # 4) Fusion module (now required for MEM on fused features)
        self.fusion = CrossModalFusion(
            embedding_dim=emb_dim,
            num_layers=int(cfg.get('fusion_layers', 2)),
            num_heads=int(cfg.get('fusion_heads', 8)),
            dropout=float(cfg.get('dropout', 0.1)),
        )

        # 5) MEM head (predict log-detour from FUSED embeddings)
        self.mem_head = MemEdgeHead(
            embedding_dim=emb_dim,
            geom_dim=5,
            hidden_dim=int(cfg.get('mem_hidden', 256)),
            num_bins=int(cfg.get('mem_bins', 16)),
            dropout=float(cfg.get('dropout', 0.1)),
        )

        # Edge sampling parameters for MEM
        self.k_near = int(cfg.get('k_near', 64))
        self.k_far = int(cfg.get('k_far', 32))
        self.k_hard = int(cfg.get('k_hard', 32))
        
        # ITC settings
        self.itc_graph_use_edge_geom = bool(cfg.get('itc_graph_use_edge_geom', True))

    def forward_losses(
        self,
        coords: torch.Tensor,               # (B,N,2)
        xy_img: torch.Tensor,               # (B,C,H,W)
        euclid_dist: torch.Tensor,          # (B,N,N)
        log_detour: torch.Tensor,           # (B,N,N) train-only; can be None in inference
        mem_mask_prob: float = 0.5,
        k_graph: int = 16,
        tau: float = 0.07,
        max_itc_edges: int = 4096,
        bin_min: float = 0.0,
        bin_max: float = 4.0,
        lambda_itc: float = 1.0,
        lambda_mem: float = 1.0,
        use_ddp_gather: bool = False,       # Use all_gather for ITC in DDP mode
    ) -> dict:
        """
        Returns dict with losses and some diagnostics.
        
        Key design:
        - Image encoder: pure image features (no coords embedding)
        - Graph encoder runs twice: teacher (full edge_sem) for ITC, masked for fusion+MEM
        - ITC: Image (no edge_geom) vs Graph Teacher (with edge_geom, optional)
        - MEM: on fused features, only on sampled edges (near/far/hard)
        """
        B, N, _ = coords.shape
        device = coords.device

        # ---------- Build sparse edges (directed KNN) ----------
        knn_idx = build_knn_edges(euclid_dist, k=k_graph, include_self=False)  # (B,N,k)
        src = torch.arange(N, device=device).view(1, N, 1).expand(B, N, k_graph).reshape(B, -1)  # (B,E)
        dst = knn_idx.reshape(B, -1)  # (B,E)
        E = src.size(1)

        # ---------- Edge features ----------
        edge_geom = make_edge_geom_features(coords, src, dst, euclid_dist=euclid_dist)  # (B,E,5)

        if log_detour is None:
            edge_sem_gt = torch.zeros(B, E, 1, device=device)
            detour_on_knn = torch.zeros(B, E, device=device)
        else:
            edge_sem_gt = gather_edge_values(log_detour, src, dst).unsqueeze(-1)  # (B,E,1)
            detour_on_knn = edge_sem_gt.squeeze(-1)  # (B,E)

        # Euclidean distance on KNN edges for sampling
        euclid_on_knn = gather_edge_values(euclid_dist, src, dst)  # (B,E)

        # ---------- MEM mask: mask semantic on subset ----------
        sem_mask = (torch.rand(B, E, device=device) < mem_mask_prob)  # True => semantic masked
        # Ensure at least a few masked edges (avoid empty mem loss)
        if self.training and sem_mask.sum().item() == 0:
            sem_mask[:, :max(1, E // 32)] = True

        # ---------- Pre-sample edges for MEM (BEFORE graph_masked forward) ----------
        # This ensures that any forced masking is applied to sem_mask BEFORE encoder runs
        near_idx, far_idx, hard_idx = sample_edges_for_mem_from_knn(
            euclid_on_knn, detour_on_knn,
            k_near=self.k_near, k_far=self.k_far, k_hard=self.k_hard
        )
        sorted_idx, unique_mask = merge_edge_indices(near_idx, far_idx, hard_idx)
        
        # Check if each sample has at least one masked edge in the sampled set
        # If not, force-mask one edge in sem_mask (so graph encoder will mask it)
        sampled_sem_mask_pre = sem_mask.gather(1, sorted_idx)  # (B, k_total)
        combined_mask_pre = sampled_sem_mask_pre & unique_mask  # Only unique and masked
        sample_has_mask = combined_mask_pre.any(dim=1)  # (B,)
        samples_need_fix = ~sample_has_mask  # (B,) samples with no masked edges
        
        if samples_need_fix.any():
            # For samples needing fix, randomly select one unique sampled edge to force-mask in sem_mask
            B_size, k_total = sorted_idx.shape
            rand_scores = torch.rand(B_size, k_total, device=device)
            rand_scores = rand_scores.masked_fill(~unique_mask, -float('inf'))
            force_mask_pos = rand_scores.argmax(dim=1)  # (B,) position in sorted_idx
            
            # Get the actual edge indices from sorted_idx
            batch_idx = torch.arange(B_size, device=device)[samples_need_fix]
            force_edge_idx = sorted_idx[batch_idx, force_mask_pos[samples_need_fix]]  # actual edge indices
            
            # Force-mask these edges in sem_mask (BEFORE graph encoder runs)
            sem_mask[batch_idx, force_edge_idx] = True

        # ---------- Image nodes (pure image, no coords embedding) ----------
        img_nodes = self.image_encoder(xy_img, coords)  # (B,N,D), coords only for ROI position

        # ---------- Graph Teacher pass (no semantic mask) for ITC ----------
        graph_nodes_teacher = self.graph_encoder(
            coords=coords,
            src=src,
            dst=dst,
            edge_geom=edge_geom,
            edge_sem=edge_sem_gt,
            sem_mask=None,  # Full information
            detach_sem_input=True,
        )  # (B,N,D)

        # ---------- Graph Masked pass for Fusion + MEM ----------
        # Note: sem_mask now includes any force-masked edges from above
        graph_nodes_masked = self.graph_encoder(
            coords=coords,
            src=src,
            dst=dst,
            edge_geom=edge_geom,
            edge_sem=edge_sem_gt,
            sem_mask=sem_mask,  # Masked semantic (including forced masks)
            detach_sem_input=True,
        )  # (B,N,D)

        # ---------- ITC (edge-level) ----------
        # Image projector: NO edge_geom (forces learning from pure visual features)
        z_img = self.edge_proj_img(img_nodes, src, dst, edge_geom=None)  # (B,E,Dp)
        
        # Graph projector: optionally include edge_geom
        if self.itc_graph_use_edge_geom:
            z_graph = self.edge_proj_graph(graph_nodes_teacher, src, dst, edge_geom)
        else:
            z_graph = self.edge_proj_graph(graph_nodes_teacher, src, dst, edge_geom=None)
        
        loss_itc = itc_inbatch_loss_ddp(z_img, z_graph, tau=tau, max_edges=max_itc_edges, use_ddp_gather=use_ddp_gather)

        # ---------- Fusion: Image + Graph_Masked ----------
        fused_nodes = self.fusion(img_nodes, graph_nodes_masked)  # (B,N,D)

        # ---------- MEM: predict masked edges from FUSED features ----------
        # Note: sorted_idx and unique_mask were computed earlier (before graph_masked forward)
        # to ensure forced masking is applied to sem_mask before the encoder runs
        
        # Get MEM predictions on all KNN edges (then select sampled subset)
        mem_pred_all = self.mem_head(fused_nodes, src, dst, edge_geom)
        mem_tgt = edge_sem_gt.squeeze(-1)  # (B,E)

        # Select sampled edges for loss computation
        mem_pred_reg = mem_pred_all["reg"]  # (B,E)
        
        # Compute loss on sampled edges that are also masked
        # Note: sem_mask now includes any force-masked edges, so combined_mask is guaranteed
        # to have at least one True per sample (no semantic leakage)
        sampled_sem_mask = sem_mask.gather(1, sorted_idx)  # (B, k_total)
        combined_mask = sampled_sem_mask & unique_mask  # Only unique and masked
        
        # Gather predictions and targets at sampled positions
        sampled_pred = mem_pred_reg.gather(1, sorted_idx)  # (B, k_total)
        sampled_tgt = mem_tgt.gather(1, sorted_idx)  # (B, k_total)
        sampled_euclid = euclid_on_knn.gather(1, sorted_idx)  # (B, k_total)
        
        # Compute MEM loss only on combined_mask positions
        loss_mem_reg = torch.tensor(0.0, device=device)
        loss_mem_cls = torch.tensor(0.0, device=device)
        loss_mem_rank = torch.tensor(0.0, device=device)
        mem_cls_acc = torch.tensor(0.0, device=device)
        mem_rank_acc = torch.tensor(0.0, device=device)
        
        # Get MEM loss type settings
        use_mem_reg = bool(self.cfg.get('use_mem_reg', True))
        use_mem_cls = bool(self.cfg.get('use_mem_cls', True))
        use_mem_ranking = bool(self.cfg.get('use_mem_ranking', False))
        lambda_mem_cls = float(self.cfg.get('lambda_mem_cls', 0.5))
        lambda_mem_ranking = float(self.cfg.get('lambda_mem_ranking', 1.0))
        ranking_margin = float(self.cfg.get('ranking_margin', 0.1))
        ranking_pairs_per_batch = int(self.cfg.get('ranking_pairs', 256))
        
        if combined_mask.sum() > 0:
            # 1) Regression loss (smooth L1) - optional
            if use_mem_reg:
                loss_mem_reg = F.smooth_l1_loss(
                    sampled_pred[combined_mask], 
                    sampled_tgt[combined_mask], 
                    reduction='mean'
                )
            
            # 2) Classification loss (bins CE) - optional
            num_bins = int(self.cfg.get('mem_bins', 16))
            if use_mem_cls and "bin_logits" in mem_pred_all and mem_pred_all["bin_logits"] is not None and num_bins > 0:
                # Gather bin logits at sampled positions
                bin_logits_all = mem_pred_all["bin_logits"]  # (B, E, num_bins)
                sorted_idx_expanded = sorted_idx.unsqueeze(-1).expand(-1, -1, num_bins)
                sampled_bin_logits = bin_logits_all.gather(1, sorted_idx_expanded)  # (B, k_total, num_bins)
                
                # Get logits and targets for masked edges
                masked_logits = sampled_bin_logits[combined_mask]  # (M, num_bins)
                masked_tgt = sampled_tgt[combined_mask]  # (M,)
                
                # Discretize target into bins
                bin_edges = torch.linspace(bin_min, bin_max, steps=num_bins + 1, device=device)
                bin_idx = torch.bucketize(masked_tgt.clamp(bin_min, bin_max - 1e-6), bin_edges) - 1
                bin_idx = bin_idx.clamp(0, num_bins - 1)
                
                # Cross-entropy loss
                loss_mem_cls = F.cross_entropy(masked_logits, bin_idx, reduction='mean')
                
                # Compute classification accuracy for logging
                pred_bins = masked_logits.argmax(dim=-1)
                mem_cls_acc = (pred_bins == bin_idx).float().mean()
            
            # 3) Edge Ranking loss - optional (pairwise margin ranking)
            # Learn fine-grained relative ordering between ALL pairs, not just extreme pairs
            # IMPORTANT: Sample pairs within each sample (same graph) to avoid cross-graph noise
            if use_mem_ranking:
                # We want to rank by *actual road distance* (d_road), not by detour ratio alone.
                # However, d_road is strongly correlated with Euclidean distance; if we naively rank on
                # all pairs, the model may "cheat" by predicting constant detour and letting Euclid dominate.
                # To mitigate this, we down-weight pairs with very different Euclidean distances so training
                # focuses more on euclid-similar "hard" comparisons.
                rank_use_road_dist = bool(self.cfg.get('mem_rank_use_road_dist', True))
                # exp(clamp(pred_log_detour)) for stability
                pred_log_clamp = float(self.cfg.get('mem_pred_log_clamp', 6.0))
                # Pair weight: exp(-|log(e_i/e_j)|/sigma). Smaller sigma => stronger focus on similar-euclid pairs.
                euclid_sigma = float(self.cfg.get('mem_rank_euclid_sigma', 0.35))
                eps_rank = 1e-6

                # Sample ranking pairs within each sample (not across batch)
                # This avoids noise from different graphs having different detour distributions
                B_size = sampled_pred.size(0)
                pairs_per_sample = max(1, ranking_pairs_per_batch // B_size)
                
                all_pred_i, all_pred_j = [], []
                all_tgt_i, all_tgt_j = [], []
                all_euclid_i, all_euclid_j = [], []
                
                for b in range(B_size):
                    # Get masked edges for this sample
                    sample_mask = combined_mask[b]  # (k_total,)
                    sample_pred_log = sampled_pred[b][sample_mask]  # (M_b,) predicted log-detour
                    sample_tgt_log = sampled_tgt[b][sample_mask]  # (M_b,) target log-detour
                    sample_euclid = sampled_euclid[b][sample_mask]  # (M_b,) euclid distance for these edges
                    M_b = sample_pred_log.size(0)
                    
                    if M_b >= 2:
                        # Random sampling: pick any two different edges
                        num_pairs_b = min(pairs_per_sample, M_b * (M_b - 1) // 2)
                        
                        # Sample random pairs (i, j) where i != j
                        idx_i = torch.randint(0, M_b, (num_pairs_b,), device=device)
                        idx_j = torch.randint(0, M_b, (num_pairs_b,), device=device)
                        
                        # Ensure i != j (resample if equal)
                        equal_mask = idx_i == idx_j
                        while equal_mask.any():
                            idx_j[equal_mask] = torch.randint(0, M_b, (equal_mask.sum(),), device=device)
                            equal_mask = idx_i == idx_j
                        
                        if rank_use_road_dist:
                            # Convert log-detour -> road distance: d_road = exp(log_detour) * d_euclid
                            pred_ratio = torch.exp(sample_pred_log.clamp(-pred_log_clamp, pred_log_clamp))
                            tgt_ratio = torch.exp(sample_tgt_log.clamp(-pred_log_clamp, pred_log_clamp))
                            sample_pred_val = pred_ratio * sample_euclid
                            sample_tgt_val = tgt_ratio * sample_euclid
                        else:
                            # Backward-compatible: rank on log-detour directly
                            sample_pred_val = sample_pred_log
                            sample_tgt_val = sample_tgt_log

                        # Collect predictions/targets + euclid (for weighting) for both edges in each pair
                        all_pred_i.append(sample_pred_val[idx_i])
                        all_pred_j.append(sample_pred_val[idx_j])
                        all_tgt_i.append(sample_tgt_val[idx_i])
                        all_tgt_j.append(sample_tgt_val[idx_j])
                        all_euclid_i.append(sample_euclid[idx_i])
                        all_euclid_j.append(sample_euclid[idx_j])
                
                if len(all_pred_i) > 0:
                    # Concatenate all pairs from all samples
                    pred_i = torch.cat(all_pred_i, dim=0)
                    pred_j = torch.cat(all_pred_j, dim=0)
                    tgt_i = torch.cat(all_tgt_i, dim=0)
                    tgt_j = torch.cat(all_tgt_j, dim=0)
                    e_i = torch.cat(all_euclid_i, dim=0)
                    e_j = torch.cat(all_euclid_j, dim=0)
                    
                    # Target: +1 if tgt_i > tgt_j, -1 if tgt_i < tgt_j
                    target = torch.sign(tgt_i - tgt_j)
                    
                    # Filter out pairs with equal targets (ties)
                    valid_pairs = target != 0
                    if valid_pairs.sum() > 0:
                        target = target[valid_pairs]
                        pred_i_valid = pred_i[valid_pairs]
                        pred_j_valid = pred_j[valid_pairs]
                        e_i_valid = e_i[valid_pairs]
                        e_j_valid = e_j[valid_pairs]
                        
                        if rank_use_road_dist and euclid_sigma > 0:
                            # Weighted margin ranking loss to reduce Euclid-dominated "easy" pairs.
                            # weight = exp(-|log(e_i/e_j)|/sigma)
                            log_e_ratio = (e_i_valid.clamp_min(eps_rank)).log() - (e_j_valid.clamp_min(eps_rank)).log()
                            weights = torch.exp(-log_e_ratio.abs() / euclid_sigma).detach()
                            loss_per_pair = torch.relu(-target * (pred_i_valid - pred_j_valid) + ranking_margin)
                            loss_mem_rank = (loss_per_pair * weights).sum() / (weights.sum() + eps_rank)
                        else:
                            # Margin ranking loss (unweighted)
                            # F.margin_ranking_loss(x1, x2, y) computes: max(0, -y*(x1-x2) + margin)
                            # When y=+1, we want x1 > x2; when y=-1, we want x2 > x1
                            loss_mem_rank = F.margin_ranking_loss(
                                pred_i_valid, pred_j_valid, target,
                                margin=ranking_margin, reduction='mean'
                            )
                        
                        # Compute ranking accuracy (pred order matches target order)
                        pred_order = torch.sign(pred_i_valid - pred_j_valid)
                        correct = (pred_order == target).float()
                        if rank_use_road_dist and euclid_sigma > 0:
                            mem_rank_acc = (correct * weights).sum() / (weights.sum() + eps_rank)
                        else:
                            mem_rank_acc = correct.mean()
            
            # Combined MEM loss
            loss_mem = torch.tensor(0.0, device=device)
            if use_mem_reg:
                loss_mem = loss_mem + loss_mem_reg
            if use_mem_cls:
                loss_mem = loss_mem + lambda_mem_cls * loss_mem_cls
            if use_mem_ranking:
                loss_mem = loss_mem + lambda_mem_ranking * loss_mem_rank
        else:
            loss_mem = torch.tensor(0.0, device=device)

        total = lambda_itc * loss_itc + lambda_mem * loss_mem

        # Compute ranking metrics on masked edges.
        # We primarily care about *road distance* ordering:
        #   d_road = exp(log_detour) * d_euclid
        # For debugging, we also compute the log-detour ordering metrics.
        pred_log_clamp_m = float(self.cfg.get('mem_pred_log_clamp', 6.0))
        pred_ratio_m = torch.exp(sampled_pred.clamp(-pred_log_clamp_m, pred_log_clamp_m))
        tgt_ratio_m = torch.exp(sampled_tgt.clamp(-pred_log_clamp_m, pred_log_clamp_m))
        pred_road_m = pred_ratio_m * sampled_euclid
        tgt_road_m = tgt_ratio_m * sampled_euclid

        ranking_metrics = compute_ranking_metrics(pred_road_m, tgt_road_m, mask=combined_mask)
        ranking_metrics_ratio = compute_ranking_metrics(sampled_pred, sampled_tgt, mask=combined_mask)
        # Baseline: use Euclidean distance alone as prediction for road distance ordering.
        # This answers: did the model learn detour/road semantics beyond geometry?
        ranking_metrics_euclid = compute_ranking_metrics(sampled_euclid, tgt_road_m, mask=combined_mask)

        return {
            "loss_total": total,
            "loss_itc": loss_itc.detach(),
            "loss_mem": loss_mem.detach(),
            "loss_mem_reg": loss_mem_reg.detach(),
            "loss_mem_cls": loss_mem_cls.detach(),
            "loss_mem_rank": loss_mem_rank.detach(),
            "mem_cls_acc": mem_cls_acc.detach(),
            "mem_rank_acc": mem_rank_acc.detach(),
            "mem_spearman": torch.tensor(ranking_metrics['spearman'], device=device),
            "mem_pairwise_acc": torch.tensor(ranking_metrics['pairwise_acc'], device=device),
            "mem_top10_acc": torch.tensor(ranking_metrics['top10_acc'], device=device),
            "mem_spearman_ratio": torch.tensor(ranking_metrics_ratio['spearman'], device=device),
            "mem_pearson": torch.tensor(ranking_metrics['pearson'], device=device),
            "mem_pearson_ratio": torch.tensor(ranking_metrics_ratio['pearson'], device=device),
            "mem_spearman_euclid": torch.tensor(ranking_metrics_euclid['spearman'], device=device),
            "mem_pearson_euclid": torch.tensor(ranking_metrics_euclid['pearson'], device=device),
            "E_edges": torch.tensor(E, device=device),
            "mem_mask_ratio": sem_mask.float().mean().detach(),
            "mem_sampled_edges": torch.tensor(combined_mask.sum().item(), device=device),
        }


# ============================================================
# DDP utilities
# ============================================================

def setup_distributed():
    """Initialize DDP environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        return None, 1, None, False
    
    torch.cuda.set_device(local_rank)
    # Use gloo for more stable multi-GPU training (nccl can have issues on some systems)
    backend = 'gloo' if world_size > 2 else 'nccl'
    try:
        dist.init_process_group(backend=backend, init_method='env://')
    except Exception as e:
        if backend == 'nccl':
            dist.init_process_group(backend='gloo', init_method='env://')
        else:
            raise
    
    return rank, world_size, local_rank, True


def cleanup_distributed():
    """Clean up DDP process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    """Check if current process is the main process."""
    return rank is None or rank == 0


# ============================================================
# Training / Validation
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logger(save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("albef_edge_pretrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%m-%d %H:%M:%S')

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(save_dir, "train.log"))
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def mask_prob_schedule(epoch: int, total_epochs: int, p_start: float, p_end: float, 
                       warmup: int = 0, final_ratio: float = 0.2) -> float:
    """
    MEM mask probability schedule with optional final plateau.
    
    Args:
        epoch: Current epoch (0-indexed)
        total_epochs: Total number of epochs
        p_start: Starting mask probability
        p_end: Ending mask probability (target for geom-only inference)
        warmup: Number of warmup epochs at p_start
        final_ratio: Ratio of final epochs to hold at p_end (default 0.2 = last 20%)
    
    Returns:
        Current mask probability
    """
    if total_epochs <= 1:
        return p_end
    if epoch < warmup:
        return p_start
    
    # Calculate the epoch where we reach p_end and plateau
    effective_epochs = total_epochs - warmup
    ramp_epochs = int(effective_epochs * (1.0 - final_ratio))  # epochs for ramping
    
    epoch_in_ramp = epoch - warmup
    
    # If in final plateau phase, return p_end
    if epoch_in_ramp >= ramp_epochs:
        return p_end
    
    # Linear ramp from p_start to p_end
    t = epoch_in_ramp / max(1, ramp_epochs)
    t = min(max(t, 0.0), 1.0)
    return p_start + (p_end - p_start) * t


@torch.no_grad()
def validate(model, env, data_loader, args, device, logger, is_ddp=False):
    model.eval()
    # Get underlying model for forward_losses (handle DDP wrapper)
    model_fn = model.module if hasattr(model, 'module') else model
    
    total = 0.0
    itc = 0.0
    mem = 0.0
    mem_reg = 0.0
    mem_cls = 0.0
    mem_rank = 0.0
    cls_acc = 0.0
    rank_acc = 0.0
    spearman = 0.0
    pearson = 0.0
    spearman_euclid = 0.0
    pearson_euclid = 0.0
    pairwise_acc = 0.0
    top10_acc = 0.0
    n = 0

    for _ in range(args.val_batches):
        problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
            data_loader.sample_batch(args.batch_size)

        env.load_problems(
            args.batch_size,
            problems=problems,
            distance_matrix=dist_matrix,
            euclid_distance_matrix=euclid_dist,
            basemap_path=basemap_path,
            satdino_emb_path=satdino_emb_path,
            satdino_fmap_path=satdino_fmap_path,
            multimodal_augment=False,
        )
        reset_state, _, _ = env.reset()

        coords = reset_state.problems.to(device)
        xy_img = reset_state.xy_img.to(device)
        dist_mat = env.distance_matrix.to(device)
        
        # Ablation experiments: modify xy_img to test image contribution
        if args.ablate_zero_point_channel:
            # Zero out point channel (channel 0), keep basemap only
            xy_img = xy_img.clone()
            xy_img[:, 0, :, :] = 0.0
        if args.ablate_shuffle_image:
            # Shuffle images within batch (break image-coord correspondence)
            B = xy_img.size(0)
            perm = torch.randperm(B, device=device)
            xy_img = xy_img[perm]
        if args.ablate_random_image:
            # Replace with random noise (same shape and rough range)
            xy_img = torch.rand_like(xy_img)

        eu = env.euclid_distance_matrix
        if eu is None:
            eu = pairwise_euclidean(coords[..., :2])
        else:
            eu = eu.to(device)

        log_detour = compute_log_detour(dist_mat, eu)

        p_mask = args.mem_p_end

        out = model_fn.forward_losses(
            coords=coords,
            xy_img=xy_img,
            euclid_dist=eu,
            log_detour=log_detour,
            mem_mask_prob=p_mask,
            k_graph=args.graph_k,
            tau=args.itc_tau,
            max_itc_edges=args.itc_max_edges,
            bin_min=args.mem_bin_min,
            bin_max=args.mem_bin_max,
            lambda_itc=args.lambda_itc,
            lambda_mem=args.lambda_mem,
            use_ddp_gather=is_ddp,  # Use all_gather for more negatives in DDP
        )

        total += out["loss_total"].item()
        itc += out["loss_itc"].item()
        mem += out["loss_mem"].item()
        mem_reg += out.get("loss_mem_reg", torch.tensor(0.0)).item()
        mem_cls += out.get("loss_mem_cls", torch.tensor(0.0)).item()
        mem_rank += out.get("loss_mem_rank", torch.tensor(0.0)).item()
        cls_acc += out.get("mem_cls_acc", torch.tensor(0.0)).item()
        rank_acc += out.get("mem_rank_acc", torch.tensor(0.0)).item()
        spearman += out.get("mem_spearman", torch.tensor(0.0)).item()
        pearson += out.get("mem_pearson", torch.tensor(0.0)).item()
        spearman_euclid += out.get("mem_spearman_euclid", torch.tensor(0.0)).item()
        pearson_euclid += out.get("mem_pearson_euclid", torch.tensor(0.0)).item()
        pairwise_acc += out.get("mem_pairwise_acc", torch.tensor(0.0)).item()
        top10_acc += out.get("mem_top10_acc", torch.tensor(0.0)).item()
        n += 1

    logger.info(f"[VAL] loss={total/n:.4f} itc={itc/n:.4f} mem={mem/n:.4f} "
                f"(reg={mem_reg/n:.4f} cls={mem_cls/n:.4f}/{cls_acc/n:.1%} rank={mem_rank/n:.4f}/{rank_acc/n:.1%}) "
                f"spearman={spearman/n:.4f} pearson={pearson/n:.4f} "
                f"euclid_s={spearman_euclid/n:.4f} euclid_p={pearson_euclid/n:.4f} "
                f"pairwise={pairwise_acc/n:.1%} top10={top10_acc/n:.1%}")
    return {
        'loss': total / max(n, 1),
        'loss_itc': itc / max(n, 1),
        'loss_mem': mem / max(n, 1),
        'loss_mem_reg': mem_reg / max(n, 1),
        'loss_mem_cls': mem_cls / max(n, 1),
        'loss_mem_rank': mem_rank / max(n, 1),
        'mem_cls_acc': cls_acc / max(n, 1),
        'mem_rank_acc': rank_acc / max(n, 1),
        'mem_spearman': spearman / max(n, 1),
        'mem_pearson': pearson / max(n, 1),
        'mem_spearman_euclid': spearman_euclid / max(n, 1),
        'mem_pearson_euclid': pearson_euclid / max(n, 1),
        'mem_pairwise_acc': pairwise_acc / max(n, 1),
        'mem_top10_acc': top10_acc / max(n, 1),
    }


def train_epoch(model, env, data_loader, optimizer, epoch, args, device, logger, is_ddp=False):
    model.train()
    # Get underlying model for forward_losses (handle DDP wrapper)
    model_fn = model.module if hasattr(model, 'module') else model
    
    total = 0.0
    total_itc = 0.0
    total_mem = 0.0
    total_mem_reg = 0.0
    total_mem_cls = 0.0
    total_mem_rank = 0.0
    total_cls_acc = 0.0
    total_rank_acc = 0.0
    total_spearman = 0.0
    total_pearson = 0.0
    total_spearman_euclid = 0.0
    total_pearson_euclid = 0.0
    total_pairwise_acc = 0.0
    total_top10_acc = 0.0
    n = 0

    p_mask = mask_prob_schedule(epoch, args.epochs, args.mem_p_start, args.mem_p_end, 
                                warmup=args.mem_warmup_epochs, final_ratio=args.mem_final_ratio)

    for batch_idx in range(args.num_batches_per_epoch):
        problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
            data_loader.sample_batch(args.batch_size)

        env.load_problems(
            args.batch_size,
            problems=problems,
            distance_matrix=dist_matrix,
            euclid_distance_matrix=euclid_dist,
            basemap_path=basemap_path,
            satdino_emb_path=satdino_emb_path,
            satdino_fmap_path=satdino_fmap_path,
            multimodal_augment=True,
        )
        reset_state, _, _ = env.reset()

        coords = reset_state.problems.to(device)
        xy_img = reset_state.xy_img.to(device)
        dist_mat = env.distance_matrix.to(device)
        
        # Ablation experiments: modify xy_img to test image contribution
        if args.ablate_zero_point_channel:
            # Zero out point channel (channel 0), keep basemap only
            xy_img = xy_img.clone()
            xy_img[:, 0, :, :] = 0.0
        if args.ablate_shuffle_image:
            # Shuffle images within batch (break image-coord correspondence)
            B = xy_img.size(0)
            perm = torch.randperm(B, device=device)
            xy_img = xy_img[perm]
        if args.ablate_random_image:
            # Replace with random noise (same shape and rough range)
            xy_img = torch.rand_like(xy_img)

        eu = env.euclid_distance_matrix
        if eu is None:
            eu = pairwise_euclidean(coords[..., :2])
        else:
            eu = eu.to(device)

        log_detour = compute_log_detour(dist_mat, eu)

        out = model_fn.forward_losses(
            coords=coords,
            xy_img=xy_img,
            euclid_dist=eu,
            log_detour=log_detour,
            mem_mask_prob=p_mask,
            k_graph=args.graph_k,
            tau=args.itc_tau,
            max_itc_edges=args.itc_max_edges,
            bin_min=args.mem_bin_min,
            bin_max=args.mem_bin_max,
            lambda_itc=args.lambda_itc,
            lambda_mem=args.lambda_mem,
            use_ddp_gather=is_ddp,  # Use all_gather for more negatives in DDP
        )

        loss = out["loss_total"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Gradient clipping (covers all branches)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)

        optimizer.step()

        total += loss.item()
        total_itc += out['loss_itc'].item()
        total_mem += out['loss_mem'].item()
        total_mem_reg += out.get('loss_mem_reg', torch.tensor(0.0)).item()
        total_mem_cls += out.get('loss_mem_cls', torch.tensor(0.0)).item()
        total_mem_rank += out.get('loss_mem_rank', torch.tensor(0.0)).item()
        total_cls_acc += out.get('mem_cls_acc', torch.tensor(0.0)).item()
        total_rank_acc += out.get('mem_rank_acc', torch.tensor(0.0)).item()
        total_spearman += out.get('mem_spearman', torch.tensor(0.0)).item()
        total_pearson += out.get('mem_pearson', torch.tensor(0.0)).item()
        total_spearman_euclid += out.get('mem_spearman_euclid', torch.tensor(0.0)).item()
        total_pearson_euclid += out.get('mem_pearson_euclid', torch.tensor(0.0)).item()
        total_pairwise_acc += out.get('mem_pairwise_acc', torch.tensor(0.0)).item()
        total_top10_acc += out.get('mem_top10_acc', torch.tensor(0.0)).item()
        n += 1

        if batch_idx % 20 == 0:
            mem_reg = out.get('loss_mem_reg', torch.tensor(0.0)).item()
            mem_cls = out.get('loss_mem_cls', torch.tensor(0.0)).item()
            mem_rank = out.get('loss_mem_rank', torch.tensor(0.0)).item()
            cls_acc = out.get('mem_cls_acc', torch.tensor(0.0)).item()
            rank_acc = out.get('mem_rank_acc', torch.tensor(0.0)).item()
            spearman = out.get('mem_spearman', torch.tensor(0.0)).item()
            pearson = out.get('mem_pearson', torch.tensor(0.0)).item()
            spearman_euclid = out.get('mem_spearman_euclid', torch.tensor(0.0)).item()
            pearson_euclid = out.get('mem_pearson_euclid', torch.tensor(0.0)).item()
            logger.info(f"[E{epoch:03d}][{batch_idx:04d}] loss={loss.item():.4f} "
                        f"itc={out['loss_itc'].item():.4f} mem={out['loss_mem'].item():.4f} "
                        f"(reg={mem_reg:.4f} cls={mem_cls:.4f}/{cls_acc:.1%} rank={mem_rank:.4f}/{rank_acc:.1%}) "
                        f"spearman={spearman:.3f} pearson={pearson:.3f} "
                        f"euclid_s={spearman_euclid:.3f} euclid_p={pearson_euclid:.3f} "
                        f"p_mask={p_mask:.2f}")

    return {
        'loss': total / max(n, 1),
        'loss_itc': total_itc / max(n, 1),
        'loss_mem': total_mem / max(n, 1),
        'loss_mem_reg': total_mem_reg / max(n, 1),
        'loss_mem_cls': total_mem_cls / max(n, 1),
        'loss_mem_rank': total_mem_rank / max(n, 1),
        'mem_cls_acc': total_cls_acc / max(n, 1),
        'mem_rank_acc': total_rank_acc / max(n, 1),
        'mem_spearman': total_spearman / max(n, 1),
        'mem_pearson': total_pearson / max(n, 1),
        'mem_spearman_euclid': total_spearman_euclid / max(n, 1),
        'mem_pearson_euclid': total_pearson_euclid / max(n, 1),
        'mem_pairwise_acc': total_pairwise_acc / max(n, 1),
        'mem_top10_acc': total_top10_acc / max(n, 1),
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser("ALBEF-style edge pretraining")

    # Basic
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--save_dir", type=str, default="./runs_albef_edge")

    # Dataset / env
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"], help="Regions to use, e.g., 'all', 'beijing', 'shanghai' or coordinate strings")
    parser.add_argument("--npz_suffix", type=str, default="p20")
    parser.add_argument("--problem_size", type=int, default=20)
    parser.add_argument("--num_objectives", type=int, default=1)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_batches_per_epoch", type=int, default=500)
    parser.add_argument("--val_interval", type=int, default=5)
    parser.add_argument("--val_batches", type=int, default=50)
    parser.add_argument("--clip_grad", type=float, default=1.0)

    # Graph/MEM/ITC
    parser.add_argument("--graph_k", type=int, default=16)
    parser.add_argument("--itc_tau", type=float, default=0.07)
    parser.add_argument("--itc_max_edges", type=int, default=4096)

    parser.add_argument("--mem_p_start", type=float, default=0.2)
    parser.add_argument("--mem_p_end", type=float, default=1.0)  # Target for geom-only inference
    parser.add_argument("--mem_warmup_epochs", type=int, default=5)
    parser.add_argument("--mem_final_ratio", type=float, default=0.2,
                        help="Ratio of final epochs to hold at mem_p_end (e.g., 0.2 = last 20%%)")
    parser.add_argument("--mem_bins", type=int, default=16)
    parser.add_argument("--mem_bin_min", type=float, default=0.0)
    parser.add_argument("--mem_bin_max", type=float, default=4.0)

    parser.add_argument("--lambda_itc", type=float, default=1.0)
    parser.add_argument("--lambda_mem", type=float, default=1.0)
    parser.add_argument("--lambda_aux", type=float, default=0.0)

    # Fusion settings (fusion is always enabled for MEM)
    parser.add_argument("--fusion_layers", type=int, default=2)
    parser.add_argument("--fusion_heads", type=int, default=8)

    # DDP settings
    parser.add_argument("--distributed", type=int, default=0, help="Enable DDP multi-GPU training")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for DDP")
    
    # PureImageEncoder settings
    parser.add_argument("--use_point_channel", action="store_true",
                        help="Include point channel (channel 0) in image. Default: False (removed to prevent coords leakage)")
    parser.add_argument("--img_add_pos_embedding", action="store_true",
                        help="Add position embedding to image tokens. Default: False (prevents coords shortcut in ITC)")
    parser.add_argument("--pure_img_layers", type=int, default=3,
                        help="Number of self-attention layers in PureImageEncoder")
    parser.add_argument("--img_size", type=int, default=256,
                        help="Image resolution for basemap (256 for higher resolution)")
    parser.add_argument("--basemap_roi_k", type=int, default=121,
                        help="ROI window size for basemap sampling (121 for ~47% coverage at 256x256)")
    parser.add_argument("--basemap_roi_pool", type=str, default="mean_max",
                        help="ROI pooling method: mean, max, mean_max (only used when roi_embed=stats)")
    parser.add_argument("--basemap_roi_embed", type=str, default="cnn",
                        help="ROI embedding mode: 'stats' (mean_max pooling, legacy) or 'cnn' (CNN feature extraction)")
    parser.add_argument("--basemap_roi_cnn_hidden", type=int, default=32,
                        help="Hidden channels in ROI CNN (only used when roi_embed=cnn)")
    parser.add_argument("--basemap_roi_cnn_pool_size", type=int, default=4,
                        help="Adaptive pool size in ROI CNN, e.g. 4 means 4x4 (only used when roi_embed=cnn)")
    
    # ITC settings
    parser.add_argument("--itc_graph_use_edge_geom", type=int, default=1,
                        help="Whether Graph projector uses edge_geom in ITC (1=yes, 0=no for ablation)")
    
    # MEM edge sampling settings
    parser.add_argument("--k_near", type=int, default=64,
                        help="Number of near edges to sample for MEM")
    parser.add_argument("--k_far", type=int, default=32,
                        help="Number of far edges to sample for MEM")
    parser.add_argument("--k_hard", type=int, default=32,
                        help="Number of high-detour (hard) edges to sample for MEM")
    
    # MEM loss type settings
    parser.add_argument("--use_mem_reg", type=int, default=1,
                        help="Use regression loss in MEM (1=yes, 0=no)")
    parser.add_argument("--use_mem_cls", type=int, default=1,
                        help="Use bins classification loss in MEM (1=yes, 0=no)")
    parser.add_argument("--lambda_mem_cls", type=float, default=0.5,
                        help="Weight for MEM classification loss relative to regression")
    
    # MEM ranking loss settings (easier to learn relative order than absolute values)
    parser.add_argument("--use_mem_ranking", type=int, default=0,
                        help="Use edge ranking loss in MEM (1=yes, 0=no). Learns relative order instead of absolute values.")
    parser.add_argument("--lambda_mem_ranking", type=float, default=1.0,
                        help="Weight for MEM ranking loss")
    parser.add_argument("--ranking_margin", type=float, default=0.1,
                        help="Margin for ranking loss")
    parser.add_argument("--ranking_pairs", type=int, default=256,
                        help="Number of edge pairs to sample per batch for ranking loss")
    
    # Ablation experiments (legacy, kept for compatibility)
    parser.add_argument("--ablate_zero_point_channel", action="store_true",
                        help="[DEPRECATED] Zero out channel 0 - now use --use_point_channel=False (default)")
    parser.add_argument("--ablate_shuffle_image", action="store_true",
                        help="Shuffle images within batch (break image-coord correspondence) to test if image matters")
    parser.add_argument("--ablate_random_image", action="store_true",
                        help="Replace image with random noise to test if image content matters")
    
    # Script path for saving the training script to result folder
    parser.add_argument('--script_path', type=str, default=None,
                        help='Path to the bash script that launched this training (will be copied to save_dir/src/)')

    args = parser.parse_args()

    if args.debug:
        args.epochs = 3
        args.num_batches_per_epoch = 30
        args.val_batches = 10
        args.batch_size = min(args.batch_size, 16)

    # Setup DDP
    is_ddp = False
    rank = None
    world_size = 1
    local_rank = None
    
    if args.distributed:
        rank, world_size, local_rank, is_ddp = setup_distributed()
        if not is_ddp:
            raise RuntimeError("DDP enabled but environment variables not found. Use torchrun to launch.")
        device = torch.device(f'cuda:{local_rank}')
        set_seed(args.seed + rank)  # Different seed per rank for data diversity
    else:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        set_seed(args.seed)

    # Only main process creates save dir and logger
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, run_name)
    
    if is_main_process(rank):
        logger = setup_logger(save_dir)
        logger.info(f"Save dir: {save_dir}")
        logger.info(f"Device: {device}")
        if is_ddp:
            logger.info(f"DDP enabled: world_size={world_size}")
        # Setup TensorBoard
        tb_dir = os.path.join(save_dir, 'tensorboard')
        tb_writer = SummaryWriter(log_dir=tb_dir)
        logger.info(f"TensorBoard log dir: {tb_dir}")
        
        # Copy all source files to save_dir/src/ for reproducibility
        copy_all_src(save_dir)
        logger.info(f"Copied source files to {os.path.join(save_dir, 'src')}")
        
        # Copy the bash script that launched this training (if provided)
        if args.script_path and os.path.exists(args.script_path):
            src_dir = os.path.join(save_dir, 'src')
            if not os.path.exists(src_dir):
                os.makedirs(src_dir)
            script_name = os.path.basename(args.script_path)
            dst_path = os.path.join(src_dir, script_name)
            shutil.copy(args.script_path, dst_path)
            logger.info(f"Copied training script: {script_name} -> {dst_path}")
        
        # Save command-line arguments
        args_path = os.path.join(save_dir, 'args.txt')
        with open(args_path, 'w') as f:
            for key, value in vars(args).items():
                f.write(f"{key}: {value}\n")
        logger.info(f"Saved arguments to {args_path}")
    else:
        # Create a dummy logger for non-main processes
        logger = logging.getLogger("albef_edge_pretrain_dummy")
        logger.setLevel(logging.WARNING)
        logger.addHandler(logging.NullHandler())
        tb_writer = None

    # Parse regions and build datasets
    regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)
    logger.info(f"Selected regions: {len(regions)} regions")
    
    train_datasets, test_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix=args.npz_suffix
    )
    if len(train_datasets) == 0:
        raise RuntimeError("No training datasets found. Please check dataset_root/regions/npz_suffix.")

    train_loader = MultiDatasetLoader(train_datasets, switch_interval=1)
    val_loader = MultiDatasetLoader(test_datasets if len(test_datasets) > 0 else train_datasets, switch_interval=1)

    logger.info(f"Train datasets: {len(train_datasets)} | Val datasets: {len(test_datasets)}")
    
    # Log ablation experiment status
    ablation_active = args.ablate_zero_point_channel or args.ablate_shuffle_image or args.ablate_random_image
    if ablation_active:
        logger.info("=" * 60)
        logger.info("ABLATION EXPERIMENT ACTIVE:")
        if args.ablate_zero_point_channel:
            logger.info("  - Point channel (channel 0) ZEROED OUT")
            logger.info("    Tests: Does model rely on node positions in image?")
        if args.ablate_shuffle_image:
            logger.info("  - Images SHUFFLED within batch")
            logger.info("    Tests: Does image-coord correspondence matter?")
        if args.ablate_random_image:
            logger.info("  - Images replaced with RANDOM NOISE")
            logger.info("    Tests: Does image content matter at all?")
        logger.info("=" * 60)

    # Env
    env_params = {
        'problem_size': args.problem_size,
        'pomo_size': 1,
        'num_objectives': args.num_objectives,
        'in_channels': 5,             # basemap channels (5 for mask_prob segmentation)
        'img_size': args.img_size,    # image resolution (default 256x256 for high resolution)
        'patch_size': 8,              # patch size for ViT-style encoding
        'use_basemap': True,
        'use_node_basemap': True,     # basemap -> node injection scheme (fast)
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,  # keep modalities clean for ALBEF
        'local_use_point_channel': True,
        'use_edge_bias': False,
        'use_corridor': False,
        'multimodal': True,
        'use_satdino': False,
    }
    env = TSPEnv(**env_params)

    # Model params for PureImageEncoder
    model_params = {
        'problem_size': args.problem_size,
        'embedding_dim': 128,
        'head_num': 8,
        'num_objectives': args.num_objectives,
        
        # Image/patch params (must match env_params)
        'in_channels': 5,
        'img_size': args.img_size,    # default 256x256 for high resolution
        
        # PureImageEncoder settings
        'use_point_channel': args.use_point_channel,  # Default False: remove point channel
        'img_add_pos_embedding': args.img_add_pos_embedding,  # Default False: no coords shortcut
        'basemap_channel_start': 1,  # Point channel is at index 0
        'pure_img_layers': args.pure_img_layers,
        'basemap_roi_k': args.basemap_roi_k,
        'basemap_roi_pool': args.basemap_roi_pool,
        'basemap_roi_embed': args.basemap_roi_embed,  # 'stats' or 'cnn'
        'basemap_roi_cnn_hidden': args.basemap_roi_cnn_hidden,  # CNN hidden channels
        'basemap_roi_cnn_pool_size': args.basemap_roi_cnn_pool_size,  # CNN pool size
        'dropout': 0.1,
    }

    cfg = {
        "graph_layers": 3,
        "graph_edge_hidden": 128,
        "proj_dim": 128,
        "proj_hidden": 256,
        "mem_hidden": 256,
        "mem_bins": args.mem_bins,
        "mem_lambda_reg": 1.0,
        "dropout": 0.1,
        # ITC settings
        "itc_graph_use_edge_geom": bool(args.itc_graph_use_edge_geom),
        # MEM edge sampling
        "k_near": args.k_near,
        "k_far": args.k_far,
        "k_hard": args.k_hard,
        # MEM loss settings
        "use_mem_reg": bool(args.use_mem_reg),
        "use_mem_cls": bool(args.use_mem_cls),
        "lambda_mem_cls": float(args.lambda_mem_cls),
        "use_mem_ranking": bool(args.use_mem_ranking),
        "lambda_mem_ranking": float(args.lambda_mem_ranking),
        "ranking_margin": float(args.ranking_margin),
        "ranking_pairs": int(args.ranking_pairs),
        # Fusion settings (fusion is always enabled)
        "fusion_layers": int(args.fusion_layers),
        "fusion_heads": int(args.fusion_heads),
    }

    model = ALBEFEdgePretrainModel(model_params=model_params, cfg=cfg).to(device)

    # Wrap model with DDP
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    # Get model without DDP wrapper for param count and state_dict
    model_raw = model.module if is_ddp else model
    
    num_params = sum(p.numel() for p in model_raw.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Add experiment to Excel tracking (main process only)
    if is_main_process(rank):
        try:
            experiment_config = {
                # Training basics
                "distributed": args.distributed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "clip_grad": args.clip_grad,
                # Graph structure
                "graph_k": args.graph_k,
                "itc_tau": args.itc_tau,
                # Memory curriculum
                "mem_p_start": args.mem_p_start,
                "mem_p_end": args.mem_p_end,
                "mem_final_ratio": args.mem_final_ratio,
                "mem_warmup_epochs": args.mem_warmup_epochs,
                "mem_bins": args.mem_bins,
                # Loss weights
                "lambda_itc": args.lambda_itc,
                "lambda_mem": args.lambda_mem,
                # Model architecture
                "fusion_layers": args.fusion_layers,
                "fusion_heads": args.fusion_heads,
                "pure_img_layers": args.pure_img_layers,
                # Image processing
                "img_size": args.img_size,
                "basemap_roi_k": args.basemap_roi_k,
                "basemap_roi_embed": args.basemap_roi_embed,
                "basemap_roi_cnn_hidden": args.basemap_roi_cnn_hidden,
                "basemap_roi_cnn_pool_size": args.basemap_roi_cnn_pool_size,
                # Contrastive sampling
                "k_near": args.k_near,
                "k_far": args.k_far,
                "k_hard": args.k_hard,
                # Memory classification/ranking
                "use_mem_reg": args.use_mem_reg,
                "use_mem_cls": args.use_mem_cls,
                "lambda_mem_cls": args.lambda_mem_cls,
                "use_mem_ranking": args.use_mem_ranking,
                "lambda_mem_ranking": args.lambda_mem_ranking,
                "ranking_margin": args.ranking_margin,
                "ranking_pairs": args.ranking_pairs,
                # Dataset
                "dataset_root": args.dataset_root,
                "npz_suffix": args.npz_suffix,
                "problem_size": args.problem_size,
                "regions": ','.join(args.regions) if isinstance(args.regions, list) else args.regions,
                "num_batches_per_epoch": args.num_batches_per_epoch,
                # Validation and saving
                "val_interval": args.val_interval,
                "val_batches": args.val_batches,
                "save_dir": args.save_dir,
            }
            add_experiment(run_name, experiment_config)
            logger.info(f"Added experiment {run_name} to experiment_tracking.xlsx")
        except Exception as e:
            logger.warning(f"Failed to add experiment to Excel: {e}")

    # Train
    best_val = 1e9
    best_val_metrics = {}
    best_epoch = 0
    final_train_metrics = {}
    training_start_time = datetime.now()
    
    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_epoch(model, env, train_loader, optimizer, epoch, args, device, logger, is_ddp=is_ddp)
            final_train_metrics = train_metrics  # Keep track of final training metrics
            logger.info(f"[E{epoch:03d}] train_loss={train_metrics['loss']:.4f} itc={train_metrics['loss_itc']:.4f} mem={train_metrics['loss_mem']:.4f}")
            
            # Log to TensorBoard
            if tb_writer is not None:
                tb_writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
                tb_writer.add_scalar('Train/Loss_ITC', train_metrics['loss_itc'], epoch)
                tb_writer.add_scalar('Train/Loss_MEM', train_metrics['loss_mem'], epoch)
                tb_writer.add_scalar('Train/Loss_MEM_Reg', train_metrics.get('loss_mem_reg', 0), epoch)
                tb_writer.add_scalar('Train/Loss_MEM_Cls', train_metrics.get('loss_mem_cls', 0), epoch)
                tb_writer.add_scalar('Train/Loss_MEM_Rank', train_metrics.get('loss_mem_rank', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Cls_Acc', train_metrics.get('mem_cls_acc', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Rank_Acc', train_metrics.get('mem_rank_acc', 0), epoch)
                # New ranking metrics
                tb_writer.add_scalar('Train/MEM_Spearman', train_metrics.get('mem_spearman', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Pearson', train_metrics.get('mem_pearson', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Spearman_Euclid', train_metrics.get('mem_spearman_euclid', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Pearson_Euclid', train_metrics.get('mem_pearson_euclid', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Pairwise_Acc', train_metrics.get('mem_pairwise_acc', 0), epoch)
                tb_writer.add_scalar('Train/MEM_Top10_Acc', train_metrics.get('mem_top10_acc', 0), epoch)
                tb_writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], epoch)

            if (epoch % args.val_interval) == 0:
                val_metrics = validate(model, env, val_loader, args, device, logger, is_ddp=is_ddp)
                val = val_metrics['loss']
                
                # Log validation to TensorBoard
                if tb_writer is not None:
                    tb_writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
                    tb_writer.add_scalar('Val/Loss_ITC', val_metrics['loss_itc'], epoch)
                    tb_writer.add_scalar('Val/Loss_MEM', val_metrics['loss_mem'], epoch)
                    tb_writer.add_scalar('Val/Loss_MEM_Reg', val_metrics.get('loss_mem_reg', 0), epoch)
                    tb_writer.add_scalar('Val/Loss_MEM_Cls', val_metrics.get('loss_mem_cls', 0), epoch)
                    tb_writer.add_scalar('Val/Loss_MEM_Rank', val_metrics.get('loss_mem_rank', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Cls_Acc', val_metrics.get('mem_cls_acc', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Rank_Acc', val_metrics.get('mem_rank_acc', 0), epoch)
                    # New ranking metrics
                    tb_writer.add_scalar('Val/MEM_Spearman', val_metrics.get('mem_spearman', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Pearson', val_metrics.get('mem_pearson', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Spearman_Euclid', val_metrics.get('mem_spearman_euclid', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Pearson_Euclid', val_metrics.get('mem_pearson_euclid', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Pairwise_Acc', val_metrics.get('mem_pairwise_acc', 0), epoch)
                    tb_writer.add_scalar('Val/MEM_Top10_Acc', val_metrics.get('mem_top10_acc', 0), epoch)
                
                if val < best_val and is_main_process(rank):
                    best_val = val
                    best_epoch = epoch
                    best_val_metrics = val_metrics.copy()  # Save best validation metrics
                    ckpt = {
                        "epoch": epoch,
                        "model": model_raw.state_dict(),
                        "model_params": model_params,
                        "cfg": cfg,
                        "args": vars(args),
                    }
                    torch.save(ckpt, os.path.join(save_dir, "best.pt"))
                    logger.info(f"Saved best checkpoint at epoch {epoch} (val={val:.4f})")

            if epoch % max(10, args.val_interval) == 0 and is_main_process(rank):
                torch.save({"model": model_raw.state_dict(), "epoch": epoch}, os.path.join(save_dir, f"epoch_{epoch:03d}.pt"))

        training_status = "completed"
        logger.info("Done.")
    except KeyboardInterrupt:
        training_status = "interrupted"
        logger.info("Training interrupted by user.")
    except Exception as e:
        training_status = "failed"
        logger.error(f"Training failed: {e}")
        raise
    finally:
        # Calculate training time
        training_end_time = datetime.now()
        training_duration = (training_end_time - training_start_time).total_seconds() / 3600  # hours
        
        # Update experiment metrics in Excel (main process only)
        if is_main_process(rank):
            try:
                performance_metrics = {
                    "best_val_loss": round(best_val, 4) if best_val < 1e9 else "",
                    "best_val_itc_loss": round(best_val_metrics.get('loss_itc', 0), 4) if best_val_metrics else "",
                    "best_val_mem_loss": round(best_val_metrics.get('loss_mem', 0), 4) if best_val_metrics else "",
                    "best_val_mem_rank_acc": round(best_val_metrics.get('mem_rank_acc', 0), 4) if best_val_metrics else "",
                    "best_val_spearman": round(best_val_metrics.get('mem_spearman', 0), 4) if best_val_metrics else "",
                    "best_val_pairwise_acc": round(best_val_metrics.get('mem_pairwise_acc', 0), 4) if best_val_metrics else "",
                    "best_val_top10_acc": round(best_val_metrics.get('mem_top10_acc', 0), 4) if best_val_metrics else "",
                    "best_epoch": best_epoch if best_epoch > 0 else "",
                    "final_train_loss": round(final_train_metrics.get('loss', 0), 4) if final_train_metrics else "",
                    "final_train_mem_rank_acc": round(final_train_metrics.get('mem_rank_acc', 0), 4) if final_train_metrics else "",
                    "final_train_spearman": round(final_train_metrics.get('mem_spearman', 0), 4) if final_train_metrics else "",
                    "training_time_hours": round(training_duration, 2),
                    "status": training_status,
                }
                update_experiment_metrics(run_name, performance_metrics)
                logger.info(f"Updated experiment {run_name} metrics in experiment_tracking.xlsx")
            except Exception as e:
                logger.warning(f"Failed to update experiment metrics in Excel: {e}")
        
        # Close TensorBoard writer
        if tb_writer is not None:
            tb_writer.close()
        if is_ddp:
            cleanup_distributed()


if __name__ == "__main__":
    main()
