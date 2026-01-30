#!/usr/bin/env python3
"""
ROI Patch-based Edge Pretraining

Architecture:
- 128x128 basemap -> 64x64 ROI per node -> 16 patches (4x4 grid of 16x16)
- Each ROI produces 16 image tokens via PatchEmbedding
- Fusion: image tokens attend to K nearest visible graph node embeddings
- Edge prediction (MEM): only within visible node pairs

Key differences from ALBEF pretraining:
- Uses ROI patches instead of global image encoding
- Local fusion with visibility constraints
- Edge prediction restricted to visible node pairs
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

# Project imports
from MOTSPEnv import TSPEnv
from MOTSProblemDef import MultiDatasetLoader
from utils.utils import copy_all_src

# ROI Patch modules
from roi_patch_modules import (
    ROIPatchPretrainModel,
    pairwise_euclidean,
    make_edge_geom_features,
    find_visible_nodes_in_roi,
    roi_mem_loss,
)

# Training logger utilities
from training_logger import (
    TrainingLogger,
    ExperimentTracker,
    build_experiment_config,
    build_performance_metrics,
)


# ============================================================
# Helper functions
# ============================================================

def compute_log_detour(dist_mat: torch.Tensor, euclid_dist: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dist_mat = dist_mat.clamp_min(eps)
    euclid_dist = euclid_dist.clamp_min(eps)
    ratio = dist_mat / euclid_dist
    return torch.log(ratio.clamp_min(1.0))  # log-detour >= 0


def compute_spearman_correlation(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute Spearman rank correlation coefficient."""
    if pred.numel() < 2:
        return torch.tensor(0.0, device=pred.device)
    
    def to_rank(x):
        return torch.argsort(torch.argsort(x)).float()
    
    pred_rank = to_rank(pred)
    target_rank = to_rank(target)
    
    pred_centered = pred_rank - pred_rank.mean()
    target_centered = target_rank - target_rank.mean()
    
    numerator = (pred_centered * target_centered).sum()
    denominator = torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum())
    
    if denominator < 1e-8:
        return torch.tensor(0.0, device=pred.device)
    
    return numerator / denominator


def compute_ranking_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None) -> dict:
    """Compute ranking metrics for MEM prediction."""
    device = pred.device
    B = pred.size(0)
    
    spearman_sum = 0.0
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
        
        spearman = compute_spearman_correlation(p, t)
        spearman_sum += spearman.item()
        
        # Pairwise accuracy
        n_pairs = min(100, n * (n - 1) // 2)
        if n_pairs > 0:
            idx_i = torch.randint(0, n, (n_pairs,), device=device)
            idx_j = torch.randint(0, n, (n_pairs,), device=device)
            valid = idx_i != idx_j
            idx_i, idx_j = idx_i[valid], idx_j[valid]
            
            if idx_i.numel() > 0:
                actual_order = torch.sign(t[idx_i] - t[idx_j])
                pred_order = torch.sign(p[idx_i] - p[idx_j])
                correct = ((actual_order == pred_order) | (actual_order == 0)).sum().item()
                pairwise_correct += correct
                pairwise_total += idx_i.numel()
        
        # Top-10 accuracy
        k = min(10, n)
        if k > 0:
            actual_top_k = torch.topk(t, k=k, largest=True).indices
            pred_top_k = torch.topk(p, k=k, largest=True).indices
            overlap = (pred_top_k.unsqueeze(1) == actual_top_k.unsqueeze(0)).any(dim=1).sum().item()
            top10_correct += overlap
            top10_total += k
    
    return {
        'spearman': spearman_sum / max(B, 1),
        'pairwise_acc': pairwise_correct / max(pairwise_total, 1),
        'top10_acc': top10_correct / max(top10_total, 1),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(save_dir):
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "train.log")
    
    logger = logging.getLogger("roi_patch_pretrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# ============================================================
# DDP Utilities
# ============================================================

def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' not in os.environ or 'WORLD_SIZE' not in os.environ:
        return None, 1, None, False
    
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    
    dist.init_process_group(backend='nccl', init_method='env://')
    torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank, True


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    """Check if this is the main process."""
    return rank is None or rank == 0


# ============================================================
# Dataset helpers
# ============================================================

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
        if len(regions_arg) == 1 and regions_arg[0].lower() == 'all':
            regions_arg = 'all'
        else:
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
# Build visible edges for training
# ============================================================

def build_visible_edges_for_batch(
    coords: torch.Tensor,
    euclid_dist: torch.Tensor,
    roi_size: int = 64,
    img_size: int = 128,
    max_edges_per_sample: int = 100,
) -> tuple:
    """
    Build edges only between visible node pairs for MEM training.
    
    Args:
        coords: (B, N, 2) node coordinates
        euclid_dist: (B, N, N) Euclidean distance matrix
        roi_size: ROI window size
        img_size: full image size
        max_edges_per_sample: max edges to sample per sample
        
    Returns:
        src: (B, E) source indices
        dst: (B, E) destination indices
        edge_valid: (B, E) valid mask
    """
    B, N, _ = coords.shape
    device = coords.device
    
    # Get visibility mask
    visible_mask = find_visible_nodes_in_roi(coords, roi_size, img_size)  # (B, N, N)
    
    # Remove self-loops
    eye = torch.eye(N, dtype=torch.bool, device=device)
    visible_mask = visible_mask & ~eye.unsqueeze(0)
    
    # For each sample, sample edges from visible pairs
    # Use stratified sampling: mix near and far edges within visible set
    src_list = []
    dst_list = []
    
    for b in range(B):
        vis_b = visible_mask[b]  # (N, N)
        eu_b = euclid_dist[b]  # (N, N)
        
        # Get all visible edges
        vis_src, vis_dst = torch.where(vis_b)
        num_vis = vis_src.size(0)
        
        if num_vis == 0:
            # No visible edges, use self-loops as placeholder
            src_list.append(torch.zeros(max_edges_per_sample, dtype=torch.long, device=device))
            dst_list.append(torch.zeros(max_edges_per_sample, dtype=torch.long, device=device))
            continue
        
        if num_vis <= max_edges_per_sample:
            # Use all visible edges with padding
            pad_size = max_edges_per_sample - num_vis
            src_b = torch.cat([vis_src, torch.zeros(pad_size, dtype=torch.long, device=device)])
            dst_b = torch.cat([vis_dst, torch.zeros(pad_size, dtype=torch.long, device=device)])
        else:
            # Sample edges stratified by distance
            vis_eu = eu_b[vis_src, vis_dst]  # distances of visible edges
            
            # Sort by distance
            sorted_idx = torch.argsort(vis_eu)
            
            # Sample: 50% near, 50% far (within visible set)
            k_near = max_edges_per_sample // 2
            k_far = max_edges_per_sample - k_near
            
            near_idx = sorted_idx[:k_near]
            far_idx = sorted_idx[-k_far:]
            sampled_idx = torch.cat([near_idx, far_idx])
            
            src_b = vis_src[sampled_idx]
            dst_b = vis_dst[sampled_idx]
        
        src_list.append(src_b)
        dst_list.append(dst_b)
    
    src = torch.stack(src_list)  # (B, E)
    dst = torch.stack(dst_list)  # (B, E)
    
    # Compute valid mask
    edge_valid = torch.ones(B, max_edges_per_sample, dtype=torch.bool, device=device)
    for b in range(B):
        vis_b = visible_mask[b]
        num_vis = vis_b.sum().item()
        if num_vis < max_edges_per_sample:
            edge_valid[b, num_vis:] = False
    
    return src, dst, edge_valid


def gather_edge_values(mat: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Gather mat[b, i, j] for edges (i=src, j=dst)."""
    B, E = src.shape
    b_idx = torch.arange(B, device=mat.device).unsqueeze(1).expand(B, E)
    return mat[b_idx, src, dst]


# ============================================================
# Training and Validation
# ============================================================

def validate(model, env, data_loader, args, device, logger, is_ddp=False):
    model.eval()
    # NOTE: Always use model(...) for forward pass, NOT model.module
    # Using model.module bypasses DDP hooks and breaks gradient synchronization
    
    total_loss = 0.0
    total_spearman = 0.0
    total_pairwise = 0.0
    total_top10 = 0.0
    n = 0
    
    with torch.no_grad():
        for batch_idx in range(args.val_batches):
            problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
                data_loader.sample_batch(args.batch_size)
            
            env.load_problems(
                args.batch_size,
                problems=problems,
                distance_matrix=dist_matrix,
                euclid_distance_matrix=euclid_dist,
                basemap_path=basemap_path,
                multimodal_augment=False,
            )
            reset_state, _, _ = env.reset()
            
            coords = reset_state.problems.to(device)
            xy_img = reset_state.xy_img.to(device)
            dist_mat = env.distance_matrix.to(device)
            
            # Validate channel count on first batch to catch env/model mismatch early
            if batch_idx == 0:
                assert xy_img.shape[1] == args.in_channels, \
                    f"xy_img channels ({xy_img.shape[1]}) != args.in_channels ({args.in_channels}). " \
                    f"Check env_params['in_channels'] and args.use_point_channel consistency."
            
            eu = env.euclid_distance_matrix
            if eu is None:
                eu = pairwise_euclidean(coords[..., :2])
            else:
                eu = eu.to(device)
            
            log_detour = compute_log_detour(dist_mat, eu)
            
            # Build visible edges
            src, dst, edge_valid = build_visible_edges_for_batch(
                coords, eu,
                roi_size=args.roi_size,
                img_size=args.img_size,
                max_edges_per_sample=args.max_edges_per_sample,
            )
            
            # Edge geometry features
            edge_geom = make_edge_geom_features(coords, src, dst, eu)
            
            # Forward pass - use model() not model.module() for proper DDP
            pred = model(xy_img, coords, src, dst, edge_geom)
            
            # Get target log-detour for edges
            target = gather_edge_values(log_detour, src, dst)  # (B, E)
            
            # Compute loss
            loss = roi_mem_loss(pred, target, edge_valid, num_bins=args.num_bins)
            
            # Compute ranking metrics
            metrics = compute_ranking_metrics(pred['reg'], target, edge_valid)
            
            total_loss += loss.item()
            total_spearman += metrics['spearman']
            total_pairwise += metrics['pairwise_acc']
            total_top10 += metrics['top10_acc']
            n += 1
    
    logger.info(f"[VAL] loss={total_loss/n:.4f} spearman={total_spearman/n:.4f} "
                f"pairwise={total_pairwise/n:.1%} top10={total_top10/n:.1%}")
    
    return {
        'loss': total_loss / max(n, 1),
        'loss_mem': total_loss / max(n, 1),
        'mem_spearman': total_spearman / max(n, 1),
        'mem_pairwise_acc': total_pairwise / max(n, 1),
        'mem_top10_acc': total_top10 / max(n, 1),
    }


def train_epoch(model, env, data_loader, optimizer, epoch, args, device, logger, is_ddp=False):
    model.train()
    # NOTE: Always use model(...) for forward pass, NOT model.module
    # Using model.module bypasses DDP hooks and breaks gradient synchronization
    
    total_loss = 0.0
    total_spearman = 0.0
    total_pairwise = 0.0
    total_top10 = 0.0
    n = 0
    
    for batch_idx in range(args.num_batches_per_epoch):
        problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
            data_loader.sample_batch(args.batch_size)
        
        env.load_problems(
            args.batch_size,
            problems=problems,
            distance_matrix=dist_matrix,
            euclid_distance_matrix=euclid_dist,
            basemap_path=basemap_path,
            multimodal_augment=True,
        )
        reset_state, _, _ = env.reset()
        
        coords = reset_state.problems.to(device)
        xy_img = reset_state.xy_img.to(device)
        dist_mat = env.distance_matrix.to(device)
        
        # Validate channel count on first batch to catch env/model mismatch early
        if batch_idx == 0:
            assert xy_img.shape[1] == args.in_channels, \
                f"xy_img channels ({xy_img.shape[1]}) != args.in_channels ({args.in_channels}). " \
                f"Check env_params['in_channels'] and args.use_point_channel consistency."
        
        eu = env.euclid_distance_matrix
        if eu is None:
            eu = pairwise_euclidean(coords[..., :2])
        else:
            eu = eu.to(device)
        
        log_detour = compute_log_detour(dist_mat, eu)
        
        # Build visible edges
        src, dst, edge_valid = build_visible_edges_for_batch(
            coords, eu,
            roi_size=args.roi_size,
            img_size=args.img_size,
            max_edges_per_sample=args.max_edges_per_sample,
        )
        
        # Edge geometry features
        edge_geom = make_edge_geom_features(coords, src, dst, eu)
        
        # Forward pass - use model() not model.module() for proper DDP gradient sync
        pred = model(xy_img, coords, src, dst, edge_geom)
        
        # Get target log-detour for edges
        target = gather_edge_values(log_detour, src, dst)  # (B, E)
        
        # Compute loss
        loss = roi_mem_loss(pred, target, edge_valid, num_bins=args.num_bins)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)
        optimizer.step()
        
        # Compute ranking metrics
        with torch.no_grad():
            metrics = compute_ranking_metrics(pred['reg'], target, edge_valid)
        
        total_loss += loss.item()
        total_spearman += metrics['spearman']
        total_pairwise += metrics['pairwise_acc']
        total_top10 += metrics['top10_acc']
        n += 1
        
        if batch_idx % 20 == 0:
            logger.info(f"[E{epoch:03d}][{batch_idx:04d}] loss={loss.item():.4f} "
                        f"spearman={metrics['spearman']:.3f} "
                        f"pairwise={metrics['pairwise_acc']:.1%} "
                        f"top10={metrics['top10_acc']:.1%}")
    
    return {
        'loss': total_loss / max(n, 1),
        'loss_mem': total_loss / max(n, 1),
        'mem_spearman': total_spearman / max(n, 1),
        'mem_pairwise_acc': total_pairwise / max(n, 1),
        'mem_top10_acc': total_top10 / max(n, 1),
    }


# ============================================================
# Build experiment config for Excel tracking
# ============================================================

def build_roi_experiment_config(args) -> dict:
    """Build experiment configuration for ROI-based pretraining."""
    return {
        # Training basics
        "distributed": getattr(args, 'distributed', False),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "clip_grad": getattr(args, 'clip_grad', 1.0),
        # Image/ROI parameters
        "img_size": args.img_size,
        "roi_size": args.roi_size,
        "patch_size": args.patch_size,
        # Model architecture
        "embedding_dim": args.embedding_dim,
        "num_img_layers": args.num_img_layers,
        "num_graph_layers": args.num_graph_layers,
        "num_fusion_layers": args.num_fusion_layers,
        "num_heads": args.num_heads,
        "topk_visible": args.topk_visible,
        # Edge prediction
        "num_bins": args.num_bins,
        "max_edges_per_sample": args.max_edges_per_sample,
        # Dataset
        "dataset_root": args.dataset_root,
        "npz_suffix": getattr(args, 'npz_suffix', '_npz'),
        "problem_size": args.problem_size,
        "regions": ','.join(args.regions) if isinstance(args.regions, list) else args.regions,
        "num_batches_per_epoch": getattr(args, 'num_batches_per_epoch', 200),
        # Validation
        "val_interval": args.val_interval,
        "val_batches": getattr(args, 'val_batches', 50),
        "save_dir": args.save_dir,
    }


def build_roi_performance_metrics(
    best_val: float,
    best_val_metrics: dict,
    final_train_metrics: dict,
    best_epoch: int,
    training_duration: float,
    training_status: str
) -> dict:
    """Build performance metrics for ROI-based pretraining."""
    return {
        "best_val_loss": round(best_val, 4) if best_val < 1e9 else "",
        "best_val_spearman": round(best_val_metrics.get('mem_spearman', 0), 4) if best_val_metrics else "",
        "best_val_pairwise_acc": round(best_val_metrics.get('mem_pairwise_acc', 0), 4) if best_val_metrics else "",
        "best_val_top10_acc": round(best_val_metrics.get('mem_top10_acc', 0), 4) if best_val_metrics else "",
        "best_epoch": best_epoch if best_epoch > 0 else "",
        "final_train_loss": round(final_train_metrics.get('loss', 0), 4) if final_train_metrics else "",
        "final_train_spearman": round(final_train_metrics.get('mem_spearman', 0), 4) if final_train_metrics else "",
        "training_time_hours": round(training_duration, 2),
        "status": training_status,
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser("ROI Patch-based Edge Pretraining")
    
    # Basic
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--save_dir", type=str, default="./runs_roi_patch")
    
    # Dataset
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"])
    parser.add_argument("--npz_suffix", type=str, default="p20")
    parser.add_argument("--problem_size", type=int, default=20)
    
    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_batches_per_epoch", type=int, default=500)
    parser.add_argument("--val_interval", type=int, default=5)
    parser.add_argument("--val_batches", type=int, default=50)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    
    # Image/ROI parameters
    parser.add_argument("--img_size", type=int, default=128, help="Full image size")
    parser.add_argument("--roi_size", type=int, default=64, help="ROI window size per node")
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size for embedding")
    parser.add_argument("--in_channels", type=int, default=2, help="Input channels (2: point + basemap)")
    parser.add_argument("--use_point_channel", action="store_true", default=True, help="Include point channel (channel 0)")
    
    # Model architecture
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--num_img_layers", type=int, default=3)
    parser.add_argument("--num_graph_layers", type=int, default=3)
    parser.add_argument("--num_fusion_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--topk_visible", type=int, default=20, help="Max visible nodes for fusion")
    
    # Edge prediction
    parser.add_argument("--num_bins", type=int, default=16, help="Number of bins for classification")
    parser.add_argument("--max_edges_per_sample", type=int, default=100, help="Max edges to sample per sample")
    
    # DDP
    parser.add_argument("--distributed", type=int, default=0)
    parser.add_argument("--local_rank", type=int, default=-1)
    
    # Script path for saving
    parser.add_argument('--script_path', type=str, default=None)
    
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
            raise RuntimeError("DDP enabled but environment variables not found.")
        device = torch.device(f'cuda:{local_rank}')
        set_seed(args.seed + rank)
    else:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        set_seed(args.seed)
    
    # Setup save dir and logger
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, run_name)
    
    if is_main_process(rank):
        logger = setup_logger(save_dir)
        logger.info(f"Save dir: {save_dir}")
        logger.info(f"Device: {device}")
        
        # Setup training logger
        tb_dir = os.path.join(save_dir, 'tensorboard')
        training_logger = TrainingLogger(tb_dir=tb_dir, run_name=run_name, logger=logger)
        experiment_tracker = ExperimentTracker(run_name=run_name, logger=logger)
        
        # Copy source files
        copy_all_src(save_dir)
        logger.info(f"Copied source files to {os.path.join(save_dir, 'src')}")
        
        # Copy launch script if provided
        if args.script_path and os.path.exists(args.script_path):
            src_dir = os.path.join(save_dir, 'src')
            os.makedirs(src_dir, exist_ok=True)
            shutil.copy(args.script_path, os.path.join(src_dir, os.path.basename(args.script_path)))
        
        # Save args
        with open(os.path.join(save_dir, 'args.txt'), 'w') as f:
            for key, value in vars(args).items():
                f.write(f"{key}: {value}\n")
    else:
        logger = logging.getLogger("roi_patch_pretrain_dummy")
        logger.setLevel(logging.WARNING)
        logger.addHandler(logging.NullHandler())
        training_logger = None
        experiment_tracker = None
    
    # Parse regions and build datasets
    regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)
    logger.info(f"Selected regions: {len(regions)} regions")
    
    train_datasets, test_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix=args.npz_suffix
    )
    if len(train_datasets) == 0:
        raise RuntimeError("No training datasets found.")
    
    train_loader = MultiDatasetLoader(train_datasets, switch_interval=1)
    val_loader = MultiDatasetLoader(test_datasets if len(test_datasets) > 0 else train_datasets, switch_interval=1)
    
    logger.info(f"Train datasets: {len(train_datasets)} | Val datasets: {len(test_datasets)}")
    
    # Environment
    env_params = {
        'problem_size': args.problem_size,
        'pomo_size': 1,
        'num_objectives': 1,
        'in_channels': args.in_channels,
        'img_size': args.img_size,
        'patch_size': args.patch_size,
        'use_basemap': True,
        'use_node_basemap': True,
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,
        'local_use_point_channel': args.use_point_channel,  # Must match model's use_point_channel
        'use_edge_bias': False,
        'use_corridor': False,
        'multimodal': True,
        'use_satdino': False,
    }
    env = TSPEnv(**env_params)
    
    # Model
    model = ROIPatchPretrainModel(
        img_size=args.img_size,
        roi_size=args.roi_size,
        patch_size=args.patch_size,
        in_channels=args.in_channels,
        use_point_channel=args.use_point_channel,
        basemap_channel_start=1,
        embedding_dim=args.embedding_dim,
        num_img_layers=args.num_img_layers,
        num_graph_layers=args.num_graph_layers,
        num_fusion_layers=args.num_fusion_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        topk_visible=args.topk_visible,
        geom_dim=5,
        num_bins=args.num_bins,
    ).to(device)
    
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    model_raw = model.module if is_ddp else model
    num_params = sum(p.numel() for p in model_raw.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Add experiment to Excel
    if is_main_process(rank) and experiment_tracker is not None:
        experiment_config = build_roi_experiment_config(args)
        experiment_tracker.add_experiment(experiment_config)
    
    # Training loop
    best_val = 1e9
    best_val_metrics = {}
    best_epoch = 0
    final_train_metrics = {}
    training_start_time = datetime.now()
    
    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_epoch(model, env, train_loader, optimizer, epoch, args, device, logger, is_ddp)
            final_train_metrics = train_metrics
            logger.info(f"[E{epoch:03d}] train_loss={train_metrics['loss']:.4f} "
                        f"spearman={train_metrics['mem_spearman']:.4f}")
            
            # Log to TensorBoard
            if training_logger is not None:
                training_logger.log_train_metrics(train_metrics, epoch)
                training_logger.log_learning_rate(optimizer.param_groups[0]['lr'], epoch)
            
            if epoch % args.val_interval == 0:
                val_metrics = validate(model, env, val_loader, args, device, logger, is_ddp)
                val = val_metrics['loss']
                
                if training_logger is not None:
                    training_logger.log_val_metrics(val_metrics, epoch)
                
                if val < best_val and is_main_process(rank):
                    best_val = val
                    best_epoch = epoch
                    best_val_metrics = val_metrics.copy()
                    ckpt = {
                        "epoch": epoch,
                        "model": model_raw.state_dict(),
                        "args": vars(args),
                    }
                    torch.save(ckpt, os.path.join(save_dir, "best.pt"))
                    logger.info(f"Saved best checkpoint at epoch {epoch} (val={val:.4f})")
            
            if epoch % max(10, args.val_interval) == 0 and is_main_process(rank):
                torch.save({"model": model_raw.state_dict(), "epoch": epoch}, 
                           os.path.join(save_dir, f"epoch_{epoch:03d}.pt"))
        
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
        training_end_time = datetime.now()
        training_duration = (training_end_time - training_start_time).total_seconds() / 3600
        
        if is_main_process(rank) and experiment_tracker is not None:
            performance_metrics = build_roi_performance_metrics(
                best_val=best_val,
                best_val_metrics=best_val_metrics,
                final_train_metrics=final_train_metrics,
                best_epoch=best_epoch,
                training_duration=training_duration,
                training_status=training_status
            )
            experiment_tracker.update_metrics(performance_metrics)
        
        if training_logger is not None:
            training_logger.close()
        
        if is_ddp:
            cleanup_distributed()


if __name__ == "__main__":
    main()
