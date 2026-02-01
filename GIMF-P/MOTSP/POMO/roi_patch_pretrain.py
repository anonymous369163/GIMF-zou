#!/usr/bin/env python3
"""
ROI Patch-based Edge Pretraining

Architecture:
- 128x128 basemap -> 64x64 ROI per node -> 16 patches (4x4 grid of 16x16)
- Each ROI produces 16 image tokens via PatchEmbedding
- Fusion: image tokens attend to K nearest visible graph node embeddings
- Edge prediction (MEM): only within visible node pairs
"""

import argparse
import os
import sys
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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler

# Project imports
from MOTSPEnv import TSPEnv
from MOTSProblemDef import MultiDatasetLoader, MultiDatasetLoaderV2, MixedSizeDatasetLoader
from utils.utils import copy_all_src

# ROI Patch modules
from roi_patch_modules import (
    ROIPatchPretrainModel,
    SimpleSatDINOEdgeModel,
    pairwise_euclidean,
    make_edge_geom_features,
    find_topk_visible_nearest,
    roi_mem_loss,
    compute_ranking_metrics_fast,
    build_confusing_pairs_vectorized,
)

# Utility functions
from utils_pretrain import (
    compute_log_detour,
    set_seed,
    setup_logger,
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_selected_regions,
    build_datasets_with_random_split,
    build_datasets_with_random_split_v2,
    build_visible_edges_for_batch,
    gather_edge_values,
    build_roi_experiment_config,
    build_roi_performance_metrics,
    # Unsupervised consistency loss
    calc_consistency_loss,
)

# Training logger utilities
from training_logger import (
    TrainingLogger,
    ExperimentTracker,
)

# FMoW unsupervised data loader (optional, for increased visual variance)
try:
    from fmow_unsupervised_loader import FMoWUnsupervisedLoader, calc_fmow_consistency_loss
    FMOW_AVAILABLE = True
except ImportError:
    FMOW_AVAILABLE = False


# ============================================================
# Training and Validation
# ============================================================

def validate(model, env, data_loader, args, device, logger, is_ddp=False, val_seed=42, use_amp=False, 
             problem_size=None, val_name="VAL"):
    """
    Validate model on a given data loader.
    
    Args:
        model: The model to validate
        env: TSPEnv environment
        data_loader: MultiDatasetLoader or MultiDatasetLoaderV2
        args: Command line arguments
        device: Device to run on
        logger: Logger instance
        is_ddp: Whether using DDP
        val_seed: Random seed for reproducible validation
        use_amp: Whether to use AMP
        problem_size: Override problem size (for V2 mixed training). If None, uses args.problem_size
        val_name: Name for logging (e.g., "VAL_SEEN_P20", "VAL_UNSEEN_P50")
    """
    model.eval()
    # NOTE: Always use model(...) for forward pass, NOT model.module
    # Using model.module bypasses DDP hooks and breaks gradient synchronization
    
    # Use provided problem_size or default from args
    current_problem_size = problem_size if problem_size is not None else args.problem_size
    
    # Save current random states to restore after validation
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    if torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state_all()
    
    # Save and reset data_loader state for reproducible validation
    # Without this, the dataset selection sequence varies between epochs
    saved_loader_state = {
        'current_dataset_idx': data_loader.current_dataset_idx,
        'batches_since_switch': data_loader.batches_since_switch,
    }
    data_loader.current_dataset_idx = 0
    data_loader.batches_since_switch = 0
    
    # Set fixed seed for reproducible validation
    set_seed(val_seed)
    
    total_loss = 0.0
    n = 0
    all_ranking_metrics = []  # Accumulate ranking metrics across batches
    
    with torch.no_grad(), autocast('cuda', enabled=use_amp):
        for batch_idx in range(args.val_batches):
            problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
                data_loader.sample_batch(args.batch_size)
            
            # Update env.problem_size for mixed size validation
            if env.problem_size != current_problem_size:
                env.problem_size = current_problem_size
            
            # Load problems with optional SatDINO feature map
            env.load_problems(
                args.batch_size,
                problems=problems,
                distance_matrix=dist_matrix,
                euclid_distance_matrix=euclid_dist,
                basemap_path=basemap_path,
                multimodal_augment=False,
                satdino_fmap_path=satdino_fmap_path if (args.use_satdino or args.satdino_only) else None,
            )
            reset_state, _, _ = env.reset()
            
            coords = reset_state.problems.to(device)
            xy_img = reset_state.xy_img.to(device)
            dist_mat = env.distance_matrix.to(device)
            
            # Get SatDINO feature map if enabled (for use_satdino or satdino_only mode)
            # Note: satdino_fmap is loaded as (C, H, W) from .npy file, need to expand to (B, C, H, W)
            satdino_fmap = None
            if (args.use_satdino or args.satdino_only) and reset_state.satdino_fmap is not None:
                fmap = reset_state.satdino_fmap.to(device)  # (C, H, W)
                # Expand to batch size: (C, H, W) -> (1, C, H, W) -> (B, C, H, W)
                satdino_fmap = fmap.unsqueeze(0).expand(args.batch_size, -1, -1, -1)
            
            # Validate channel count on first batch to catch env/model mismatch early (full model only)
            # Skip check when satdino_only=1 since xy_img is not used by the model
            if batch_idx == 0 and args.model_type == "full" and not args.satdino_only:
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
            
            # Forward pass - different signatures for different models
            if args.model_type == "simple":
                # SimpleSatDINOEdgeModel: only needs satdino_fmap, coords, edges, geom
                assert satdino_fmap is not None, "simple model requires satdino_fmap"
                pred = model(satdino_fmap, coords, src, dst, edge_geom)
            else:
                # ROIPatchPretrainModel: needs xy_img, topk_indices, etc.
                # Precompute Top-K visible nearest nodes (avoid redundant computation in model)
                topk_indices, topk_valid_mask = find_topk_visible_nearest(
                    coords,
                    k=args.topk_visible,
                    roi_size=args.roi_size,
                    img_size=args.img_size,
                )
                pred = model(xy_img, coords, src, dst, edge_geom, topk_indices, topk_valid_mask,
                             satdino_fmap=satdino_fmap)
            
            # Get target log-detour for edges
            target = gather_edge_values(log_detour, src, dst)  # (B, E)
            
            # Get edge distances for ranking loss (if enabled)
            eu_edges = gather_edge_values(eu, src, dst)  # (B, E)
            gt_dist_edges = gather_edge_values(dist_mat, src, dst)  # (B, E)
            
            # Build confusing pairs for pairwise metric learning (if enabled)
            pairwise_pairs = None
            if args.pairwise_loss_weight > 0:
                pairwise_pairs = build_confusing_pairs_vectorized(
                    src, eu_edges, gt_dist_edges, edge_valid,
                    eu_epsilon=args.pairwise_epsilon,
                    gt_delta=args.pairwise_delta,
                    easy_ratio=args.pairwise_easy_ratio,
                    easy_gt_delta=args.pairwise_easy_delta,
                )
                # Debug: log number of pairs found (only on first batch)
                if batch_idx == 0:
                    num_pairs = pairwise_pairs.size(0) if pairwise_pairs is not None else 0
                    logger.info(f"[VAL] Pairwise pairs found: {num_pairs} (batch_size={args.batch_size})")
            
            # Compute loss
            loss = roi_mem_loss(
                pred, target, edge_valid, 
                num_bins=args.num_bins,
                lambda_reg=args.lambda_reg,
                lambda_cls=args.lambda_cls,
                eu_edges=eu_edges,
                gt_dist_edges=gt_dist_edges,
                src=src,
                dst=dst,
                num_nodes=current_problem_size,
                ranking_loss_weight=args.ranking_loss_weight,
                ranking_temperature=args.ranking_temperature,
                pairwise_loss_weight=args.pairwise_loss_weight,
                pairwise_pairs=pairwise_pairs,
                pairwise_margin=args.pairwise_margin,
            )
            
            total_loss += loss.item()
            n += 1
            
            # Compute ranking metrics (compare model vs Euclidean baseline)
            ranking = compute_ranking_metrics_fast(
                pred["reg"], eu_edges, gt_dist_edges, edge_valid, src, dst,
                num_nodes=current_problem_size
            )
            all_ranking_metrics.append(ranking)
    
    # Aggregate ranking metrics
    avg_ranking = {}
    if all_ranking_metrics:
        for key in all_ranking_metrics[0].keys():
            avg_ranking[key] = sum(m[key] for m in all_ranking_metrics) / len(all_ranking_metrics)
    
    # Extract key metrics for logging
    spearman_model = avg_ranking.get('spearman_model', 0)
    spearman_eu = avg_ranking.get('spearman_euclidean', 0)
    top5_model = avg_ranking.get('topk5_model', 0)
    top5_eu = avg_ranking.get('topk5_euclidean', 0)
    
    logger.info(f"[{val_name}] loss={total_loss/n:.4f} | "
                f"Spearman: model={spearman_model:.4f} eu={spearman_eu:.4f} | "
                f"Top5: model={top5_model:.1f}% eu={top5_eu:.1f}%")
    
    # Restore random states to not affect training randomness
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(torch_state)
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)
    
    # Restore data_loader state
    data_loader.current_dataset_idx = saved_loader_state['current_dataset_idx']
    data_loader.batches_since_switch = saved_loader_state['batches_since_switch']
    
    return {
        'loss': total_loss / max(n, 1),
        'spearman_model': spearman_model,
        'spearman_euclidean': spearman_eu,
        'topk5_model': top5_model,
        'topk5_euclidean': top5_eu,
    }


def train_epoch(model, env, data_loader, optimizer, epoch, args, device, logger, is_ddp=False, scaler=None,
               use_mixed_sizes=False, fmow_loader=None):
    """
    Train for one epoch.
    
    Args:
        model: The model to train
        env: TSPEnv environment
        data_loader: MultiDatasetLoader, MultiDatasetLoaderV2, or MixedSizeDatasetLoader
        optimizer: Optimizer
        epoch: Current epoch number
        args: Command line arguments
        device: Device to run on
        logger: Logger instance
        is_ddp: Whether using DDP
        scaler: GradScaler for AMP
        use_mixed_sizes: Whether using MixedSizeDatasetLoader (alternates p20/p50)
        fmow_loader: Optional FMoWUnsupervisedLoader for visual variance training
    """
    model.train()
    # NOTE: Always use model(...) for forward pass, NOT model.module
    # Using model.module bypasses DDP hooks and breaks gradient synchronization
    
    # Accumulators for all loss components
    total_loss = 0.0
    total_loss_reg = 0.0
    total_loss_cls = 0.0
    total_loss_rank = 0.0
    total_loss_pairwise = 0.0
    total_loss_cons = 0.0  # Unsupervised consistency loss
    total_loss_fmow = 0.0  # FMoW unsupervised consistency loss
    n = 0
    
    # AMP: use mixed precision if scaler is provided
    use_amp = scaler is not None
    
    for batch_idx in range(args.num_batches_per_epoch):
        # Sample batch - handle both regular and mixed size loaders
        if use_mixed_sizes:
            problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name, current_problem_size = \
                data_loader.sample_batch(args.batch_size)
        else:
            problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
                data_loader.sample_batch(args.batch_size)
            current_problem_size = args.problem_size
        
        # Update env.problem_size for mixed size training
        # This is critical because env uses problem_size for tensor operations
        if env.problem_size != current_problem_size:
            env.problem_size = current_problem_size
        
        # Load problems with optional SatDINO feature map
        env.load_problems(
            args.batch_size,
            problems=problems,
            distance_matrix=dist_matrix,
            euclid_distance_matrix=euclid_dist,
            basemap_path=basemap_path,
            multimodal_augment=True,
            satdino_fmap_path=satdino_fmap_path if (args.use_satdino or args.satdino_only) else None,
        )
        reset_state, _, _ = env.reset()
        
        coords = reset_state.problems.to(device)
        xy_img = reset_state.xy_img.to(device)
        dist_mat = env.distance_matrix.to(device)
        
        # Get SatDINO feature map if enabled (for use_satdino or satdino_only mode)
        # Note: satdino_fmap is loaded as (C, H, W) from .npy file, need to expand to (B, C, H, W)
        satdino_fmap = None
        if (args.use_satdino or args.satdino_only) and reset_state.satdino_fmap is not None:
            fmap = reset_state.satdino_fmap.to(device)  # (C, H, W)
            # Expand to batch size: (C, H, W) -> (1, C, H, W) -> (B, C, H, W)
            satdino_fmap = fmap.unsqueeze(0).expand(args.batch_size, -1, -1, -1)
        
        # Validate channel count on first batch to catch env/model mismatch early (full model only)
        # Skip check when satdino_only=1 since xy_img is not used by the model
        if batch_idx == 0 and args.model_type == "full" and not args.satdino_only:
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
        # Pass satdino_fmap for semantic feature fusion when enabled
        # AMP: wrap forward pass and loss computation in autocast context
        with autocast('cuda', enabled=use_amp):
            # Different forward signatures for different models
            if args.model_type == "simple":
                # SimpleSatDINOEdgeModel: only needs satdino_fmap, coords, edges, geom
                assert satdino_fmap is not None, "simple model requires satdino_fmap"
                pred = model(satdino_fmap, coords, src, dst, edge_geom)
            else:
                # ROIPatchPretrainModel: needs xy_img, topk_indices, etc.
                # Precompute Top-K visible nearest nodes (avoid redundant computation in model)
                topk_indices, topk_valid_mask = find_topk_visible_nearest(
                    coords,
                    k=args.topk_visible,
                    roi_size=args.roi_size,
                    img_size=args.img_size,
                )
                pred = model(xy_img, coords, src, dst, edge_geom, topk_indices, topk_valid_mask,
                             satdino_fmap=satdino_fmap)
            
            # Get target log-detour for edges
            target = gather_edge_values(log_detour, src, dst)  # (B, E)
            
            # Get edge distances for ranking loss (if enabled)
            eu_edges = gather_edge_values(eu, src, dst)  # (B, E)
            gt_dist_edges = gather_edge_values(dist_mat, src, dst)  # (B, E)
            
            # Build confusing pairs for pairwise metric learning (if enabled)
            pairwise_pairs = None
            if args.pairwise_loss_weight > 0:
                pairwise_pairs = build_confusing_pairs_vectorized(
                    src, eu_edges, gt_dist_edges, edge_valid,
                    eu_epsilon=args.pairwise_epsilon,
                    gt_delta=args.pairwise_delta,
                    easy_ratio=args.pairwise_easy_ratio,
                    easy_gt_delta=args.pairwise_easy_delta,
                )
                # Debug: log number of pairs periodically
                if batch_idx == 0:
                    num_pairs = pairwise_pairs.size(0) if pairwise_pairs is not None else 0
                    logger.info(f"[E{epoch:03d}] Pairwise pairs: {num_pairs} (batch_size={args.batch_size})")
            
            # Compute loss with component breakdown
            loss_dict = roi_mem_loss(
                pred, target, edge_valid, 
                num_bins=args.num_bins,
                lambda_reg=args.lambda_reg,
                lambda_cls=args.lambda_cls,
                eu_edges=eu_edges,
                gt_dist_edges=gt_dist_edges,
                src=src,
                dst=dst,
                num_nodes=current_problem_size,
                ranking_loss_weight=args.ranking_loss_weight,
                ranking_temperature=args.ranking_temperature,
                pairwise_loss_weight=args.pairwise_loss_weight,
                pairwise_pairs=pairwise_pairs,
                pairwise_margin=args.pairwise_margin,
                return_components=True,
            )
            
            loss = loss_dict['total']
            
            # =======================================================
            # Feature-level VICReg Consistency Loss
            # =======================================================
            # This loss enforces rotation-invariant visual feature learning using
            # VICReg (Variance-Invariance-Covariance Regularization).
            # 
            # Key improvements over output-level consistency:
            # 1. Works on node_embeddings (pure visual features), NOT final predictions
            # 2. Cannot be "cheated" by geometric shortcuts (euclid_dist is not involved)
            # 3. Uses VICReg regularization to prevent representation collapse
            #
            # VICReg Components:
            # - Invariance: Features should match after geometric transformation
            # - Variance: Each embedding dimension should have high variance
            # - Covariance: Different dimensions should be decorrelated
            loss_cons = torch.tensor(0.0, device=device)
            cons_details = {'inv': 0.0, 'var': 0.0, 'cov': 0.0}
            if args.lambda_cons > 0 and args.model_type == "simple":
                # Only supported for simple model (SimpleSatDINOEdgeModel)
                # which has get_node_embeddings method
                loss_cons, cons_details = calc_consistency_loss(
                    model=model,
                    satdino_fmap=satdino_fmap,
                    coords=coords,
                    lambda_inv=args.vicreg_lambda_inv,
                    lambda_var=args.vicreg_lambda_var,
                    lambda_cov=args.vicreg_lambda_cov,
                    var_threshold=args.vicreg_var_threshold,
                )
                loss = loss + args.lambda_cons * loss_cons
            
            # =======================================================
            # FMoW Feature-level VICReg Consistency Loss
            # =======================================================
            # This loss uses diverse satellite imagery (FMoW dataset) to improve
            # feature generalization with VICReg on unseen image types.
            loss_fmow = torch.tensor(0.0, device=device)
            fmow_details = {'inv': 0.0, 'var': 0.0, 'cov': 0.0}
            if fmow_loader is not None and args.lambda_fmow > 0 and args.model_type == "simple":
                loss_fmow, fmow_details = calc_fmow_consistency_loss(
                    model=model,
                    fmow_loader=fmow_loader,
                    batch_size=args.fmow_batch_size,
                    problem_size=current_problem_size,
                    device=device,
                    lambda_inv=args.vicreg_lambda_inv,
                    lambda_var=args.vicreg_lambda_var,
                    lambda_cov=args.vicreg_lambda_cov,
                    var_threshold=args.vicreg_var_threshold,
                )
                loss = loss + args.lambda_fmow * loss_fmow
            
            # DDP optimization: Add dummy loss to ensure bin_head parameters participate
            # in the computation graph even when lambda_cls=0, allowing find_unused_parameters=False
            if args.lambda_cls == 0.0 and is_ddp:
                model_raw = model.module if hasattr(model, 'module') else model
                # Handle compiled model: _orig_mod contains the actual DDP module
                if hasattr(model_raw, '_orig_mod'):
                    model_raw = model_raw._orig_mod.module if hasattr(model_raw._orig_mod, 'module') else model_raw._orig_mod
                if hasattr(model_raw, 'edge_head') and hasattr(model_raw.edge_head, 'bin_head') and model_raw.edge_head.bin_head is not None:
                    dummy = sum(p.sum() for p in model_raw.edge_head.bin_head.parameters()) * 0.0
                    loss = loss + dummy
        
        # AMP: use scaler for backward pass if enabled
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)
            optimizer.step()
        
        # Accumulate loss components
        total_loss += loss.item()
        total_loss_reg += loss_dict['reg'].item()
        total_loss_cls += loss_dict['cls'].item()
        total_loss_rank += loss_dict['rank'].item()
        total_loss_pairwise += loss_dict['pairwise'].item()
        total_loss_cons += loss_cons.item() if isinstance(loss_cons, torch.Tensor) else loss_cons
        total_loss_fmow += loss_fmow.item() if isinstance(loss_fmow, torch.Tensor) else loss_fmow
        n += 1
        
        if batch_idx % 20 == 0:
            # Show VICReg components for better monitoring
            if args.lambda_cons > 0:
                cons_val = loss_cons.item() if isinstance(loss_cons, torch.Tensor) else loss_cons
                cons_str = f" cons={cons_val:.4f}(inv={cons_details['inv']:.4f},var={cons_details['var']:.4f},cov={cons_details['cov']:.4f})"
            else:
                cons_str = ""
            if fmow_loader is not None and args.lambda_fmow > 0:
                fmow_val = loss_fmow.item() if isinstance(loss_fmow, torch.Tensor) else loss_fmow
                fmow_str = f" fmow={fmow_val:.4f}(inv={fmow_details['inv']:.4f},var={fmow_details['var']:.4f})"
            else:
                fmow_str = ""
            logger.info(f"[E{epoch:03d}][{batch_idx:04d}] loss={loss.item():.4f}{cons_str}{fmow_str}")
    
    return {
        'loss': total_loss / max(n, 1),
        'loss_reg': total_loss_reg / max(n, 1),
        'loss_cls': total_loss_cls / max(n, 1),
        'loss_rank': total_loss_rank / max(n, 1),
        'loss_pairwise': total_loss_pairwise / max(n, 1),
        'loss_cons': total_loss_cons / max(n, 1),
        'loss_fmow': total_loss_fmow / max(n, 1),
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
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V2/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"])
    parser.add_argument("--npz_suffix", type=str, default="p20")
    parser.add_argument("--problem_size", type=int, default=20)
    
    # V2 Dataset with mixed problem sizes and seen/unseen validation
    parser.add_argument("--use_v2_dataset", type=int, default=0,
                        help="Use V2 dataset with mixed problem sizes (0=disabled, 1=enabled)")
    parser.add_argument("--num_unseen_maps", type=int, default=5,
                        help="Number of maps to hold out completely for unseen validation")
    parser.add_argument("--val_samples_per_unseen_map", type=int, default=40,
                        help="Number of validation samples per unseen map")
    parser.add_argument("--val_seen_total", type=int, default=200,
                        help="Total number of samples for seen validation")
    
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
    
    # Loss weights
    parser.add_argument("--lambda_reg", type=float, default=1.0,
                        help="Weight for regression loss (Smooth L1)")
    parser.add_argument("--lambda_cls", type=float, default=1.0,
                        help="Weight for classification loss (Cross Entropy)")
    
    # Ranking loss (ListNet)
    parser.add_argument("--ranking_loss_weight", type=float, default=0.0, 
                        help="Weight for ListNet ranking loss (0 = disabled)")
    parser.add_argument("--ranking_temperature", type=float, default=0.1,
                        help="Temperature for ListNet softmax (smaller = sharper)")
    
    # Pairwise Metric Learning
    parser.add_argument("--pairwise_loss_weight", type=float, default=0.0,
                        help="Weight for Pairwise Margin Ranking Loss (0 = disabled)")
    parser.add_argument("--pairwise_margin", type=float, default=0.1,
                        help="Margin for pairwise ranking loss")
    parser.add_argument("--pairwise_epsilon", type=float, default=0.05,
                        help="Threshold for similar Euclidean distance (hard pairs: |eu_i - eu_j| < epsilon)")
    parser.add_argument("--pairwise_delta", type=float, default=0.2,
                        help="Threshold for different GT distance (hard pairs: |gt_i - gt_j| > delta)")
    parser.add_argument("--pairwise_easy_ratio", type=float, default=0.0,
                        help="Ratio of easy pairs relative to hard pairs (0 = disabled, 0.25 = 25% easy pairs)")
    parser.add_argument("--pairwise_easy_delta", type=float, default=0.3,
                        help="GT difference threshold for easy pairs")
    
    # Feature-level VICReg Consistency Loss (for better generalization to unseen maps)
    parser.add_argument("--lambda_cons", type=float, default=0.0,
                        help="Weight for feature-level VICReg consistency loss (0 = disabled, 0.5-1.0 recommended). "
                             "This loss enforces rotation-invariant visual feature learning using VICReg. "
                             "Works on node_embeddings (pure visual features) to prevent geometric shortcuts. "
                             "Only works with model_type='simple'.")
    
    # VICReg hyperparameters (shared by both consistency losses)
    parser.add_argument("--vicreg_lambda_inv", type=float, default=1.0,
                        help="VICReg invariance loss weight (default: 1.0). "
                             "MSE between original and augmented visual features.")
    parser.add_argument("--vicreg_lambda_var", type=float, default=1.0,
                        help="VICReg variance loss weight (default: 1.0). "
                             "Prevents embedding dimensions from collapsing to constant.")
    parser.add_argument("--vicreg_lambda_cov", type=float, default=0.04,
                        help="VICReg covariance loss weight (default: 0.04). "
                             "Decorrelates embedding dimensions to prevent redundancy.")
    parser.add_argument("--vicreg_var_threshold", type=float, default=1.0,
                        help="Target std threshold for variance loss (default: 1.0). "
                             "Embeddings are typically LayerNorm'd, so 1.0 is reasonable.")
    
    # FMoW Unsupervised Data (for increased visual variance in training)
    parser.add_argument("--fmow_root", type=str, default='',
                        help="Path to FMoW unsupervised data directory (empty = disabled). "
                             "Example: ../../../MMDataset/fmow_unsupervised_5k")
    parser.add_argument("--lambda_fmow", type=float, default=0.0,
                        help="Weight for FMoW unsupervised consistency loss (0 = disabled). "
                             "This loss uses diverse satellite imagery to improve feature generalization.")
    parser.add_argument("--fmow_batch_size", type=int, default=32,
                        help="Batch size for FMoW unsupervised data (default: 32)")
    parser.add_argument("--fmow_cache_memory", type=int, default=0,
                        help="Cache FMoW feature maps in memory (0=disabled, 1=enabled)")
    
    # SatDINO Feature Integration
    parser.add_argument("--use_satdino", type=int, default=0,
                        help="Use SatDINO features for semantic enrichment (0=disabled, 1=enabled)")
    parser.add_argument("--satdino_only", type=int, default=0,
                        help="Use ONLY SatDINO features, ignore basemap (0=disabled, 1=enabled)")
    parser.add_argument("--satdino_dim", type=int, default=384,
                        help="SatDINO feature dimension (384 for vit_small)")
    
    # Model type selection
    parser.add_argument("--model_type", type=str, default="full",
                        choices=["full", "simple"],
                        help="Model type: 'full' for ROIPatchPretrainModel (with graph encoder + fusion), "
                             "'simple' for SimpleSatDINOEdgeModel (ROI self-attention only)")
    parser.add_argument("--num_attn_layers", type=int, default=2,
                        help="Number of self-attention layers for simple model (default: 2)")
    parser.add_argument("--fmap_size", type=int, default=14,
                        help="SatDINO feature map spatial size (default: 14)")
    parser.add_argument("--roi_grid_size", type=int, default=7,
                        help="ROI sampling grid size (default: 7 to match ~7x7 coverage in 14x14 fmap). "
                             "This determines how many points are sampled per ROI dimension.")
    
    # Directional Edge Head (preserves spatial structure via cross-attention)
    parser.add_argument("--use_directional_head", type=int, default=0,
                        help="Use DirectionalEdgeHead instead of mean pooling (0=disabled, 1=enabled). "
                             "DirectionalEdgeHead uses edge direction as query to attend to relevant patches, "
                             "preserving spatial structure information.")
    parser.add_argument("--directional_num_heads", type=int, default=4,
                        help="Number of attention heads for DirectionalEdgeHead (default: 4)")
    
    # Anti-overfitting: Instance Normalization and Feature Dropout
    parser.add_argument("--use_instance_norm", type=int, default=1,
                        help="Apply instance normalization on SatDINO features to remove global style "
                             "(0=disabled, 1=enabled). This helps prevent map fingerprint learning.")
    parser.add_argument("--feature_dropout", type=float, default=0.4,
                        help="Dropout rate for input features (0.0 to disable, 0.3-0.5 recommended). "
                             "High dropout prevents model from relying on fingerprint dimensions.")
    parser.add_argument("--feature_mode", type=str, default='full',
                        choices=['full', 'relative', 'diff_only', 'symmetric'],
                        help="Feature combination mode for DirectionalEdgeHead (default: full). "
                             "'full': [hi, hj, |hi-hj|, geom] - original, may overfit. "
                             "'relative': [hi-hj, hi+hj, geom] - only relative relations, better generalization. "
                             "'diff_only': [|hi-hj|, geom] - simplest, may lose direction info. "
                             "'symmetric': [|hi-hj|, hi+hj, hi*hj, geom] - rich but no absolute values.")
    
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
    
    # Validate model_type requirements
    if args.model_type == "simple":
        # Simple model requires SatDINO features
        if not (args.use_satdino or args.satdino_only):
            # Auto-enable satdino_only for simple model
            args.satdino_only = 1
            print(f"[INFO] Auto-enabled satdino_only=1 for simple model")
    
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
    else:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    
    # Unified seed for model initialization (all ranks same weight init)
    set_seed(args.seed)
    
    # Setup save dir and logger
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, run_name)
    
    # Safety initialization to prevent UnboundLocalError in finally block
    training_logger = None
    experiment_tracker = None
    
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
        # training_logger and experiment_tracker already initialized to None above
    
    # Parse regions and build datasets
    use_v2 = bool(args.use_v2_dataset)
    use_mixed_sizes = use_v2  # V2 dataset implies mixed sizes
    
    # Data loaders - will be set based on dataset version
    train_loader = None
    val_loader = None
    val_loaders_v2 = {}  # For V2: multiple validation loaders
    
    if use_v2:
        # V2 Dataset: mixed problem sizes with seen/unseen validation
        logger.info(f"Using V2 dataset with mixed problem sizes (p20/p50)")
        
        # 1. Get dataset config lists (paths only, no actual data loading yet)
        datasets_v2 = build_datasets_with_random_split_v2(
            dataset_root=args.dataset_root,
            split_seed=args.seed,
            train_ratio=0.8,
            num_unseen_maps=args.num_unseen_maps,
            val_samples_per_unseen_map=args.val_samples_per_unseen_map,
            val_seen_total=args.val_seen_total,
        )
        
        # 2. [DDP Optimization] Data Sharding for training sets
        # Each GPU only loads 1/world_size of the training data
        # This reduces IO contention and memory usage by world_size times
        if is_ddp:
            def shard_list(lst, r, ws):
                """Shard a list across ranks: each rank gets lst[rank::world_size]"""
                if not lst:
                    return []
                return lst[r::ws]
            
            logger.info(f"[DDP Sharding] Rank {rank}/{world_size} - Applying dataset sharding")
            
            # Shard training sets
            if datasets_v2['train_p20']:
                orig_len = len(datasets_v2['train_p20'])
                datasets_v2['train_p20'] = shard_list(datasets_v2['train_p20'], rank, world_size)
                logger.info(f"  Train P20: {orig_len} -> {len(datasets_v2['train_p20'])} datasets")
            
            if datasets_v2['train_p50']:
                orig_len = len(datasets_v2['train_p50'])
                datasets_v2['train_p50'] = shard_list(datasets_v2['train_p50'], rank, world_size)
                logger.info(f"  Train P50: {orig_len} -> {len(datasets_v2['train_p50'])} datasets")
            
            # Validation sets: only load on rank 0
            # Other ranks set to empty to save memory
            if rank != 0:
                datasets_v2['val_seen_p20'] = []
                datasets_v2['val_seen_p50'] = []
                datasets_v2['val_unseen_p20'] = []
                datasets_v2['val_unseen_p50'] = []
                logger.info("  Validation sets: cleared (non-zero rank)")
            else:
                logger.info("  Validation sets: kept full (rank 0)")
        
        # 3. Create loaders (actual NPZ loading happens here)
        train_loader_p20 = MultiDatasetLoaderV2(datasets_v2['train_p20'], switch_interval=1) if datasets_v2['train_p20'] else None
        train_loader_p50 = MultiDatasetLoaderV2(datasets_v2['train_p50'], switch_interval=1) if datasets_v2['train_p50'] else None
        
        # Mixed size training loader
        train_loader = MixedSizeDatasetLoader(train_loader_p20, train_loader_p50)
        
        # Validation loaders (only created on rank 0 in DDP mode)
        if datasets_v2['val_seen_p20']:
            val_loaders_v2['seen_p20'] = MultiDatasetLoaderV2(datasets_v2['val_seen_p20'], switch_interval=1)
        if datasets_v2['val_seen_p50']:
            val_loaders_v2['seen_p50'] = MultiDatasetLoaderV2(datasets_v2['val_seen_p50'], switch_interval=1)
        if datasets_v2['val_unseen_p20']:
            val_loaders_v2['unseen_p20'] = MultiDatasetLoaderV2(datasets_v2['val_unseen_p20'], switch_interval=1)
        if datasets_v2['val_unseen_p50']:
            val_loaders_v2['unseen_p50'] = MultiDatasetLoaderV2(datasets_v2['val_unseen_p50'], switch_interval=1)
        
        if is_main_process(rank):
            logger.info(f"V2 Validation loaders: {list(val_loaders_v2.keys())}")
            logger.info(f"Unseen maps: {datasets_v2['unseen_map_names']}")
        
        # For backward compatibility, use seen_p20 as default val_loader
        val_loader = val_loaders_v2.get('seen_p20', train_loader_p20)
    else:
        # V1 Dataset: single problem size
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
    # Enable use_precomputed_satdino when use_satdino is set, so env loads satdino_fmap
    # When satdino_only=1, we don't need basemap at all (skip loading for efficiency)
    need_basemap = not bool(args.satdino_only)
    
    env_params = {
        'problem_size': args.problem_size,
        'pomo_size': 1,
        'num_objectives': 1,
        'in_channels': args.in_channels if need_basemap else 1,  # Only 1 channel needed for point image when no basemap
        'img_size': args.img_size,
        'patch_size': args.patch_size,
        'use_basemap': need_basemap,
        'use_node_basemap': need_basemap,
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,
        'local_use_point_channel': args.use_point_channel,  # Must match model's use_point_channel
        'use_edge_bias': False,
        'use_corridor': False,
        'multimodal': need_basemap,
        'use_satdino': False,
        # Load satdino_fmap when use_satdino OR satdino_only is enabled
        'use_precomputed_satdino': bool(args.use_satdino or args.satdino_only),
    }
    env = TSPEnv(**env_params)
    
    if args.satdino_only:
        logger.info(f"SatDINO-only mode: using ONLY SatDINO features (dim={args.satdino_dim}), ignoring basemap")
    elif args.use_satdino:
        logger.info(f"SatDINO fusion mode: fusing basemap + SatDINO features (dim={args.satdino_dim})")
    
    # Model selection
    if args.model_type == "simple":
        # Simplified model: ROI self-attention only, no graph encoder/fusion
        head_type = "DirectionalEdgeHead" if args.use_directional_head else "SimpleEdgeHead"
        feature_info = f", feature_mode={args.feature_mode}" if args.use_directional_head else ""
        logger.info(f"Using SimpleSatDINOEdgeModel (ROI self-attention only, {head_type}{feature_info})")
        logger.info(f"Anti-overfitting: instance_norm={args.use_instance_norm}, feature_dropout={args.feature_dropout}")
        logger.info(f"ROI grid size: {args.roi_grid_size}x{args.roi_grid_size} = {args.roi_grid_size**2} patches per node")
        model = SimpleSatDINOEdgeModel(
            satdino_dim=args.satdino_dim,
            fmap_size=args.fmap_size,
            img_size=args.img_size,
            roi_grid_size=args.roi_grid_size,  # 7 to match ~7x7 ROI coverage in 14x14 fmap
            embedding_dim=args.embedding_dim,
            num_attn_layers=args.num_attn_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            geom_dim=5,
            num_bins=args.num_bins,
            # Directional edge head
            use_directional_head=bool(args.use_directional_head),
            directional_num_heads=args.directional_num_heads,
            feature_mode=args.feature_mode,  # Control feature combination for generalization
            # Anti-overfitting
            use_instance_norm=bool(args.use_instance_norm),
            feature_dropout=args.feature_dropout,
        ).to(device)
    else:
        # Full model: ROIPatchPretrainModel with graph encoder + fusion
        head_type = "DirectionalEdgeHead" if args.use_directional_head else "ROIEdgeHead"
        logger.info(f"Using ROIPatchPretrainModel (full architecture, {head_type})")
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
            # SatDINO feature integration
            use_satdino=bool(args.use_satdino),
            satdino_dim=args.satdino_dim,
            satdino_only=bool(args.satdino_only),
            # Directional edge head
            use_directional_head=bool(args.use_directional_head),
            directional_num_heads=args.directional_num_heads,
        ).to(device)
    
    if is_ddp:
        # find_unused_parameters=False for better performance
        # Dummy loss in train_epoch ensures bin_head always participates in computation graph
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)
        # Set rank-specific seed AFTER model init for data loading diversity
        set_seed(args.seed + rank)
    
    # Get model_raw reference BEFORE torch.compile for checkpoint saving
    model_raw = model.module if is_ddp else model
    num_params = sum(p.numel() for p in model_raw.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")
    
    # PyTorch Compile: JIT compilation for faster training (PyTorch 2.0+)
    # mode="reduce-overhead" is optimized for training with dynamic shapes
    # Note: First epoch will be slower due to compilation overhead
    # DISABLED: torch.compile may cause SIGSEGV with DDP + dist.barrier()
    # Uncomment to enable: model = torch.compile(model, mode="reduce-overhead")
    # logger.info("PyTorch compile enabled (mode=reduce-overhead)")
    logger.info("PyTorch compile DISABLED (DDP compatibility)")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # AMP: Initialize GradScaler for mixed precision training
    scaler = GradScaler('cuda')
    logger.info("Mixed precision training (AMP) enabled with GradScaler")
    
    # Add experiment to Excel (with automatic parameter extraction from bash script)
    if is_main_process(rank) and experiment_tracker is not None:
        experiment_config = build_roi_experiment_config(args, use_all_args=True)
        script_path = getattr(args, 'script_path', None)
        experiment_tracker.add_experiment(experiment_config, script_path=script_path)
    
    # FMoW Unsupervised Data Loader (optional, for visual variance training)
    fmow_loader = None
    if args.fmow_root and args.lambda_fmow > 0:
        if not FMOW_AVAILABLE:
            logger.warning("FMoW loader requested but fmow_unsupervised_loader.py not found. Disabling FMoW.")
        elif not os.path.exists(args.fmow_root):
            logger.warning(f"FMoW root not found: {args.fmow_root}. Disabling FMoW.")
        else:
            fmow_loader = FMoWUnsupervisedLoader(
                fmow_root=args.fmow_root,
                device=device,
                cache_in_memory=bool(args.fmow_cache_memory),
                seed=args.seed,
            )
            fmow_stats = fmow_loader.get_stats()
            logger.info(f"FMoW Unsupervised: {fmow_stats['total_files']} images, {fmow_stats['num_categories']} categories")
            logger.info(f"FMoW lambda={args.lambda_fmow}, batch_size={args.fmow_batch_size}")
    
    # Training loop
    best_val = 1e9
    best_val_metrics = {}
    best_epoch = 0
    final_train_metrics = {}
    training_start_time = datetime.now()
    
    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_epoch(model, env, train_loader, optimizer, epoch, args, device, logger, is_ddp, 
                                       scaler=scaler, use_mixed_sizes=use_mixed_sizes, fmow_loader=fmow_loader)
            final_train_metrics = train_metrics
            logger.info(f"[E{epoch:03d}] train_loss={train_metrics['loss']:.4f}")
            
            # Log to TensorBoard
            if training_logger is not None:
                training_logger.log_train_metrics(train_metrics, epoch)
                training_logger.log_learning_rate(optimizer.param_groups[0]['lr'], epoch)
            
            if epoch % args.val_interval == 0:
                # [DDP Optimization] Validation only on rank 0
                # Other ranks wait at the barrier below
                if is_main_process(rank):
                    if use_v2 and val_loaders_v2:
                        # V2: Validate on all validation sets separately
                        # Results are recorded to TensorBoard as:
                        #   - Val/seen_p20/Loss, Val/seen_p20/Spearman_Model, ...
                        #   - Val/seen_p50/Loss, Val/seen_p50/Spearman_Model, ...
                        #   - Val/unseen_p20/Loss, Val/unseen_p20/Spearman_Model, ...
                        #   - Val/unseen_p50/Loss, Val/unseen_p50/Spearman_Model, ...
                        all_val_losses = []
                        all_val_metrics = {}
                        
                        for val_name, val_ldr in val_loaders_v2.items():
                            # Determine problem_size from val_name
                            if 'p20' in val_name:
                                ps = 20
                            elif 'p50' in val_name:
                                ps = 50
                            else:
                                ps = args.problem_size
                            
                            val_metrics_item = validate(
                                model, env, val_ldr, args, device, logger, is_ddp=False,  # Set is_ddp=False since only rank 0 validates
                                use_amp=True, problem_size=ps, val_name=f"VAL_{val_name.upper()}"
                            )
                            
                            # Store metrics with val_name prefix
                            all_val_metrics[val_name] = val_metrics_item
                            
                            # Log to TensorBoard with specific prefix (e.g., "Val/seen_p20")
                            if training_logger is not None:
                                training_logger.log_val_metrics(val_metrics_item, epoch, prefix=f"Val/{val_name}")
                            
                            all_val_losses.append(val_metrics_item['loss'])
                        
                        # Use average of all validation losses as the primary metric
                        val = sum(all_val_losses) / len(all_val_losses) if all_val_losses else float('inf')
                        val_metrics = {'loss': val, 'avg_all_val_loss': val}
                        
                        # Also log the average loss
                        if training_logger is not None:
                            training_logger.log_val_metrics({'loss': val}, epoch, prefix="Val/avg")
                    else:
                        # V1: Single validation set
                        val_metrics = validate(model, env, val_loader, args, device, logger, is_ddp=False, use_amp=True)
                        val = val_metrics['loss']
                        
                        if training_logger is not None:
                            training_logger.log_val_metrics(val_metrics, epoch)
                    
                    # Save best checkpoint (only rank 0)
                    if val < best_val:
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
                
                # DDP Barrier: Ensure all ranks sync after validation
                # Prevents non-zero ranks from racing ahead while rank 0 validates
                if is_ddp:
                    dist.barrier()
            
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
