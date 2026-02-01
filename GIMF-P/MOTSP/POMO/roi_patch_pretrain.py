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
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler

# Project imports
from MOTSPEnv import TSPEnv
from MOTSProblemDef import MultiDatasetLoader, MultiDatasetLoaderV2, MixedSizeDatasetLoader
from utils.utils import copy_all_src

# Cost-map only model
from simple_pairwise_model import SatDinoCostMapModel

# Utility functions
from utils_pretrain import (
    set_seed,
    setup_logger,
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_selected_regions,
    build_datasets_with_random_split,
    build_datasets_with_random_split_v2,
    build_roi_experiment_config,
    build_roi_performance_metrics,
    # Unsupervised consistency loss (VICReg)
    calc_edge_consistency_loss,  # edge-level (compare-style models)
)

# Training logger utilities
from training_logger import (
    TrainingLogger,
    ExperimentTracker,
)

# FMoW unsupervised data loader (optional, for increased visual variance)
try:
    from fmow_unsupervised_loader import FMoWUnsupervisedLoader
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
    total_seg_loss = 0.0
    n = 0
    # Cost-map supervision only
    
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
            
            if getattr(args, "lambda_seg", 0.0) <= 0:
                raise RuntimeError("Cost-map only training requires lambda_seg>0.")
            if xy_img is None or xy_img.size(1) < 2:
                raise RuntimeError("lambda_seg>0 requires env to provide basemap in xy_img[:,1]. "
                                   "Set env_params use_basemap=True and in_channels=2.")
            assert satdino_fmap is not None, "cost-map training requires satdino_fmap (use --satdino_only 1)"

            basemap = xy_img[:, 1:2].float()  # (B,1,128,128) in [0,1]
            out = model(satdino_fmap)
            seg_logits = out.get('seg_logits', None)
            if seg_logits is None:
                raise RuntimeError("Model did not return seg_logits.")

            # Supervise at the planning resolution (default: img_size=128)
            if tuple(seg_logits.shape[-2:]) != tuple(basemap.shape[-2:]):
                gt = F.interpolate(basemap, size=seg_logits.shape[-2:], mode='area')
            else:
                gt = basemap
            gt_cost = 1.0 - gt
            seg_loss = F.binary_cross_entropy_with_logits(seg_logits, gt_cost)
            loss = args.lambda_seg * seg_loss
            
            total_loss += loss.item()
            total_seg_loss += seg_loss.item() if isinstance(seg_loss, torch.Tensor) else float(seg_loss)
            n += 1
    
    if n > 0:
        logger.info(f"[{val_name}] loss={total_loss/n:.4f} | seg_loss={total_seg_loss/n:.4f}")
    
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
        'seg_loss': total_seg_loss / max(n, 1),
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
    
    # Accumulators (keep legacy keys for TrainingLogger compatibility)
    total_loss = 0.0
    total_loss_cons = 0.0  # Unsupervised consistency loss
    total_loss_fmow = 0.0  # FMoW unsupervised consistency loss
    total_loss_seg = 0.0   # Auxiliary segmentation loss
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
        xy_img = reset_state.xy_img.to(device) if reset_state.xy_img is not None else None
        dist_mat = env.distance_matrix.to(device)
        
        # Get SatDINO feature map if enabled (for use_satdino or satdino_only mode)
        # Note: satdino_fmap is loaded as (C, H, W) from .npy file, need to expand to (B, C, H, W)
        satdino_fmap = None
        if (args.use_satdino or args.satdino_only) and reset_state.satdino_fmap is not None:
            fmap = reset_state.satdino_fmap.to(device)  # (C, H, W)
            # Expand to batch size: (C, H, W) -> (1, C, H, W) -> (B, C, H, W)
            satdino_fmap = fmap.unsqueeze(0).expand(args.batch_size, -1, -1, -1)
        
        # AMP: wrap forward pass and loss computation in autocast context
        with autocast('cuda', enabled=use_amp):
            if getattr(args, "lambda_seg", 0.0) <= 0:
                raise RuntimeError("Cost-map only training requires lambda_seg>0.")
            if xy_img is None or xy_img.size(1) < 2:
                raise RuntimeError("lambda_seg>0 requires env to provide basemap in xy_img[:,1]. "
                                   "Set env_params use_basemap=True and in_channels=2.")
            assert satdino_fmap is not None, "cost-map training requires satdino_fmap (use --satdino_only 1)"

            basemap = xy_img[:, 1:2].float()  # (B,1,128,128) in [0,1]
            out = model(satdino_fmap)
            seg_logits = out.get('seg_logits', None)
            if seg_logits is None:
                raise RuntimeError("Model did not return seg_logits.")
            if tuple(seg_logits.shape[-2:]) != tuple(basemap.shape[-2:]):
                gt = F.interpolate(basemap, size=seg_logits.shape[-2:], mode='area')
            else:
                gt = basemap
            gt_cost = 1.0 - gt
            loss_seg = F.binary_cross_entropy_with_logits(seg_logits, gt_cost)
            loss = args.lambda_seg * loss_seg
            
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
            if args.lambda_cons > 0:
                raise RuntimeError("Cost-map only training does not support edge-level VICReg (lambda_cons). Set --lambda_cons 0.")
            
            # =======================================================
            # FMoW Feature-level VICReg Consistency Loss
            # =======================================================
            # This loss uses diverse satellite imagery (FMoW dataset) to improve
            # feature generalization with VICReg on unseen image types.
            loss_fmow = torch.tensor(0.0, device=device)
            fmow_details = {'inv': 0.0, 'var': 0.0, 'cov': 0.0}
            if fmow_loader is not None and args.lambda_fmow > 0:
                raise RuntimeError("Cost-map only training does not support FMoW edge consistency (lambda_fmow). Set --lambda_fmow 0.")
        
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
        total_loss_cons += loss_cons.item() if isinstance(loss_cons, torch.Tensor) else loss_cons
        total_loss_fmow += loss_fmow.item() if isinstance(loss_fmow, torch.Tensor) else loss_fmow
        total_loss_seg += loss_seg.item() if isinstance(loss_seg, torch.Tensor) else loss_seg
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
        'loss_reg': 0.0,
        'loss_cls': 0.0,
        'loss_rank': total_loss / max(n, 1),
        'loss_pairwise': 0.0,
        'loss_cons': total_loss_cons / max(n, 1),
        'loss_fmow': total_loss_fmow / max(n, 1),
        'seg_loss': total_loss_seg / max(n, 1),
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
    # Kept for TSPEnv image tensor construction (even when satdino_only=1)
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size for env image tokenization")
    parser.add_argument("--max_edges_per_sample", type=int, default=300, help="Max edges to sample per sample")

    # Model (compare)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use_instance_norm", type=int, default=1, help="Instance norm on SatDINO fmap (0/1)")
    parser.add_argument("--pairwise_num_pairs", type=int, default=50,
                        help="Number of edge pairs to sample per batch element")
    parser.add_argument("--pairwise_epsilon", type=float, default=0.05,
                        help="Threshold for similar Euclidean distance (|eu_i - eu_j| < epsilon)")
    parser.add_argument("--min_detour_diff", type=float, default=0.05,
                        help="Minimum |log_detour_i - log_detour_j| for a valid pair")

    # Auxiliary dense supervision (cost map; supervised at planning resolution)
    parser.add_argument("--lambda_seg", type=float, default=0.0,
                        help="Weight for auxiliary cost-map BCE loss (0 = disabled). "
                             "GT comes from basemap channel (prefer roadnet_*.png, fallback mask_prob_*.tif).")
    
    # Feature-level VICReg Consistency Loss (for better generalization to unseen maps)
    parser.add_argument("--lambda_cons", type=float, default=0.0,
                        help="Weight for feature-level VICReg consistency loss (0 = disabled, 0.5-1.0 recommended). "
                             "This loss enforces rotation-invariant visual feature learning using VICReg. "
                             "Works on pure visual embeddings to prevent geometric shortcuts. "
                             "For model_type='simple' it uses node_embeddings; for model_type='compare' it uses "
                             "edge/path embeddings (edge-level VICReg).")
    
    # VICReg hyperparameters (shared by both consistency losses)
    parser.add_argument("--vicreg_lambda_inv", type=float, default=1.0,
                        help="VICReg invariance loss weight (default: 1.0). "
                             "MSE between original and augmented visual features.")
    parser.add_argument("--vicreg_lambda_var", type=float, default=1.0,
                        help="VICReg variance loss weight (default: 1.0). "
                             "Prevents embedding dimensions from collapsing to constant.")
    parser.add_argument("--vicreg_lambda_cov", type=float, default=0.1,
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
    
    # SatDINO Feature Integration (compare uses SatDINO fmap only)
    # Keep --use_satdino for backward compatibility (compare will auto-enable satdino_only anyway).
    parser.add_argument("--use_satdino", type=int, default=0,
                        help="(Deprecated) kept for compatibility; compare pretraining uses satdino_fmap only")
    parser.add_argument("--satdino_only", type=int, default=0,
                        help="Use ONLY SatDINO features, ignore basemap (0=disabled, 1=enabled)")
    parser.add_argument("--satdino_dim", type=int, default=384,
                        help="SatDINO feature dimension (384 for vit_small)")
    parser.add_argument("--fmap_size", type=int, default=14,
                        help="SatDINO feature map spatial size (default: 14)")
    
    # Model type (locked to compare)
    parser.add_argument("--model_type", type=str, default="compare",
                        choices=["compare"],
                        help="Only 'compare' is supported in this cleaned script")
    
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
    
    # Compare pretraining requires satdino_only
    if not args.satdino_only:
        args.satdino_only = 1
        print("[INFO] Auto-enabled satdino_only=1 for compare pretraining")
    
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
    # Basemap is needed only for auxiliary supervision (lambda_seg>0).
    # When satdino_only=1, we can skip basemap unless lambda_seg is enabled.
    need_basemap = (not bool(args.satdino_only)) or (getattr(args, "lambda_seg", 0.0) > 0)

    env_params = {
        'problem_size': args.problem_size,
        'pomo_size': 1,
        'num_objectives': 1,
        'in_channels': 2 if need_basemap else 1,  # channel0 points, channel1 basemap when enabled
        'img_size': args.img_size,
        'patch_size': args.patch_size,
        'use_basemap': need_basemap,
        'use_node_basemap': need_basemap,
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,
        'local_use_point_channel': True,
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
    
    # Model: cost-map only
    logger.info("Using SatDinoCostMapModel (Cost-map only)")
    model = SatDinoCostMapModel(
        satdino_dim=args.satdino_dim,
        use_instance_norm=bool(args.use_instance_norm),
        seg_out_size=args.img_size,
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
