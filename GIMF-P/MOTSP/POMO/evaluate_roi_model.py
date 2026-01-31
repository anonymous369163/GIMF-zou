#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation script for ROI patch pretrained model.
Load a trained checkpoint and evaluate it on validation/test data.
"""

import os
import sys
import argparse
import logging
import torch
import numpy as np
from tqdm import tqdm

# Setup path BEFORE importing project modules (same as roi_patch_pretrain.py)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

# Import from local modules
from MOTSPEnv import TSPEnv
from MOTSProblemDef import MultiDatasetLoader
from roi_patch_modules import (
    ROIPatchPretrainModel,
    pairwise_euclidean,
    make_edge_geom_features,
    find_topk_visible_nearest,
    roi_mem_loss,
    # Ranking evaluation metrics (shared with roi_patch_pretrain.py)
    sparse_to_dense,
    fast_spearman_rank_correlation,
    fast_topk_accuracy,
    compute_ranking_metrics_fast,
)
from roi_patch_pretrain import (
    build_datasets_with_random_split,
    get_selected_regions,
    build_visible_edges_for_batch,
    compute_log_detour,
    gather_edge_values,
)


# ============================================================
# Helper Functions
# ============================================================

def setup_logger():
    """Setup basic logger."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    return logging.getLogger(__name__)


def load_checkpoint(checkpoint_path, device):
    """Load model checkpoint."""
    logger = logging.getLogger(__name__)
    logger.info(f"Loading checkpoint from: {checkpoint_path}")
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    if 'args' in ckpt:
        args = argparse.Namespace(**ckpt['args'])
        epoch = ckpt.get('epoch', -1)
    else:
        # Checkpoint without args (e.g., epoch_xxx.pt)
        args = None
        epoch = ckpt.get('epoch', -1)
    
    model_state = ckpt.get('model', ckpt)
    
    logger.info(f"Checkpoint epoch: {epoch}")
    
    return model_state, args, epoch


def evaluate_model(model, env, data_loader, args, device, num_batches=100):
    """Evaluate model on data loader with loss and ranking metrics."""
    logger = logging.getLogger(__name__)
    model.eval()
    
    # Loss tracking
    total_loss = 0.0
    batch_losses = []
    n = 0
    
    # Ranking metrics accumulation
    all_ranking_metrics = []
    
    logger.info(f"Evaluating on {num_batches} batches...")
    
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Evaluation"):
            try:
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
                
                # Precompute Top-K visible nearest nodes
                topk_indices, topk_valid_mask = find_topk_visible_nearest(
                    coords,
                    k=args.topk_visible,
                    roi_size=args.roi_size,
                    img_size=args.img_size,
                )
                
                # Forward pass
                pred = model(xy_img, coords, src, dst, edge_geom, topk_indices, topk_valid_mask)
                
                # Get target log-detour for edges
                target = gather_edge_values(log_detour, src, dst)
                
                # Get edge-level distances (needed for loss and ranking metrics)
                eu_edges = gather_edge_values(eu, src, dst)
                gt_dist_edges = gather_edge_values(dist_mat, src, dst)
                
                # Compute loss with same configuration as training
                # Use getattr with defaults matching roi_mem_loss defaults for backward compatibility
                loss = roi_mem_loss(
                    pred, target, edge_valid,
                    num_bins=args.num_bins,
                    lambda_reg=getattr(args, 'lambda_reg', 1.0),
                    lambda_cls=getattr(args, 'lambda_cls', 1.0),
                    eu_edges=eu_edges,
                    gt_dist_edges=gt_dist_edges,
                    ranking_loss_weight=getattr(args, 'ranking_loss_weight', 0.0),
                    ranking_temperature=getattr(args, 'ranking_temperature', 0.1),
                    pairwise_loss_weight=getattr(args, 'pairwise_loss_weight', 0.0),
                    # Note: pairwise_pairs not computed in eval (would need build_confusing_pairs_vectorized)
                    # This is fine because pairwise_loss_weight=0 means pairwise loss is disabled anyway
                    # If pairwise_loss_weight > 0, the loss will be 0 due to missing pairs
                )
                
                total_loss += loss.item()
                batch_losses.append(loss.item())
                
                # Compute ranking metrics (fast GPU version)
                
                batch_ranking = compute_ranking_metrics_fast(
                    pred["reg"], eu_edges, gt_dist_edges, edge_valid, src, dst,
                    num_nodes=args.problem_size
                )
                all_ranking_metrics.append(batch_ranking)
                
                n += 1
                
            except Exception as e:
                logger.warning(f"Error in batch {batch_idx}: {e}")
                continue
    
    # Aggregate loss metrics
    avg_loss = total_loss / max(n, 1)
    std_loss = np.std(batch_losses) if len(batch_losses) > 0 else 0.0
    
    # Aggregate ranking metrics (average across batches)
    avg_ranking = {}
    if len(all_ranking_metrics) > 0:
        metric_keys = all_ranking_metrics[0].keys()
        for key in metric_keys:
            values = [m[key] for m in all_ranking_metrics if key in m]
            avg_ranking[key] = np.mean(values) if len(values) > 0 else 0.0
    
    # Log results
    logger.info(f"\n{'='*60}")
    logger.info(f"Loss Evaluation Results:")
    logger.info(f"  Number of batches: {n}")
    logger.info(f"  Average loss: {avg_loss:.4f}")
    logger.info(f"  Std loss: {std_loss:.4f}")
    logger.info(f"  Min loss: {min(batch_losses):.4f}")
    logger.info(f"  Max loss: {max(batch_losses):.4f}")
    logger.info(f"{'='*60}")
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Ranking Evaluation Results:")
    logger.info(f"  Spearman (Model vs GT):     {avg_ranking.get('spearman_model', 0):.4f} +/- {avg_ranking.get('spearman_model_std', 0):.4f}")
    logger.info(f"  Spearman (Euclidean vs GT): {avg_ranking.get('spearman_euclidean', 0):.4f} +/- {avg_ranking.get('spearman_euclidean_std', 0):.4f}")
    logger.info(f"  Ranking Improvement:        {avg_ranking.get('ranking_improvement', 0):+.2f}%")
    logger.info(f"  Top-3 Accuracy (Model):     {avg_ranking.get('topk3_model', 0):.2f}%")
    logger.info(f"  Top-3 Accuracy (Euclidean): {avg_ranking.get('topk3_euclidean', 0):.2f}%")
    logger.info(f"  Top-5 Accuracy (Model):     {avg_ranking.get('topk5_model', 0):.2f}%")
    logger.info(f"  Top-5 Accuracy (Euclidean): {avg_ranking.get('topk5_euclidean', 0):.2f}%")
    logger.info(f"  Valid nodes evaluated:      {avg_ranking.get('num_valid_nodes', 0):.0f}")
    logger.info(f"{'='*60}\n")
    
    return {
        # Loss metrics
        'avg_loss': avg_loss,
        'std_loss': std_loss,
        'min_loss': min(batch_losses),
        'max_loss': max(batch_losses),
        'batch_losses': batch_losses,
        'num_batches': n,
        # Ranking metrics
        **avg_ranking,
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate ROI patch pretrained model')
    
    # Checkpoint
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file (e.g., best.pt or epoch_100.pt)')
    
    # Evaluation parameters
    parser.add_argument('--num_batches', type=int, default=100,
                        help='Number of batches to evaluate')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (if None, use value from checkpoint)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device')
    
    # Override checkpoint args if needed
    parser.add_argument('--dataset_root', type=str, default=None,
                        help='Dataset root (override checkpoint args)')
    parser.add_argument('--regions', type=str, nargs='+', default=None,
                        help='Regions to evaluate on (override checkpoint args)')
    
    args = parser.parse_args()
    
    logger = setup_logger()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    model_state, ckpt_args, epoch = load_checkpoint(args.checkpoint, device)
    
    if ckpt_args is None:
        raise ValueError("Checkpoint does not contain args. Please use best.pt which includes full args.")
    
    # Override args if provided
    if args.batch_size is not None:
        ckpt_args.batch_size = args.batch_size
    if args.dataset_root is not None:
        ckpt_args.dataset_root = args.dataset_root
    if args.regions is not None:
        ckpt_args.regions = args.regions
    
    logger.info(f"Model configuration:")
    logger.info(f"  Image size: {ckpt_args.img_size}")
    logger.info(f"  ROI size: {ckpt_args.roi_size}")
    logger.info(f"  Patch size: {ckpt_args.patch_size}")
    logger.info(f"  Embedding dim: {ckpt_args.embedding_dim}")
    logger.info(f"  Num bins: {ckpt_args.num_bins}")
    logger.info(f"  Batch size: {ckpt_args.batch_size}")
    logger.info(f"Loss weights (from checkpoint):")
    logger.info(f"  lambda_reg: {getattr(ckpt_args, 'lambda_reg', 1.0)}")
    logger.info(f"  lambda_cls: {getattr(ckpt_args, 'lambda_cls', 1.0)}")
    logger.info(f"  ranking_loss_weight: {getattr(ckpt_args, 'ranking_loss_weight', 0.0)}")
    logger.info(f"  pairwise_loss_weight: {getattr(ckpt_args, 'pairwise_loss_weight', 0.0)}")
    
    # Build environment (same as roi_patch_pretrain.py)
    env_params = {
        'problem_size': ckpt_args.problem_size,
        'pomo_size': 1,
        'num_objectives': 1,
        'in_channels': ckpt_args.in_channels,
        'img_size': ckpt_args.img_size,
        'patch_size': ckpt_args.patch_size,
        'use_basemap': True,
        'use_node_basemap': True,
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,
        'local_use_point_channel': getattr(ckpt_args, 'use_point_channel', True),
        'use_edge_bias': False,
        'use_corridor': False,
        'multimodal': True,
    }
    
    logger.info(f"Creating environment with params: {env_params}")
    env = TSPEnv(**env_params)
    
    # Build model
    logger.info("Building model...")
    model = ROIPatchPretrainModel(
        # Image parameters
        img_size=ckpt_args.img_size,
        roi_size=getattr(ckpt_args, 'roi_size', 64),
        patch_size=ckpt_args.patch_size,
        in_channels=ckpt_args.in_channels,
        use_point_channel=getattr(ckpt_args, 'use_point_channel', True),
        basemap_channel_start=getattr(ckpt_args, 'basemap_channel_start', 1),
        # Model parameters
        embedding_dim=ckpt_args.embedding_dim,
        num_img_layers=ckpt_args.num_img_layers,
        num_graph_layers=ckpt_args.num_graph_layers,
        num_fusion_layers=ckpt_args.num_fusion_layers,
        num_heads=ckpt_args.num_heads,
        dropout=getattr(ckpt_args, 'dropout', 0.1),
        # Fusion parameters
        topk_visible=ckpt_args.topk_visible,
        # Edge prediction parameters
        num_bins=ckpt_args.num_bins,
    )
    
    # Load state dict
    model.load_state_dict(model_state)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")
    
    # Build datasets
    logger.info(f"Loading datasets from: {ckpt_args.dataset_root}")
    regions = get_selected_regions(ckpt_args.regions, dataset_root=ckpt_args.dataset_root)
    logger.info(f"Selected regions: {len(regions)} regions")
    
    train_datasets, test_datasets = build_datasets_with_random_split(
        ckpt_args.dataset_root, regions, split_seed=ckpt_args.seed,
        npz_suffix=getattr(ckpt_args, 'npz_suffix', '_npz')
    )
    
    if len(test_datasets) == 0:
        logger.warning("No test datasets found. Using train datasets for evaluation.")
        test_datasets = train_datasets
    
    test_loader = MultiDatasetLoader(test_datasets, switch_interval=1)
    logger.info(f"Test datasets: {len(test_datasets)}")
    
    # Evaluate
    results = evaluate_model(model, env, test_loader, ckpt_args, device, num_batches=args.num_batches)
    
    # Save results
    checkpoint_dir = os.path.dirname(args.checkpoint)
    if not checkpoint_dir:
        checkpoint_dir = '.'
    results_file = os.path.join(checkpoint_dir, f'eval_results_epoch{epoch}.txt')
    
    with open(results_file, 'w') as f:
        f.write(f"Evaluation Results for {args.checkpoint}\n")
        f.write(f"{'='*60}\n")
        f.write(f"Checkpoint epoch: {epoch}\n")
        f.write(f"Number of batches: {results['num_batches']}\n")
        f.write(f"\n")
        f.write(f"=== Loss Metrics ===\n")
        f.write(f"Average loss: {results['avg_loss']:.4f}\n")
        f.write(f"Std loss: {results['std_loss']:.4f}\n")
        f.write(f"Min loss: {results['min_loss']:.4f}\n")
        f.write(f"Max loss: {results['max_loss']:.4f}\n")
        f.write(f"\n")
        f.write(f"=== Ranking Metrics ===\n")
        f.write(f"Spearman (Model vs GT):     {results.get('spearman_model', 0):.4f} +/- {results.get('spearman_model_std', 0):.4f}\n")
        f.write(f"Spearman (Euclidean vs GT): {results.get('spearman_euclidean', 0):.4f} +/- {results.get('spearman_euclidean_std', 0):.4f}\n")
        f.write(f"Ranking Improvement:        {results.get('ranking_improvement', 0):+.2f}%\n")
        f.write(f"\n")
        f.write(f"=== Top-K Accuracy ===\n")
        f.write(f"Top-3 Accuracy (Model):     {results.get('topk3_model', 0):.2f}%\n")
        f.write(f"Top-3 Accuracy (Euclidean): {results.get('topk3_euclidean', 0):.2f}%\n")
        f.write(f"Top-3 Improvement:          {results.get('topk3_improvement', 0):+.2f}%\n")
        f.write(f"Top-5 Accuracy (Model):     {results.get('topk5_model', 0):.2f}%\n")
        f.write(f"Top-5 Accuracy (Euclidean): {results.get('topk5_euclidean', 0):.2f}%\n")
        f.write(f"Top-5 Improvement:          {results.get('topk5_improvement', 0):+.2f}%\n")
        f.write(f"\n")
        f.write(f"Valid nodes evaluated: {results.get('num_valid_nodes', 0):.0f}\n")
        f.write(f"{'='*60}\n")
    
    logger.info(f"Results saved to: {results_file}")


if __name__ == "__main__":
    main()
