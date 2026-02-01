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
from roi_patch_modules import pairwise_euclidean
from simple_pairwise_model import SimplePairwiseCompareModel, simple_pairwise_loss
from utils_pretrain import (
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
    """Evaluate compare model on data loader (loss + pairwise accuracy)."""
    logger = logging.getLogger(__name__)
    model.eval()
    
    # Loss tracking
    total_loss = 0.0
    batch_losses = []
    n = 0
    compare_total_pairs = 0
    compare_total_correct = 0.0
    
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
                    satdino_fmap_path=satdino_fmap_path if getattr(args, 'satdino_only', 0) else None,
                )
                reset_state, _, _ = env.reset()
                
                coords = reset_state.problems.to(device)
                dist_mat = env.distance_matrix.to(device)
                
                # SatDINO fmap (required for compare)
                satdino_fmap = None
                if getattr(args, 'satdino_only', 0) and reset_state.satdino_fmap is not None:
                    fmap = reset_state.satdino_fmap.to(device)  # (C, H, W)
                    satdino_fmap = fmap.unsqueeze(0).expand(args.batch_size, -1, -1, -1)
                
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
                
                # Get target log-detour for edges
                target = gather_edge_values(log_detour, src, dst)
                
                # Get edge-level distances (needed for sampling)
                eu_edges = gather_edge_values(eu, src, dst)
                
                assert satdino_fmap is not None, "compare evaluation requires satdino_fmap; checkpoint should have satdino_only=1"
                compare_result = simple_pairwise_loss(
                    model,
                    satdino_fmap, coords, src, dst,
                    eu_edges, target, edge_valid,
                    epsilon=getattr(args, 'pairwise_epsilon', 0.05),
                    num_pairs=getattr(args, 'pairwise_num_pairs', 50),
                    min_detour_diff=getattr(args, 'min_detour_diff', 0.05),
                )
                loss = compare_result['loss']
                num_pairs = int(compare_result.get('num_pairs', 0).item()) if isinstance(compare_result.get('num_pairs', 0), torch.Tensor) else int(compare_result.get('num_pairs', 0))
                acc = float(compare_result.get('accuracy', 0.5).item()) if isinstance(compare_result.get('accuracy', 0.5), torch.Tensor) else float(compare_result.get('accuracy', 0.5))
                compare_total_pairs += num_pairs
                compare_total_correct += acc * num_pairs
                
                total_loss += loss.item()
                batch_losses.append(loss.item())
                
                n += 1
                
            except Exception as e:
                logger.warning(f"Error in batch {batch_idx}: {e}")
                continue
    
    # Aggregate loss metrics
    avg_loss = total_loss / max(n, 1)
    std_loss = np.std(batch_losses) if len(batch_losses) > 0 else 0.0
    compare_acc = (compare_total_correct / compare_total_pairs) if compare_total_pairs > 0 else 0.5
    
    # Log results
    logger.info(f"\n{'='*60}")
    logger.info(f"Loss Evaluation Results:")
    logger.info(f"  Number of batches: {n}")
    logger.info(f"  Average loss: {avg_loss:.4f}")
    logger.info(f"  Std loss: {std_loss:.4f}")
    logger.info(f"  Min loss: {min(batch_losses):.4f}")
    logger.info(f"  Max loss: {max(batch_losses):.4f}")
    logger.info(f"{'='*60}")
    logger.info(f"[Compare] accuracy={compare_acc:.4f} (pairs={compare_total_pairs})\n")
    
    return {
        # Loss metrics
        'avg_loss': avg_loss,
        'std_loss': std_loss,
        'min_loss': min(batch_losses),
        'max_loss': max(batch_losses),
        'batch_losses': batch_losses,
        'num_batches': n,
        # Compare metrics
        'compare_accuracy': compare_acc,
        'compare_pairs': compare_total_pairs,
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
    logger.info(f"  Batch size: {ckpt_args.batch_size}")
    logger.info(f"  satdino_only: {getattr(ckpt_args, 'satdino_only', 0)}")
    logger.info(f"  satdino_dim: {getattr(ckpt_args, 'satdino_dim', 384)}")
    logger.info(f"  fmap_size: {getattr(ckpt_args, 'fmap_size', 14)}")
    
    # Build environment (same as roi_patch_pretrain.py)
    env_params = {
        'problem_size': ckpt_args.problem_size,
        'pomo_size': 1,
        'num_objectives': 1,
        'in_channels': 1,
        'img_size': ckpt_args.img_size,
        'patch_size': ckpt_args.patch_size,
        'use_basemap': False,
        'use_node_basemap': False,
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,
        'local_use_point_channel': True,
        'use_edge_bias': False,
        'use_corridor': False,
        'multimodal': False,
        'use_satdino': False,
        'use_precomputed_satdino': True,
    }
    
    logger.info(f"Creating environment with params: {env_params}")
    env = TSPEnv(**env_params)
    
    # Build model
    logger.info("Building model...")
    model = SimplePairwiseCompareModel(
        satdino_dim=getattr(ckpt_args, 'satdino_dim', 384),
        fmap_size=getattr(ckpt_args, 'fmap_size', 14),
        num_path_samples=5,
        hidden_dim=getattr(ckpt_args, 'embedding_dim', 64),
        dropout=getattr(ckpt_args, 'dropout', 0.2),
        use_instance_norm=bool(getattr(ckpt_args, 'use_instance_norm', 1)),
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
        f.write(f"=== Compare Metrics ===\n")
        f.write(f"Compare accuracy: {results.get('compare_accuracy', 0):.4f}\n")
        f.write(f"Compare pairs: {results.get('compare_pairs', 0)}\n")
        f.write(f"{'='*60}\n")
    
    logger.info(f"Results saved to: {results_file}")


if __name__ == "__main__":
    main()
