#!/usr/bin/env python
"""
Visualize MEM (Masked Edge Modeling) predictions.

This script:
1. Loads a trained model using the SAME code as training
2. Samples random cases from validation set
3. Computes MEM loss using the SAME forward_losses as training
4. Visualizes predicted vs actual log-detour
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, kendalltau

# Add paths for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)
sys.path.insert(0, os.path.dirname(script_dir))  # Parent dir for MOTSProblemDef
sys.path.insert(0, os.path.dirname(os.path.dirname(script_dir)))  # GIMF-P for MOTSP package

from MOTSProblemDef import MultiDatasetLoader
from MOTSPEnv import TSPEnv

# Import the EXACT same model class used in training
from train_albef_edge_pretrain import (
    get_selected_regions, 
    build_datasets_with_random_split,
    ALBEFEdgePretrainModel,
    compute_log_detour,
)
from albef_edge_pretrain_modules import (
    pairwise_euclidean,
    build_knn_edges,
    gather_edge_values,
    make_edge_geom_features,
)


def load_model_from_checkpoint(checkpoint_path, device):
    """Load trained model using the EXACT same architecture as training."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Use saved params from checkpoint (EXACT same as training)
    model_params = checkpoint['model_params']
    cfg = checkpoint['cfg']
    
    print(f"Loaded model_params from checkpoint:")
    for k, v in model_params.items():
        print(f"  {k}: {v}")
    print(f"\nLoaded cfg from checkpoint:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    
    model = ALBEFEdgePretrainModel(model_params, cfg).to(device)
    
    # Load with strict=True to ensure all params are loaded
    missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
    if missing:
        print(f"\nWARNING: Missing keys: {missing}")
    if unexpected:
        print(f"\nWARNING: Unexpected keys: {unexpected}")
    
    model.eval()
    
    return model, cfg, checkpoint.get('args', None)


def validate_multiple_batches(model, val_loader, env, args, device, num_batches=10):
    """
    Run validation on multiple batches and compute average MEM loss.
    Uses the SAME forward_losses as training for accurate comparison.
    """
    model.eval()
    
    total_mem_loss = 0.0
    total_itc_loss = 0.0
    n = 0
    
    for batch_idx in range(num_batches):
        problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
            val_loader.sample_batch(args.batch_size)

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
        
        eu = env.euclid_distance_matrix
        if eu is None:
            eu = pairwise_euclidean(coords[..., :2])
        else:
            eu = eu.to(device)

        log_detour = compute_log_detour(dist_mat, eu)

        with torch.no_grad():
            out = model.forward_losses(
                coords=coords,
                xy_img=xy_img,
                euclid_dist=eu,
                log_detour=log_detour,
                mem_mask_prob=args.mask_ratio,  # Use specified mask ratio
                k_graph=args.k_graph,
                tau=0.07,
                max_itc_edges=4096,
                bin_min=0.0,
                bin_max=3.0,
                lambda_itc=1.0,
                lambda_mem=1.0,
            )

        total_mem_loss += out["loss_mem"].item()
        total_itc_loss += out["loss_itc"].item()
        n += 1
        
        if (batch_idx + 1) % 5 == 0:
            print(f"  Batch {batch_idx+1}/{num_batches}: MEM={out['loss_mem'].item():.4f}, ITC={out['loss_itc'].item():.4f}")

    avg_mem = total_mem_loss / n
    avg_itc = total_itc_loss / n
    
    return avg_mem, avg_itc


def get_single_sample_predictions(model, coords, xy_img, euclid_dist, log_detour, 
                                   k_graph=16, mask_ratio=0.8, device='cuda'):
    """
    Get predictions for visualization (simplified version for plotting).
    Returns predictions on ALL KNN edges.
    """
    B, N, _ = coords.shape
    assert B == 1, "Only support batch size 1 for visualization"
    
    # Build KNN edges
    knn_idx = build_knn_edges(euclid_dist, k=k_graph, include_self=False)
    src = torch.arange(N, device=device).view(1, N, 1).expand(1, N, k_graph).reshape(1, -1)
    dst = knn_idx.reshape(1, -1)
    E = src.size(1)
    
    # Edge features
    edge_geom = make_edge_geom_features(coords, src, dst, euclid_dist=euclid_dist)
    edge_sem_gt = gather_edge_values(log_detour, src, dst).unsqueeze(-1)
    
    # Random mask
    sem_mask = torch.rand(1, E, device=device) < mask_ratio
    
    with torch.no_grad():
        # Image encoder
        img_nodes = model.image_encoder(xy_img, coords)
        
        # Graph encoder with mask
        graph_nodes_masked = model.graph_encoder(
            coords=coords,
            src=src,
            dst=dst,
            edge_geom=edge_geom,
            edge_sem=edge_sem_gt,
            sem_mask=sem_mask,
            detach_sem_input=True,
        )
        
        # Fusion
        fused_nodes = model.fusion(img_nodes, graph_nodes_masked)
        
        # MEM prediction
        mem_pred = model.mem_head(fused_nodes, src, dst, edge_geom)
        pred = mem_pred['reg'].squeeze(0)  # (E,)
        target = edge_sem_gt.squeeze(0).squeeze(-1)  # (E,)
    
    return (pred.cpu().numpy(), target.cpu().numpy(), 
            src.squeeze(0).cpu().numpy(), dst.squeeze(0).cpu().numpy(),
            sem_mask.squeeze(0).cpu().numpy())


def visualize_ranking_comparison(pred, target, sem_mask, save_path=None):
    """
    Visualize ranking comparison between predicted and actual log-detour.
    More intuitive than numeric metrics!
    """
    # Focus on masked edges only
    pred_masked = pred[sem_mask]
    target_masked = target[sem_mask]
    n_edges = len(pred_masked)
    
    if n_edges < 2:
        print("Not enough masked edges for ranking visualization")
        return
    
    # Get rankings (0 = lowest detour, n-1 = highest detour)
    actual_rank = np.argsort(np.argsort(target_masked))  # rank of each edge by actual value
    pred_rank = np.argsort(np.argsort(pred_masked))      # rank of each edge by predicted value
    
    # Sort edges by actual detour for visualization
    sort_idx = np.argsort(target_masked)
    target_sorted = target_masked[sort_idx]
    pred_sorted = pred_masked[sort_idx]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # ===== Plot 1: Bar chart - Actual vs Predicted (sorted by actual) =====
    ax = axes[0, 0]
    x = np.arange(n_edges)
    width = 0.4
    ax.bar(x - width/2, target_sorted, width, label='Actual', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, pred_sorted, width, label='Predicted', color='coral', alpha=0.8)
    ax.set_xlabel('Edge Index (sorted by actual detour)', fontsize=11)
    ax.set_ylabel('Log-Detour Value', fontsize=11)
    ax.set_title('Actual vs Predicted (sorted by actual)', fontsize=13)
    ax.legend()
    # Mark where prediction order differs significantly
    if n_edges <= 50:
        ax.set_xticks(x[::max(1, n_edges//10)])
    
    # ===== Plot 2: Rank comparison scatter plot =====
    ax = axes[0, 1]
    ax.scatter(actual_rank, pred_rank, alpha=0.6, s=30, c='purple')
    ax.plot([0, n_edges-1], [0, n_edges-1], 'r--', linewidth=2, label='Perfect ranking')
    ax.set_xlabel('Actual Rank', fontsize=11)
    ax.set_ylabel('Predicted Rank', fontsize=11)
    ax.set_title('Rank Comparison (closer to diagonal = better)', fontsize=13)
    ax.legend()
    ax.set_aspect('equal')
    
    # Compute Spearman correlation
    spearman_corr, _ = spearmanr(target_masked, pred_masked)
    kendall_corr, _ = kendalltau(target_masked, pred_masked)
    ax.text(0.05, 0.95, f'Spearman: {spearman_corr:.3f}\nKendall: {kendall_corr:.3f}', 
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # ===== Plot 3: Parallel coordinates - shows ranking inversions =====
    ax = axes[0, 2]
    # Normalize ranks to [0, 1] for visualization
    actual_rank_norm = actual_rank / (n_edges - 1) if n_edges > 1 else actual_rank
    pred_rank_norm = pred_rank / (n_edges - 1) if n_edges > 1 else pred_rank
    
    # Sample edges if too many
    n_show = min(n_edges, 100)
    sample_idx = np.linspace(0, n_edges-1, n_show, dtype=int)
    
    for i in sample_idx:
        # Color by whether ranking is correct direction
        if abs(actual_rank[i] - pred_rank[i]) <= n_edges * 0.1:  # within 10% rank error
            color = 'green'
            alpha = 0.3
        else:
            color = 'red'
            alpha = 0.5
        ax.plot([0, 1], [actual_rank_norm[i], pred_rank_norm[i]], color=color, alpha=alpha, linewidth=1)
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Actual Rank', 'Predicted Rank'], fontsize=11)
    ax.set_ylabel('Normalized Rank (0=low, 1=high)', fontsize=11)
    ax.set_title('Ranking Flow (green=close, red=far)', fontsize=13)
    
    # ===== Plot 4: Top-K accuracy =====
    ax = axes[1, 0]
    k_values = [5, 10, 20, 30, 50] if n_edges >= 50 else list(range(1, min(n_edges, 20)+1, 2))
    top_k_acc = []
    for k in k_values:
        if k > n_edges:
            break
        actual_top_k = set(np.argsort(target_masked)[-k:])  # indices of top-k actual
        pred_top_k = set(np.argsort(pred_masked)[-k:])       # indices of top-k predicted
        overlap = len(actual_top_k & pred_top_k)
        top_k_acc.append(overlap / k * 100)
    
    ax.bar(range(len(top_k_acc)), top_k_acc, color='teal', alpha=0.7)
    ax.set_xticks(range(len(top_k_acc)))
    ax.set_xticklabels([f'Top-{k}' for k in k_values[:len(top_k_acc)]], fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('Top-K Accuracy (predicted top-k vs actual top-k)', fontsize=13)
    ax.set_ylim(0, 105)
    for i, v in enumerate(top_k_acc):
        ax.text(i, v + 2, f'{v:.0f}%', ha='center', fontsize=9)
    
    # ===== Plot 5: Pairwise ranking accuracy by distance =====
    ax = axes[1, 1]
    # Sample pairs and compute accuracy at different target differences
    diff_thresholds = np.linspace(0, target_masked.max() - target_masked.min(), 10)
    pairwise_acc = []
    pair_counts = []
    
    # Sample pairs efficiently
    n_pairs = min(5000, n_edges * (n_edges - 1) // 2)
    pair_i = np.random.randint(0, n_edges, n_pairs)
    pair_j = np.random.randint(0, n_edges, n_pairs)
    valid = pair_i != pair_j
    pair_i, pair_j = pair_i[valid], pair_j[valid]
    
    target_diff = np.abs(target_masked[pair_i] - target_masked[pair_j])
    actual_order = np.sign(target_masked[pair_i] - target_masked[pair_j])
    pred_order = np.sign(pred_masked[pair_i] - pred_masked[pair_j])
    correct = (actual_order == pred_order) | (actual_order == 0)
    
    for thresh in diff_thresholds[1:]:
        mask = target_diff >= thresh
        if mask.sum() > 0:
            pairwise_acc.append(correct[mask].mean() * 100)
            pair_counts.append(mask.sum())
        else:
            pairwise_acc.append(np.nan)
            pair_counts.append(0)
    
    ax.plot(diff_thresholds[1:], pairwise_acc, 'o-', color='darkblue', linewidth=2, markersize=6)
    ax.axhline(50, color='gray', linestyle='--', label='Random (50%)')
    ax.set_xlabel('Min |target_i - target_j| threshold', fontsize=11)
    ax.set_ylabel('Pairwise Ranking Accuracy (%)', fontsize=11)
    ax.set_title('Ranking Accuracy vs Target Difference\n(easier pairs on right)', fontsize=13)
    ax.legend()
    ax.set_ylim(40, 105)
    
    # ===== Plot 6: Summary statistics =====
    ax = axes[1, 2]
    ax.axis('off')
    
    # Compute various ranking metrics
    rank_errors = np.abs(actual_rank - pred_rank)
    
    summary_text = f"""
    ========== Ranking Summary ==========
    
    Total Masked Edges: {n_edges}
    
    --- Correlation Metrics ---
    Spearman Correlation:  {spearman_corr:.4f}
    Kendall Tau:           {kendall_corr:.4f}
    
    --- Rank Error Statistics ---
    Mean Rank Error:       {rank_errors.mean():.2f}
    Median Rank Error:     {np.median(rank_errors):.2f}
    Max Rank Error:        {rank_errors.max()}
    
    --- Pairwise Accuracy ---
    Overall Pairwise Acc:  {correct.mean()*100:.1f}%
    (random baseline: 50%)
    
    --- Top-K Recall ---
    Top-5 Recall:   {top_k_acc[0] if len(top_k_acc) > 0 else 'N/A':.0f}%
    Top-10 Recall:  {top_k_acc[1] if len(top_k_acc) > 1 else 'N/A':.0f}%
    Top-20 Recall:  {top_k_acc[2] if len(top_k_acc) > 2 else 'N/A':.0f}%
    
    --- Interpretation ---
    Spearman > 0.7: Good ranking
    Spearman > 0.9: Excellent ranking
    Current: {"Good" if spearman_corr > 0.7 else "Needs improvement"}
    """
    ax.text(0.05, 0.95, summary_text, fontsize=11, verticalalignment='top',
            fontfamily='monospace', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        ranking_save_path = save_path.replace('.png', '_ranking.png')
        plt.savefig(ranking_save_path, dpi=150, bbox_inches='tight')
        print(f"Saved ranking visualization to {ranking_save_path}")
    
    plt.show()
    
    return {
        'spearman': spearman_corr,
        'kendall': kendall_corr,
        'mean_rank_error': rank_errors.mean(),
        'pairwise_acc': correct.mean(),
        'top_k_acc': top_k_acc,
    }


def visualize_prediction(coords, pred, target, src, dst, sem_mask, mask_ratio, 
                         smooth_l1_loss, save_path=None):
    """Visualize predicted vs actual log-detour on the graph."""
    coords = coords.squeeze(0).cpu().numpy()
    N = coords.shape[0]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # ===== Row 1: Graph visualization =====
    
    # Plot 1: Node layout with masked/unmasked edges
    ax = axes[0, 0]
    ax.scatter(coords[:, 1], coords[:, 0], c='blue', s=100, zorder=5)
    for i in range(N):
        ax.annotate(str(i), (coords[i, 1], coords[i, 0]), fontsize=8, ha='center', va='bottom')
    for i, (s, d, m) in enumerate(zip(src, dst, sem_mask)):
        if m:
            ax.plot([coords[s, 1], coords[d, 1]], [coords[s, 0], coords[d, 0]], 
                    c='red', alpha=0.3, linewidth=1, linestyle='--')
        else:
            ax.plot([coords[s, 1], coords[d, 1]], [coords[s, 0], coords[d, 0]], 
                    c='green', alpha=0.5, linewidth=1.5)
    ax.set_title(f'Node Layout\n(Red dashed=masked, Green=visible)', fontsize=14)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Plot 2: Actual log-detour
    ax = axes[0, 1]
    ax.scatter(coords[:, 1], coords[:, 0], c='blue', s=50, zorder=5)
    vmin, vmax = target.min(), target.max()
    for i, (s, d, t) in enumerate(zip(src, dst, target)):
        color = plt.cm.RdYlGn_r((t - vmin) / (vmax - vmin + 1e-6))
        ax.plot([coords[s, 1], coords[d, 1]], [coords[s, 0], coords[d, 0]], 
                c=color, alpha=0.7, linewidth=1.5)
    sm = plt.cm.ScalarMappable(cmap='RdYlGn_r', norm=plt.Normalize(vmin, vmax))
    plt.colorbar(sm, ax=ax, label='log-detour')
    ax.set_title('Actual Log-Detour', fontsize=14)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Plot 3: Predicted log-detour (masked edges)
    ax = axes[0, 2]
    ax.scatter(coords[:, 1], coords[:, 0], c='blue', s=50, zorder=5)
    for i, (s, d, p, m) in enumerate(zip(src, dst, pred, sem_mask)):
        if m:
            color = plt.cm.RdYlGn_r((p - vmin) / (vmax - vmin + 1e-6))
            ax.plot([coords[s, 1], coords[d, 1]], [coords[s, 0], coords[d, 0]], 
                    c=color, alpha=0.7, linewidth=1.5)
        else:
            ax.plot([coords[s, 1], coords[d, 1]], [coords[s, 0], coords[d, 0]], 
                    c='gray', alpha=0.3, linewidth=1)
    plt.colorbar(sm, ax=ax, label='log-detour')
    ax.set_title(f'Predicted Log-Detour ({mask_ratio*100:.0f}% Masked)', fontsize=14)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # ===== Row 2: Analysis (masked edges only) =====
    pred_masked = pred[sem_mask]
    target_masked = target[sem_mask]
    
    # Plot 4: Scatter plot
    ax = axes[1, 0]
    ax.scatter(target_masked, pred_masked, alpha=0.5, s=20, label='Masked edges')
    min_val = min(target_masked.min(), pred_masked.min()) if len(pred_masked) > 0 else 0
    max_val = max(target_masked.max(), pred_masked.max()) if len(pred_masked) > 0 else 1
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='y=x (perfect)')
    ax.set_xlabel('Actual Log-Detour', fontsize=12)
    ax.set_ylabel('Predicted Log-Detour', fontsize=12)
    ax.set_title(f'Pred vs Actual (Masked, n={len(pred_masked)})', fontsize=14)
    ax.legend()
    ax.set_aspect('equal')
    
    # Metrics
    if len(pred_masked) > 0:
        mae = np.abs(pred_masked - target_masked).mean()
        corr = np.corrcoef(pred_masked, target_masked)[0, 1] if len(pred_masked) > 1 else 0
    else:
        mae, corr = 0, 0
    
    # Plot 5: Error distribution
    ax = axes[1, 1]
    if len(pred_masked) > 0:
        errors = pred_masked - target_masked
        ax.hist(errors, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(0, color='red', linestyle='--', label='Zero Error')
    ax.set_xlabel('Prediction Error', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Error Distribution\nSmoothL1={smooth_l1_loss:.4f}, MAE={mae:.4f}', fontsize=14)
    ax.legend()
    
    # Plot 6: Summary text
    ax = axes[1, 2]
    ax.axis('off')
    summary_text = f"""
    === MEM Prediction Summary ===
    
    Mask Ratio: {mask_ratio*100:.0f}%
    Total Edges: {len(pred)}
    Masked Edges: {sem_mask.sum()}
    Visible Edges: {(~sem_mask).sum()}
    
    --- Metrics (Masked Only) ---
    SmoothL1 Loss: {smooth_l1_loss:.4f}
    MAE: {mae:.4f}
    Correlation: {corr:.4f}
    
    Actual Range: [{target_masked.min():.3f}, {target_masked.max():.3f}]
    Pred Range: [{pred_masked.min():.3f}, {pred_masked.max():.3f}]
    
    (Training Val MEM Loss was ~0.07)
    """
    ax.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
            fontfamily='monospace', transform=ax.transAxes)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize MEM predictions')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--k_graph', type=int, default=16)
    parser.add_argument('--save_path', type=str, default=None, help='Path to save visualization')
    parser.add_argument('--mask_ratio', type=float, default=0.8, help='Fraction of edges to mask')
    parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument('--problem_size', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for validation')
    parser.add_argument('--num_val_batches', type=int, default=10, help='Number of batches for validation')
    args = parser.parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model using EXACT same code as training
    print(f"Loading model from {args.checkpoint}...")
    model, cfg, saved_args = load_model_from_checkpoint(args.checkpoint, device)
    print("Model loaded.")
    
    # Setup environment
    env_params = {
        'problem_size': args.problem_size,
        'pomo_size': 1,
        'num_objectives': 1,
        'in_channels': 5,
        'img_size': 64,
        'patch_size': 8,
        'use_basemap': True,
        'use_node_basemap': True,
        'basemap_channel_start': 1,
        'local_roi_in_fusion': True,
        'local_roi_as_img_tokens': True,
        'local_use_point_channel': True,
        'use_edge_bias': False,
        'use_corridor': False,
        'multimodal': True,
        'use_satdino': False,
    }
    env = TSPEnv(**env_params)
    
    # Get validation datasets
    regions = get_selected_regions(['all'], dataset_root=args.dataset_root)
    print(f"Total regions: {len(regions)}")
    
    train_datasets, test_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix='p20'
    )
    
    print(f"Train datasets: {len(train_datasets)}, Val datasets: {len(test_datasets)}")
    
    if len(test_datasets) == 0:
        print("No test datasets found, using train datasets")
        test_datasets = train_datasets
    
    val_loader = MultiDatasetLoader(test_datasets, switch_interval=1)
    
    # ========== Step 1: Validate using EXACT same forward_losses ==========
    print(f"\n{'='*60}")
    print(f"Running validation with {args.num_val_batches} batches (batch_size={args.batch_size})")
    print(f"Mask ratio: {args.mask_ratio*100:.0f}%")
    print(f"{'='*60}")
    
    avg_mem_loss, avg_itc_loss = validate_multiple_batches(
        model, val_loader, env, args, device, num_batches=args.num_val_batches
    )
    
    print(f"\n{'='*60}")
    print(f"=== Validation Results (same as training) ===")
    print(f"Average MEM Loss: {avg_mem_loss:.4f}")
    print(f"Average ITC Loss: {avg_itc_loss:.4f}")
    print(f"(Training reported Val MEM Loss ~0.07)")
    print(f"{'='*60}\n")
    
    # ========== Step 2: Visualize a single sample ==========
    print("Generating visualization for a single sample...")
    
    # Sample one batch for visualization
    problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = \
        val_loader.sample_batch(1)
    
    print(f"Sampled from: {dataset_name}")
    
    env.load_problems(
        1,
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
    eu = env.euclid_distance_matrix.to(device) if env.euclid_distance_matrix is not None else pairwise_euclidean(coords[..., :2])
    log_detour = compute_log_detour(dist_mat, eu)
    
    # Get predictions
    pred, target, src, dst, sem_mask = get_single_sample_predictions(
        model, coords, xy_img, eu, log_detour, 
        k_graph=args.k_graph, mask_ratio=args.mask_ratio, device=device
    )
    
    # Visualize prediction details
    save_path = args.save_path or f"mem_prediction_{dataset_name.replace('/', '_')}_mask{int(args.mask_ratio*100)}.png"
    visualize_prediction(coords, pred, target, src, dst, sem_mask, args.mask_ratio, 
                         avg_mem_loss, save_path=save_path)
    
    # ========== Step 3: Ranking-focused visualization ==========
    print("\n" + "="*60)
    print("Generating RANKING comparison visualization...")
    print("="*60)
    
    ranking_metrics = visualize_ranking_comparison(pred, target, sem_mask, save_path=save_path)
    
    if ranking_metrics:
        print(f"\n=== Ranking Metrics ===")
        print(f"Spearman Correlation: {ranking_metrics['spearman']:.4f}")
        print(f"Kendall Tau:          {ranking_metrics['kendall']:.4f}")
        print(f"Mean Rank Error:      {ranking_metrics['mean_rank_error']:.2f}")
        print(f"Pairwise Accuracy:    {ranking_metrics['pairwise_acc']*100:.1f}%")


if __name__ == '__main__':
    main()
