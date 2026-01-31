#!/usr/bin/env python3
"""
Analyze the distribution of detour_ratio in the training dataset.

detour_ratio = road_distance / euclidean_distance

This helps understand how "non-Euclidean" the problem is.
If most detour_ratios are close to 1.0, the Euclidean distance is a very good 
approximation and the ranking task is easy.
"""

import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# Default dataset path
DEFAULT_DATASET_ROOT = '../../../MMDataset/Gen_dataset_V1/Gen_dataset'


def load_detour_ratios(dataset_root, npz_suffix='p20', max_files=None):
    """
    Load detour ratios from all NPZ files in the dataset.
    
    Dataset structure:
      dataset_root/
        {region_coord}/
          {subfolder}/
            distance_dataset_train_xxx_p20.npz
    
    Returns:
        all_ratios: list of all detour ratios (flattened)
        per_region_stats: dict of region -> stats
    """
    all_ratios = []
    per_region_stats = {}
    
    if not os.path.exists(dataset_root):
        print(f"Error: Dataset root not found: {dataset_root}")
        return all_ratios, per_region_stats
    
    # Find all region folders (e.g., 30.256330_120.159448)
    region_folders = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        if os.path.isdir(item_path) and '_' in item:
            region_folders.append(item_path)
    
    print(f"Found {len(region_folders)} region folders")
    
    files_processed = 0
    for region_path in region_folders:
        region_name = os.path.basename(region_path)
        
        # Find NPZ files recursively (they are in subfolders)
        npz_pattern = os.path.join(region_path, '**', f'*{npz_suffix}*.npz')
        npz_files = glob.glob(npz_pattern, recursive=True)
        
        if not npz_files:
            continue
        
        region_ratios = []
        
        for npz_file in npz_files:
            if max_files is not None and files_processed >= max_files:
                break
                
            try:
                data = np.load(npz_file, allow_pickle=True)
                
                # Get road distance matrix
                if 'undirected_dist_norm' not in data.files:
                    continue
                road_dist = data['undirected_dist_norm']  # (N_instances, N_nodes, N_nodes)
                
                # Get Euclidean distance matrix
                euclid_dist = None
                if 'euclid_dist_norm' in data.files:
                    euclid_dist = data['euclid_dist_norm']
                elif 'euclidean_dist_norm' in data.files:
                    euclid_dist = data['euclidean_dist_norm']
                
                if euclid_dist is None:
                    print(f"  [SKIP] {npz_file}: No Euclidean distance matrix")
                    continue
                
                # Compute detour ratio for all valid edges (non-zero, non-diagonal)
                # Avoid division by zero
                eps = 1e-8
                mask = (euclid_dist > eps) & (road_dist > eps)
                
                # Remove diagonal (self-loops)
                n_nodes = road_dist.shape[-1]
                diag_mask = np.eye(n_nodes, dtype=bool)
                diag_mask = np.broadcast_to(diag_mask, road_dist.shape)
                mask = mask & ~diag_mask
                
                ratios = road_dist[mask] / euclid_dist[mask]
                region_ratios.extend(ratios.tolist())
                
                files_processed += 1
                
            except Exception as e:
                print(f"  [ERROR] {npz_file}: {e}")
                continue
        
        if region_ratios:
            region_ratios = np.array(region_ratios)
            per_region_stats[region_name] = {
                'count': len(region_ratios),
                'mean': np.mean(region_ratios),
                'std': np.std(region_ratios),
                'min': np.min(region_ratios),
                'max': np.max(region_ratios),
                'median': np.median(region_ratios),
                'p25': np.percentile(region_ratios, 25),
                'p75': np.percentile(region_ratios, 75),
                'p90': np.percentile(region_ratios, 90),
                'p95': np.percentile(region_ratios, 95),
                'p99': np.percentile(region_ratios, 99),
                'pct_below_1.1': np.mean(region_ratios < 1.1) * 100,
                'pct_below_1.2': np.mean(region_ratios < 1.2) * 100,
                'pct_below_1.5': np.mean(region_ratios < 1.5) * 100,
            }
            all_ratios.extend(region_ratios.tolist())
            
            print(f"  {region_name}: {len(region_ratios)} edges, "
                  f"mean={np.mean(region_ratios):.3f}, median={np.median(region_ratios):.3f}")
    
    print(f"\nTotal: {len(all_ratios)} edges from {files_processed} files")
    return all_ratios, per_region_stats


def analyze_and_plot(all_ratios, per_region_stats, output_path='detour_ratio_analysis.png'):
    """
    Analyze detour ratios and create visualization.
    """
    if not all_ratios:
        print("No data to analyze!")
        return
    
    ratios = np.array(all_ratios)
    
    # Overall statistics
    print("\n" + "="*60)
    print("OVERALL DETOUR RATIO STATISTICS")
    print("="*60)
    print(f"Total edges analyzed: {len(ratios):,}")
    print(f"Mean:   {np.mean(ratios):.4f}")
    print(f"Std:    {np.std(ratios):.4f}")
    print(f"Min:    {np.min(ratios):.4f}")
    print(f"Max:    {np.max(ratios):.4f}")
    print(f"Median: {np.median(ratios):.4f}")
    print(f"\nPercentiles:")
    print(f"  25%:  {np.percentile(ratios, 25):.4f}")
    print(f"  50%:  {np.percentile(ratios, 50):.4f}")
    print(f"  75%:  {np.percentile(ratios, 75):.4f}")
    print(f"  90%:  {np.percentile(ratios, 90):.4f}")
    print(f"  95%:  {np.percentile(ratios, 95):.4f}")
    print(f"  99%:  {np.percentile(ratios, 99):.4f}")
    
    # Key insight: what percentage of edges are "easy" (close to 1.0)?
    print(f"\nEdge difficulty analysis:")
    print(f"  Detour < 1.05 (very easy):  {np.mean(ratios < 1.05)*100:.1f}%")
    print(f"  Detour < 1.10 (easy):       {np.mean(ratios < 1.10)*100:.1f}%")
    print(f"  Detour < 1.20 (moderate):   {np.mean(ratios < 1.20)*100:.1f}%")
    print(f"  Detour < 1.50 (hard):       {np.mean(ratios < 1.50)*100:.1f}%")
    print(f"  Detour >= 1.50 (very hard): {np.mean(ratios >= 1.50)*100:.1f}%")
    print(f"  Detour >= 2.00 (extreme):   {np.mean(ratios >= 2.0)*100:.1f}%")
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Histogram of detour ratios
    ax1 = axes[0, 0]
    # Clip extreme values for better visualization
    ratios_clipped = np.clip(ratios, 1.0, 3.0)
    ax1.hist(ratios_clipped, bins=100, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Euclidean (ratio=1.0)')
    ax1.axvline(x=np.mean(ratios), color='orange', linestyle='-', linewidth=2, label=f'Mean={np.mean(ratios):.3f}')
    ax1.axvline(x=np.median(ratios), color='green', linestyle='-', linewidth=2, label=f'Median={np.median(ratios):.3f}')
    ax1.set_xlabel('Detour Ratio (road_dist / euclidean_dist)', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Distribution of Detour Ratios (clipped to [1, 3])', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # 2. CDF plot
    ax2 = axes[0, 1]
    sorted_ratios = np.sort(ratios)
    cdf = np.arange(1, len(sorted_ratios) + 1) / len(sorted_ratios)
    # Subsample for plotting efficiency
    step = max(1, len(sorted_ratios) // 10000)
    ax2.plot(sorted_ratios[::step], cdf[::step], color='steelblue', linewidth=2)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
    ax2.axhline(y=0.95, color='gray', linestyle='--', alpha=0.5)
    ax2.axvline(x=1.1, color='orange', linestyle='--', alpha=0.7, label='ratio=1.1')
    ax2.axvline(x=1.2, color='red', linestyle='--', alpha=0.7, label='ratio=1.2')
    ax2.set_xlabel('Detour Ratio', fontsize=11)
    ax2.set_ylabel('Cumulative Probability', fontsize=11)
    ax2.set_title('CDF of Detour Ratios', fontsize=12)
    ax2.set_xlim(0.95, 3.0)
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot by region (top 10 regions by edge count)
    ax3 = axes[1, 0]
    if per_region_stats:
        # Sort regions by count
        sorted_regions = sorted(per_region_stats.items(), key=lambda x: x[1]['count'], reverse=True)[:10]
        region_names = [r[0][:15] for r in sorted_regions]  # Truncate names
        region_means = [r[1]['mean'] for r in sorted_regions]
        region_medians = [r[1]['median'] for r in sorted_regions]
        region_p25 = [r[1]['p25'] for r in sorted_regions]
        region_p75 = [r[1]['p75'] for r in sorted_regions]
        
        x = np.arange(len(region_names))
        width = 0.35
        ax3.bar(x - width/2, region_means, width, label='Mean', color='steelblue', alpha=0.7)
        ax3.bar(x + width/2, region_medians, width, label='Median', color='orange', alpha=0.7)
        ax3.axhline(y=1.0, color='red', linestyle='--', linewidth=1, label='Euclidean')
        ax3.set_xticks(x)
        ax3.set_xticklabels(region_names, rotation=45, ha='right', fontsize=9)
        ax3.set_ylabel('Detour Ratio', fontsize=11)
        ax3.set_title('Detour Ratio by Region (Top 10)', fontsize=12)
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3, axis='y')
    else:
        ax3.text(0.5, 0.5, 'No per-region data', ha='center', va='center')
    
    # 4. Log-scale histogram for tail analysis
    ax4 = axes[1, 1]
    ax4.hist(ratios, bins=np.logspace(0, np.log10(max(ratios.max(), 10)), 100), 
             edgecolor='black', alpha=0.7, color='steelblue')
    ax4.set_xscale('log')
    ax4.set_xlabel('Detour Ratio (log scale)', fontsize=11)
    ax4.set_ylabel('Frequency', fontsize=11)
    ax4.set_title('Distribution of Detour Ratios (Log Scale)', fontsize=12)
    ax4.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Euclidean')
    ax4.axvline(x=2.0, color='orange', linestyle='--', linewidth=1.5, label='ratio=2.0')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")
    plt.close()
    
    # Print interpretation
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)
    pct_easy = np.mean(ratios < 1.1) * 100
    if pct_easy > 80:
        print(f"WARNING: {pct_easy:.1f}% of edges have detour ratio < 1.1")
        print("This means Euclidean distance is a very good approximation for most edges.")
        print("The ranking task is relatively EASY - high Euclidean baseline is expected.")
        print("\nSuggestions:")
        print("1. Focus on HARD edges (ratio > 1.2) for training/evaluation")
        print("2. Use Hard Negative Mining to sample more challenging edges")
        print("3. Consider weighted metrics that emphasize difficult cases")
    elif pct_easy > 50:
        print(f"MODERATE: {pct_easy:.1f}% of edges have detour ratio < 1.1")
        print("The problem has a mix of easy and hard cases.")
    else:
        print(f"CHALLENGING: Only {pct_easy:.1f}% of edges have detour ratio < 1.1")
        print("This is a challenging dataset - Euclidean baseline should be weak.")


def analyze_rank_inversions(dataset_root, npz_suffix='p20', max_files=10, k_values=[5, 10]):
    """
    Analyze rank inversions: cases where Euclidean ranking differs from road distance ranking.
    
    This directly measures how "hard" the ranking task is.
    
    Returns statistics on how often Euclidean Top-K differs from road Top-K.
    """
    print("\n" + "="*60)
    print("RANK INVERSION ANALYSIS")
    print("="*60)
    print("This measures how often Euclidean ranking differs from road ranking.\n")
    
    if not os.path.exists(dataset_root):
        print(f"Error: Dataset root not found: {dataset_root}")
        return
    
    # Find all region folders
    region_folders = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        if os.path.isdir(item_path) and '_' in item:
            region_folders.append(item_path)
    
    files_processed = 0
    total_queries = 0
    topk_correct = {k: 0 for k in k_values}
    topk_partially_correct = {k: 0 for k in k_values}
    inversions_per_query = []
    
    for region_path in region_folders:
        npz_pattern = os.path.join(region_path, '**', f'*{npz_suffix}*.npz')
        npz_files = glob.glob(npz_pattern, recursive=True)
        
        for npz_file in npz_files:
            if max_files is not None and files_processed >= max_files:
                break
            
            try:
                data = np.load(npz_file, allow_pickle=True)
                
                if 'undirected_dist_norm' not in data.files:
                    continue
                road_dist = data['undirected_dist_norm']  # (N_instances, N_nodes, N_nodes)
                
                euclid_dist = None
                if 'euclid_dist_norm' in data.files:
                    euclid_dist = data['euclid_dist_norm']
                elif 'euclidean_dist_norm' in data.files:
                    euclid_dist = data['euclidean_dist_norm']
                
                if euclid_dist is None:
                    continue
                
                n_instances, n_nodes, _ = road_dist.shape
                
                # For each instance
                for inst_idx in range(min(n_instances, 100)):  # Sample 100 instances per file
                    road_d = road_dist[inst_idx]  # (N, N)
                    eu_d = euclid_dist[inst_idx]  # (N, N)
                    
                    # For each query node
                    for query_node in range(n_nodes):
                        total_queries += 1
                        
                        # Get distances from this node to all others (excluding self)
                        road_dists = road_d[query_node].copy()
                        eu_dists = eu_d[query_node].copy()
                        
                        # Mask self and invalid
                        road_dists[query_node] = np.inf
                        eu_dists[query_node] = np.inf
                        
                        # Get rankings (argsort gives indices sorted by distance)
                        road_rank = np.argsort(road_dists)  # Closest first
                        eu_rank = np.argsort(eu_dists)
                        
                        # Count inversions (how many pairs are in wrong order)
                        n_inversions = 0
                        for i in range(min(10, n_nodes-1)):
                            for j in range(i+1, min(20, n_nodes-1)):
                                # Check if pair (i,j) order differs
                                road_closer_i = road_dists[road_rank[i]] < road_dists[road_rank[j]]
                                eu_closer_i = eu_dists[road_rank[i]] < eu_dists[road_rank[j]]
                                if road_closer_i != eu_closer_i:
                                    n_inversions += 1
                        inversions_per_query.append(n_inversions)
                        
                        # Check Top-K accuracy
                        for k in k_values:
                            road_topk = set(road_rank[:k])
                            eu_topk = set(eu_rank[:k])
                            
                            # Exact match
                            if road_topk == eu_topk:
                                topk_correct[k] += 1
                            
                            # Overlap
                            overlap = len(road_topk & eu_topk)
                            topk_partially_correct[k] += overlap / k
                
                files_processed += 1
                
            except Exception as e:
                print(f"  [ERROR] {npz_file}: {e}")
                continue
        
        if max_files is not None and files_processed >= max_files:
            break
    
    print(f"Analyzed {total_queries:,} queries from {files_processed} files\n")
    
    print("Euclidean Top-K Accuracy (exact set match):")
    for k in k_values:
        acc = topk_correct[k] / total_queries * 100 if total_queries > 0 else 0
        print(f"  Top-{k}: {acc:.1f}%")
    
    print("\nEuclidean Top-K Overlap (average Jaccard-like):")
    for k in k_values:
        overlap = topk_partially_correct[k] / total_queries * 100 if total_queries > 0 else 0
        print(f"  Top-{k}: {overlap:.1f}%")
    
    if inversions_per_query:
        inversions = np.array(inversions_per_query)
        print(f"\nRank inversions per query (in top-10 vs top-20 pairs):")
        print(f"  Mean:   {np.mean(inversions):.2f}")
        print(f"  Median: {np.median(inversions):.2f}")
        print(f"  Max:    {np.max(inversions)}")
        print(f"  Zero inversions: {np.mean(inversions == 0)*100:.1f}%")
    
    # Interpretation
    print("\n" + "-"*40)
    print("INTERPRETATION:")
    if total_queries > 0:
        top5_acc = topk_correct[5] / total_queries * 100
        if top5_acc > 80:
            print(f"High Euclidean Top-5 accuracy ({top5_acc:.1f}%) indicates:")
            print("  - Road network follows Euclidean structure well")
            print("  - Few rank inversions occur in nearest neighbors")
            print("  - This is normal for urban grid-like road networks")
            print("  - Model needs to learn SUBTLE differences, not major ones")
        elif top5_acc > 50:
            print(f"Moderate Euclidean Top-5 accuracy ({top5_acc:.1f}%) indicates:")
            print("  - Some challenging cases exist")
            print("  - Model should be able to improve over Euclidean")
        else:
            print(f"Low Euclidean Top-5 accuracy ({top5_acc:.1f}%) indicates:")
            print("  - Many rank inversions occur")
            print("  - Significant opportunity for model improvement")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze detour ratio distribution in dataset')
    parser.add_argument('--dataset_root', type=str, default=DEFAULT_DATASET_ROOT,
                        help='Path to dataset root directory')
    parser.add_argument('--npz_suffix', type=str, default='p20',
                        help='Suffix pattern for NPZ files (e.g., p20)')
    parser.add_argument('--output', type=str, default='detour_ratio_analysis.png',
                        help='Output path for visualization')
    parser.add_argument('--max_files', type=int, default=None,
                        help='Maximum number of files to process (for quick testing)')
    parser.add_argument('--analyze_inversions', action='store_true',
                        help='Also analyze rank inversions (slower)')
    args = parser.parse_args()
    
    print(f"Analyzing dataset: {args.dataset_root}")
    print(f"NPZ suffix: {args.npz_suffix}")
    print("-" * 60)
    
    all_ratios, per_region_stats = load_detour_ratios(
        args.dataset_root, 
        npz_suffix=args.npz_suffix,
        max_files=args.max_files
    )
    
    if all_ratios:
        analyze_and_plot(all_ratios, per_region_stats, args.output)
        
        # Also run rank inversion analysis
        analyze_rank_inversions(
            args.dataset_root, 
            npz_suffix=args.npz_suffix,
            max_files=10,  # Quick analysis
            k_values=[5, 10]
        )
    else:
        print("No data found!")


def analyze_visible_edges_only(dataset_root, npz_suffix='p20', max_files=5, roi_size=64, img_size=128):
    """
    Analyze detour ratios only for VISIBLE edges (same as training).
    
    This mimics the edge selection in build_visible_edges_for_batch:
    - Only edges where both nodes are within the ROI are considered
    """
    print("\n" + "="*60)
    print("VISIBLE EDGES ANALYSIS (mimics training)")
    print("="*60)
    print(f"ROI size: {roi_size}, Image size: {img_size}")
    print(f"ROI ratio: {roi_size/img_size*100:.1f}% of image")
    print("Only considering edges where both nodes are within ROI.\n")
    
    # Track node/edge counts
    visible_node_counts = []
    visible_edge_counts = []
    
    if not os.path.exists(dataset_root):
        print(f"Error: Dataset root not found: {dataset_root}")
        return
    
    # Find all region folders
    region_folders = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        if os.path.isdir(item_path) and '_' in item:
            region_folders.append(item_path)
    
    files_processed = 0
    all_ratios = []
    total_queries = 0
    topk_correct = {5: 0, 10: 0}
    topk_overlap = {5: 0, 10: 0}
    
    for region_path in region_folders:
        npz_pattern = os.path.join(region_path, '**', f'*{npz_suffix}*.npz')
        npz_files = glob.glob(npz_pattern, recursive=True)
        
        for npz_file in npz_files:
            if max_files is not None and files_processed >= max_files:
                break
            
            try:
                data = np.load(npz_file, allow_pickle=True)
                
                if 'undirected_dist_norm' not in data.files:
                    continue
                if 'matched_node_norm' not in data.files:
                    continue
                    
                road_dist = data['undirected_dist_norm']  # (N_instances, N_nodes, N_nodes)
                coords = data['matched_node_norm']  # (N_instances, N_nodes, 2 or more)
                
                euclid_dist = None
                if 'euclid_dist_norm' in data.files:
                    euclid_dist = data['euclid_dist_norm']
                elif 'euclidean_dist_norm' in data.files:
                    euclid_dist = data['euclidean_dist_norm']
                
                if euclid_dist is None:
                    continue
                
                n_instances, n_nodes, _ = road_dist.shape
                
                # Sample instances
                for inst_idx in range(min(n_instances, 50)):
                    road_d = road_dist[inst_idx]  # (N, N)
                    eu_d = euclid_dist[inst_idx]  # (N, N)
                    node_coords = coords[inst_idx, :, :2]  # (N, 2) - just x,y
                    
                    # Compute visibility mask (same logic as build_visible_edges_for_batch)
                    # Center of image
                    center = np.array([0.5, 0.5])
                    half_roi = roi_size / (2 * img_size)
                    
                    # Check if each node is within the ROI
                    in_roi = (np.abs(node_coords[:, 0] - center[0]) <= half_roi) & \
                             (np.abs(node_coords[:, 1] - center[1]) <= half_roi)
                    
                    # Visible edge: both endpoints in ROI
                    visible_mask = np.outer(in_roi, in_roi)
                    np.fill_diagonal(visible_mask, False)  # Exclude self-loops
                    
                    # Count visible nodes and edges
                    n_visible_nodes = in_roi.sum()
                    n_visible_edges = visible_mask.sum()  # Directed count
                    visible_node_counts.append(n_visible_nodes)
                    visible_edge_counts.append(n_visible_edges // 2)  # Undirected
                    
                    # Collect visible edge ratios
                    valid = visible_mask & (eu_d > 1e-8) & (road_d > 1e-8)
                    if valid.sum() == 0:
                        continue
                        
                    ratios = road_d[valid] / eu_d[valid]
                    all_ratios.extend(ratios.tolist())
                    
                    # Compute Top-K metrics for visible nodes only
                    visible_nodes = np.where(in_roi)[0]
                    if len(visible_nodes) < 6:
                        continue
                    
                    for query_node in visible_nodes:
                        total_queries += 1
                        
                        # Get distances to other visible nodes
                        road_dists = road_d[query_node, visible_nodes].copy()
                        eu_dists = eu_d[query_node, visible_nodes].copy()
                        
                        # Mask self
                        self_idx = np.where(visible_nodes == query_node)[0][0]
                        road_dists[self_idx] = np.inf
                        eu_dists[self_idx] = np.inf
                        
                        # Get rankings
                        road_rank = np.argsort(road_dists)
                        eu_rank = np.argsort(eu_dists)
                        
                        for k in [5, 10]:
                            if len(visible_nodes) - 1 < k:
                                continue
                            road_topk = set(road_rank[:k])
                            eu_topk = set(eu_rank[:k])
                            
                            if road_topk == eu_topk:
                                topk_correct[k] += 1
                            
                            overlap = len(road_topk & eu_topk)
                            topk_overlap[k] += overlap / k
                
                files_processed += 1
                
            except Exception as e:
                print(f"  [ERROR] {npz_file}: {e}")
                continue
        
        if max_files is not None and files_processed >= max_files:
            break
    
    print(f"Analyzed {len(all_ratios):,} visible edges, {total_queries:,} queries from {files_processed} files\n")
    
    # Print node/edge count statistics
    if visible_node_counts:
        node_counts = np.array(visible_node_counts)
        edge_counts = np.array(visible_edge_counts)
        print("="*50)
        print("VISIBLE NODE/EDGE COUNT STATISTICS")
        print("="*50)
        print(f"Total instances analyzed: {len(node_counts)}")
        print(f"Total nodes per instance: {n_nodes}")
        print()
        print("Visible NODES per instance:")
        print(f"  Mean:   {np.mean(node_counts):.1f}")
        print(f"  Median: {np.median(node_counts):.1f}")
        print(f"  Min:    {np.min(node_counts)}")
        print(f"  Max:    {np.max(node_counts)}")
        print(f"  Std:    {np.std(node_counts):.1f}")
        print()
        print("Distribution of visible nodes:")
        for threshold in [3, 5, 8, 10, 15]:
            pct = np.mean(node_counts >= threshold) * 100
            print(f"  >= {threshold:2d} nodes: {pct:5.1f}%")
        print()
        print("Visible EDGES per instance (undirected):")
        print(f"  Mean:   {np.mean(edge_counts):.1f}")
        print(f"  Median: {np.median(edge_counts):.1f}")
        print(f"  Min:    {np.min(edge_counts)}")
        print(f"  Max:    {np.max(edge_counts)}")
        print()
        print("Top-K feasibility (need >= K visible neighbors):")
        for k in [5, 10]:
            # Need at least k+1 visible nodes to compute Top-K
            feasible = np.mean(node_counts >= k + 1) * 100
            print(f"  Top-{k:2d} feasible: {feasible:.1f}%")
        print()
    
    if all_ratios:
        ratios = np.array(all_ratios)
        print("="*50)
        print("VISIBLE EDGE DETOUR RATIO DISTRIBUTION")
        print("="*50)
        print(f"Total visible edges: {len(ratios):,}")
        print()
        print("Basic Statistics:")
        print(f"  Mean:   {np.mean(ratios):.4f}")
        print(f"  Median: {np.median(ratios):.4f}")
        print(f"  Std:    {np.std(ratios):.4f}")
        print(f"  Min:    {np.min(ratios):.4f}")
        print(f"  Max:    {np.max(ratios):.4f}")
        print()
        print("Percentiles:")
        for p in [25, 50, 75, 90, 95, 99]:
            print(f"  {p:2d}%:   {np.percentile(ratios, p):.4f}")
        print()
        print("Difficulty Distribution:")
        print(f"  < 1.05 (trivial):    {np.mean(ratios < 1.05)*100:5.1f}%")
        print(f"  < 1.10 (very easy):  {np.mean(ratios < 1.10)*100:5.1f}%")
        print(f"  < 1.20 (easy):       {np.mean(ratios < 1.20)*100:5.1f}%")
        print(f"  < 1.50 (moderate):   {np.mean(ratios < 1.50)*100:5.1f}%")
        print(f"  >= 1.50 (hard):      {np.mean(ratios >= 1.50)*100:5.1f}%")
        print(f"  >= 2.00 (very hard): {np.mean(ratios >= 2.0)*100:5.1f}%")
        print(f"  >= 3.00 (extreme):   {np.mean(ratios >= 3.0)*100:5.1f}%")
    
    if total_queries > 0:
        print(f"\nEuclidean Top-K Accuracy (visible edges only):")
        for k in [5, 10]:
            exact = topk_correct[k] / total_queries * 100
            overlap = topk_overlap[k] / total_queries * 100
            print(f"  Top-{k}: exact={exact:.1f}%, overlap={overlap:.1f}%")


def analyze_roi_comparison(dataset_root, npz_suffix='p20', max_files=10, plot=True):
    """
    Compare different ROI sizes and output a summary table with visualization.
    """
    print("\n" + "="*80)
    print("ROI SIZE COMPARISON ANALYSIS")
    print("="*80)
    print("Analyzing how ROI size affects visible edges and learning difficulty...\n")
    
    results = {}
    all_ratio_data = {}  # Store raw ratios for plotting
    
    for roi_size in [48, 64, 80, 96, 112, 128]:
        print(f"\n{'='*60}")
        print(f"ROI size = {roi_size} ({roi_size/128*100:.0f}% of image)")
        print('='*60)
        
        # Collect stats for this ROI size
        stats, ratios = collect_roi_stats_with_ratios(dataset_root, npz_suffix, max_files, roi_size)
        if stats:
            results[roi_size] = stats
            all_ratio_data[roi_size] = ratios
    
    # Print summary table
    print("\n" + "="*100)
    print("SUMMARY TABLE: ROI SIZE vs LEARNING DIFFICULTY (with strict ranking metrics)")
    print("="*100)
    print()
    print(f"{'ROI':>5} {'%':>5} {'Nodes':>6} {'Edges':>6} "
          f"{'Median':>7} {'>=1.5':>6} {'>=2.0':>6} "
          f"{'Spearman':>9} {'Pairwise':>9} {'Top5':>7}")
    print("-"*100)
    
    for roi_size in sorted(results.keys()):
        s = results[roi_size]
        print(f"{roi_size:>5} {roi_size/128*100:>4.0f}% {s['avg_nodes']:>6.1f} {s['avg_edges']:>6.0f} "
              f"{s['median_ratio']:>7.2f} {s['pct_ge_1.5']:>5.1f}% {s['pct_ge_2.0']:>5.1f}% "
              f"{s['spearman']:>8.1f}% {s['pairwise_acc']:>8.1f}% {s['top5_overlap']:>6.1f}%")
    
    print()
    print("Legend:")
    print("  Nodes/Edges: Average visible nodes/edges per instance")
    print("  Median: Median detour ratio (how much road distance exceeds Euclidean)")
    print("  >=1.5, >=2.0: Percentage of 'hard' and 'very hard' edges")
    print()
    print("  Spearman:  Spearman rank correlation (100% = perfect order match)")
    print("  Pairwise:  Pairwise accuracy (what % of node pairs are ordered correctly)")
    print("  Top5:      Top-5 overlap accuracy (what % of Top-5 nodes match)")
    print()
    print("INTERPRETATION:")
    print("  - Spearman & Pairwise are STRICT metrics: measure full ranking quality")
    print("  - Top5 is LENIENT: only checks set overlap, not order")
    print("  - Lower Spearman/Pairwise = harder problem = more room for improvement")
    
    # Additional analysis: regression difficulty
    print("\n" + "="*100)
    print("REGRESSION TASK ANALYSIS: Is the problem learnable or will model collapse to constant?")
    print("="*100)
    print()
    print(f"{'ROI':>5} {'Edges':>7} {'Mean':>7} {'Std':>7} {'CV%':>7} {'IQR':>7} "
          f"{'P10':>7} {'P50':>7} {'P90':>7} {'Range':>10}")
    print("-"*100)
    
    for roi_size in sorted(results.keys()):
        s = results[roi_size]
        ratios = np.array(all_ratio_data[roi_size])
        
        mean = np.mean(ratios)
        std = np.std(ratios)
        cv = std / mean * 100  # Coefficient of variation
        p10 = np.percentile(ratios, 10)
        p50 = np.percentile(ratios, 50)
        p90 = np.percentile(ratios, 90)
        iqr = np.percentile(ratios, 75) - np.percentile(ratios, 25)
        range_str = f"{p10:.2f}-{p90:.2f}"
        
        print(f"{roi_size:>5} {len(ratios):>7} {mean:>7.3f} {std:>7.3f} {cv:>6.1f}% {iqr:>7.3f} "
              f"{p10:>7.3f} {p50:>7.3f} {p90:>7.3f} {range_str:>10}")
    
    print()
    print("Legend:")
    print("  CV%: Coefficient of Variation (Std/Mean) - higher = more variation to learn")
    print("  IQR: Interquartile range (P75-P25) - spread of middle 50%")
    print("  P10/P50/P90: 10th/50th/90th percentile values")
    print("  Range: P10-P90 range showing typical value spread")
    print()
    print("REGRESSION LEARNABILITY ANALYSIS:")
    print("-" * 60)
    
    # Find best ROI for learning
    best_roi = None
    best_score = 0
    
    for roi_size in sorted(results.keys()):
        ratios = np.array(all_ratio_data[roi_size])
        s = results[roi_size]
        
        # Factors that make regression learnable:
        # 1. Enough variation (CV > 30% is good)
        # 2. Enough samples (edges > 30 is good)
        # 3. Not too extreme outliers (P90 < 5 is manageable)
        
        cv = np.std(ratios) / np.mean(ratios) * 100
        n_edges = s['avg_edges']
        p90 = np.percentile(ratios, 90)
        
        # Score: balance variation, sample size, and manageability
        variation_score = min(cv / 50, 1.0)  # Cap at 50% CV
        sample_score = min(n_edges / 100, 1.0)  # Cap at 100 edges
        outlier_penalty = max(0, 1 - (p90 - 3) / 3) if p90 > 3 else 1.0
        
        score = variation_score * sample_score * outlier_penalty
        
        status = ""
        if n_edges < 20:
            status = "Too few edges - model may overfit"
        elif cv < 20:
            status = "Low variation - model may predict constant"
        elif p90 > 5:
            status = "Many outliers - may need robust loss"
        elif n_edges >= 50 and cv >= 30:
            status = "GOOD: Enough variation and samples"
        else:
            status = "OK: Moderate difficulty"
        
        print(f"  ROI={roi_size:3d}: CV={cv:5.1f}%, Edges={n_edges:5.0f} -> {status}")
        
        if score > best_score:
            best_score = score
            best_roi = roi_size
    
    print()
    print(f"RECOMMENDATION: ROI={best_roi} appears to be a good balance")
    print()
    print("Why not too small (ROI<=64):")
    print("  - Too few edges per instance (<20) means weak training signal")
    print("  - Model may memorize rather than generalize")
    print()
    print("Why not too large (ROI=128):")
    print("  - Includes many 'easy' long-distance edges")
    print("  - May dilute the learning of difficult local patterns")
    print()
    print("Sweet spot (ROI=80-96):")
    print("  - Enough edges (30-65) for robust statistics")
    print("  - High variation (CV ~50-60%) for meaningful regression")
    print("  - Manageable outliers (P90 ~2.3)")
    
    # Generate visualization
    if plot and all_ratio_data:
        plot_roi_comparison(results, all_ratio_data)


def plot_roi_comparison(results, all_ratio_data, output_path='roi_detour_ratio_analysis.png'):
    """
    Create comprehensive visualization of detour ratio distribution across ROI sizes.
    """
    import matplotlib.pyplot as plt
    
    fig = plt.figure(figsize=(18, 14))
    
    roi_sizes = sorted(all_ratio_data.keys())
    colors = plt.cm.viridis(np.linspace(0, 1, len(roi_sizes)))
    
    # 1. Histogram comparison (2x3 subplots)
    for idx, roi_size in enumerate(roi_sizes):
        ax = fig.add_subplot(3, 3, idx + 1)
        ratios = np.array(all_ratio_data[roi_size])
        ratios_clipped = np.clip(ratios, 1.0, 4.0)
        
        ax.hist(ratios_clipped, bins=60, color=colors[idx], alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Euclidean (1.0)')
        ax.axvline(x=np.median(ratios), color='orange', linestyle='-', linewidth=2, 
                   label=f'Median={np.median(ratios):.2f}')
        ax.axvline(x=1.5, color='purple', linestyle=':', linewidth=1.5, label='Hard (1.5)')
        
        s = results[roi_size]
        ax.set_title(f'ROI={roi_size} ({roi_size/128*100:.0f}%)\n'
                     f'N={len(ratios):,} edges, {s["avg_nodes"]:.1f} nodes/inst\n'
                     f'Top5 feasible: {s["top5_feasible"]:.0f}%', fontsize=10)
        ax.set_xlabel('Detour Ratio', fontsize=9)
        ax.set_ylabel('Frequency', fontsize=9)
        ax.set_xlim(0.95, 4.0)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)
    
    # 7. Overlaid density plot
    ax7 = fig.add_subplot(3, 3, 7)
    for idx, roi_size in enumerate(roi_sizes):
        ratios = np.array(all_ratio_data[roi_size])
        ratios_clipped = np.clip(ratios, 1.0, 4.0)
        
        # KDE-like histogram
        counts, bins = np.histogram(ratios_clipped, bins=100, density=True)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        ax7.plot(bin_centers, counts, color=colors[idx], linewidth=2, 
                 label=f'ROI={roi_size}', alpha=0.8)
    
    ax7.axvline(x=1.0, color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax7.axvline(x=1.5, color='purple', linestyle=':', linewidth=1.5, alpha=0.5)
    ax7.set_xlabel('Detour Ratio', fontsize=11)
    ax7.set_ylabel('Density', fontsize=11)
    ax7.set_title('Detour Ratio Distribution Comparison', fontsize=12)
    ax7.legend(fontsize=9, loc='upper right')
    ax7.set_xlim(0.95, 4.0)
    ax7.grid(True, alpha=0.3)
    
    # 8. Bar chart: difficulty breakdown
    ax8 = fig.add_subplot(3, 3, 8)
    x = np.arange(len(roi_sizes))
    width = 0.15
    
    categories = ['<1.1', '<1.2', '>=1.5', '>=2.0']
    keys = ['pct_lt_1.1', 'pct_lt_1.2', 'pct_ge_1.5', 'pct_ge_2.0']
    cat_colors = ['green', 'lightgreen', 'orange', 'red']
    
    for i, (cat, key, col) in enumerate(zip(categories, keys, cat_colors)):
        values = [results[roi]['get' if 'ge' in key else key.replace('pct_', 'pct_')] 
                  if key in ['pct_lt_1.1', 'pct_lt_1.2'] 
                  else results[roi][key] for roi in roi_sizes]
        # Fix key access
        values = [results[roi][key] for roi in roi_sizes]
        ax8.bar(x + i * width, values, width, label=cat, color=col, alpha=0.7)
    
    ax8.set_xticks(x + width * 1.5)
    ax8.set_xticklabels([f'ROI={r}' for r in roi_sizes], fontsize=9)
    ax8.set_ylabel('Percentage (%)', fontsize=11)
    ax8.set_title('Edge Difficulty Distribution by ROI Size', fontsize=12)
    ax8.legend(fontsize=9, title='Detour Ratio')
    ax8.grid(True, alpha=0.3, axis='y')
    
    # 9. Euclidean baseline accuracy vs ROI size
    ax9 = fig.add_subplot(3, 3, 9)
    
    top5_accs = [results[roi]['top5_overlap'] for roi in roi_sizes]
    nodes = [results[roi]['avg_nodes'] for roi in roi_sizes]
    
    ax9_twin = ax9.twinx()
    
    line1 = ax9.plot(roi_sizes, top5_accs, 'b-o', linewidth=2, markersize=8, label='Eu Top5 Overlap')
    ax9.fill_between(roi_sizes, top5_accs, alpha=0.2, color='blue')
    ax9.set_xlabel('ROI Size', fontsize=11)
    ax9.set_ylabel('Euclidean Top-5 Overlap (%)', color='blue', fontsize=11)
    ax9.tick_params(axis='y', labelcolor='blue')
    ax9.set_ylim(70, 100)
    
    line2 = ax9_twin.plot(roi_sizes, nodes, 'r--s', linewidth=2, markersize=8, label='Avg Visible Nodes')
    ax9_twin.set_ylabel('Average Visible Nodes', color='red', fontsize=11)
    ax9_twin.tick_params(axis='y', labelcolor='red')
    ax9_twin.set_ylim(0, 22)
    
    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax9.legend(lines, labels, loc='center right', fontsize=9)
    
    ax9.set_title('ROI Size vs Baseline Accuracy & Visible Nodes', fontsize=12)
    ax9.grid(True, alpha=0.3)
    
    # Add annotation for current ROI=64
    ax9.annotate('Current\n(ROI=64)', xy=(64, results[64]['top5_overlap']), 
                 xytext=(75, results[64]['top5_overlap'] + 3),
                 fontsize=9, color='blue',
                 arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nVisualization saved to: {output_path}")
    plt.close()


def collect_roi_stats_with_ratios(dataset_root, npz_suffix='p20', max_files=5, roi_size=64, img_size=128):
    """
    Collect statistics for a specific ROI size, also return raw ratios.
    """
    if not os.path.exists(dataset_root):
        return None, []
    
    # Find all region folders
    region_folders = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        if os.path.isdir(item_path) and '_' in item:
            region_folders.append(item_path)
    
    files_processed = 0
    visible_node_counts = []
    visible_edge_counts = []
    all_ratios = []
    total_queries = 0
    topk_overlap_5 = 0
    topk_count = 0
    spearman_scores = []
    pairwise_scores = []
    
    for region_path in region_folders:
        npz_pattern = os.path.join(region_path, '**', f'*{npz_suffix}*.npz')
        npz_files = glob.glob(npz_pattern, recursive=True)
        
        for npz_file in npz_files:
            if max_files is not None and files_processed >= max_files:
                break
            
            try:
                data = np.load(npz_file, allow_pickle=True)
                
                if 'undirected_dist_norm' not in data.files:
                    continue
                if 'matched_node_norm' not in data.files:
                    continue
                    
                road_dist = data['undirected_dist_norm']
                coords = data['matched_node_norm']
                
                euclid_dist = None
                if 'euclid_dist_norm' in data.files:
                    euclid_dist = data['euclid_dist_norm']
                elif 'euclidean_dist_norm' in data.files:
                    euclid_dist = data['euclidean_dist_norm']
                
                if euclid_dist is None:
                    continue
                
                n_instances, n_nodes, _ = road_dist.shape
                
                for inst_idx in range(min(n_instances, 50)):
                    road_d = road_dist[inst_idx]
                    eu_d = euclid_dist[inst_idx]
                    node_coords = coords[inst_idx, :, :2]
                    
                    # Visibility mask
                    center = np.array([0.5, 0.5])
                    half_roi = roi_size / (2 * img_size)
                    
                    in_roi = (np.abs(node_coords[:, 0] - center[0]) <= half_roi) & \
                             (np.abs(node_coords[:, 1] - center[1]) <= half_roi)
                    
                    visible_mask = np.outer(in_roi, in_roi)
                    np.fill_diagonal(visible_mask, False)
                    
                    n_visible_nodes = in_roi.sum()
                    n_visible_edges = visible_mask.sum() // 2
                    visible_node_counts.append(n_visible_nodes)
                    visible_edge_counts.append(n_visible_edges)
                    
                    valid = visible_mask & (eu_d > 1e-8) & (road_d > 1e-8)
                    if valid.sum() > 0:
                        ratios = road_d[valid] / eu_d[valid]
                        all_ratios.extend(ratios.tolist())
                    
                    # Ranking metrics for ALL visible nodes
                    visible_nodes = np.where(in_roi)[0]
                    if len(visible_nodes) >= 3:  # Need at least 3 nodes (1 query + 2 candidates)
                        for query_node in visible_nodes:
                            total_queries += 1
                            
                            road_dists = road_d[query_node, visible_nodes].copy()
                            eu_dists = eu_d[query_node, visible_nodes].copy()
                            
                            self_idx = np.where(visible_nodes == query_node)[0][0]
                            road_dists[self_idx] = np.inf
                            eu_dists[self_idx] = np.inf
                            
                            # Get rankings (position of each node when sorted by distance)
                            road_order = np.argsort(road_dists)  # indices sorted by distance
                            eu_order = np.argsort(eu_dists)
                            
                            # Spearman correlation on full ranking
                            n_candidates = len(visible_nodes) - 1
                            if n_candidates >= 2:
                                # Convert order to rank (position in sorted list)
                                road_ranks = np.zeros(len(visible_nodes))
                                eu_ranks = np.zeros(len(visible_nodes))
                                for rank, idx in enumerate(road_order):
                                    if idx != self_idx:
                                        road_ranks[idx] = rank
                                for rank, idx in enumerate(eu_order):
                                    if idx != self_idx:
                                        eu_ranks[idx] = rank
                                
                                # Remove self from comparison
                                valid_idx = [i for i in range(len(visible_nodes)) if i != self_idx]
                                r1 = road_ranks[valid_idx]
                                r2 = eu_ranks[valid_idx]
                                
                                # Spearman correlation
                                if len(r1) >= 2:
                                    d = r1 - r2
                                    n = len(r1)
                                    spearman = 1 - 6 * np.sum(d**2) / (n * (n**2 - 1))
                                    spearman_scores.append(spearman)
                                
                                # Count pairwise inversions (Kendall-like)
                                n_pairs = 0
                                n_correct = 0
                                for i in range(len(valid_idx)):
                                    for j in range(i+1, len(valid_idx)):
                                        n_pairs += 1
                                        # Check if pair order is same
                                        road_i_closer = road_dists[valid_idx[i]] < road_dists[valid_idx[j]]
                                        eu_i_closer = eu_dists[valid_idx[i]] < eu_dists[valid_idx[j]]
                                        if road_i_closer == eu_i_closer:
                                            n_correct += 1
                                if n_pairs > 0:
                                    pairwise_acc = n_correct / n_pairs
                                    pairwise_scores.append(pairwise_acc)
                            
                            # Top-K overlap (if enough candidates)
                            k = 5
                            if n_candidates >= k:
                                road_topk = set(road_order[:k])
                                eu_topk = set(eu_order[:k])
                                overlap = len(road_topk & eu_topk)
                                topk_overlap_5 += overlap / k
                                topk_count += 1
                
                files_processed += 1
                
            except Exception as e:
                continue
        
        if max_files is not None and files_processed >= max_files:
            break
    
    if not all_ratios:
        return None, []
    
    ratios = np.array(all_ratios)
    node_counts = np.array(visible_node_counts)
    edge_counts = np.array(visible_edge_counts)
    
    stats = {
        'avg_nodes': np.mean(node_counts),
        'avg_edges': np.mean(edge_counts),
        'top5_feasible': np.mean(node_counts >= 6) * 100,
        'median_ratio': np.median(ratios),
        'mean_ratio': np.mean(ratios),
        'pct_lt_1.05': np.mean(ratios < 1.05) * 100,
        'pct_lt_1.1': np.mean(ratios < 1.1) * 100,
        'pct_lt_1.2': np.mean(ratios < 1.2) * 100,
        'pct_ge_1.5': np.mean(ratios >= 1.5) * 100,
        'pct_ge_2.0': np.mean(ratios >= 2.0) * 100,
        'top5_overlap': topk_overlap_5 / topk_count * 100 if topk_count > 0 else 0,
        'spearman': np.mean(spearman_scores) * 100 if spearman_scores else 0,
        'pairwise_acc': np.mean(pairwise_scores) * 100 if pairwise_scores else 0,
        'total_edges': len(ratios),
        'total_queries': total_queries,
    }
    
    return stats, all_ratios


if __name__ == '__main__':
    # Skip full analysis, just run ROI comparison
    import sys
    
    args_dict = {}
    for i, arg in enumerate(sys.argv[1:]):
        if arg.startswith('--'):
            key = arg[2:]
            if i + 2 <= len(sys.argv[1:]) and not sys.argv[i + 2].startswith('--'):
                args_dict[key] = sys.argv[i + 2]
    
    dataset_root = args_dict.get('dataset_root', DEFAULT_DATASET_ROOT)
    
    # Run ROI comparison analysis
    analyze_roi_comparison(dataset_root, max_files=10)
