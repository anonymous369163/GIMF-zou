#!/usr/bin/env python3
"""
域偏移诊断脚本 V2 - 条件分布分析

改进点：
1. 条件分布分析：在相同欧氏距离下，比较 detour 分布
2. 残差分析：拟合 Euclidean → GT 的基准模型，比较残差
3. "混淆对"分析：欧氏相近但 GT 差异大的边，train/val 比例
4. SatDINO 特征分布分析（可选）

核心问题：
"给定相同的欧氏距离，训练集和验证集的实际路网距离分布是否一致？"
如果不一致，说明路网拓扑/复杂度不同，这才是真正的域偏移。
"""

import os
import sys
import glob
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy import stats
from collections import defaultdict

# Setup path
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from MOTSProblemDef import MultiDatasetLoader
from roi_patch_modules import pairwise_euclidean, find_visible_nodes_in_roi
from utils_pretrain import (
    compute_log_detour,
    get_selected_regions,
    build_datasets_with_random_split,
    build_visible_edges_for_batch,
    gather_edge_values,
)


def sample_edge_data(loader, num_samples, args):
    """采样边数据，返回详细的边信息"""
    all_data = {
        'euclid': [],
        'gt_dist': [],
        'log_detour': [],
        'detour_ratio': [],
        'src_coord': [],
        'dst_coord': [],
    }
    
    for i in range(num_samples):
        problems, dist_matrix, euclid_dist, basemap_path, _, _, dataset_name = \
            loader.sample_batch(args.batch_size)
        
        coords = problems
        dist_mat = dist_matrix
        
        if euclid_dist is None:
            eu = pairwise_euclidean(coords)
        else:
            eu = euclid_dist
        
        log_detour = compute_log_detour(dist_mat, eu)
        
        src, dst, edge_valid = build_visible_edges_for_batch(
            coords, eu,
            roi_size=args.roi_size,
            img_size=args.img_size,
            max_edges_per_sample=args.max_edges_per_sample,
            require_mutual_visibility=True,
        )
        
        log_detour_edges = gather_edge_values(log_detour, src, dst)
        eu_edges = gather_edge_values(eu, src, dst)
        gt_edges = gather_edge_values(dist_mat, src, dst)
        
        for b in range(args.batch_size):
            valid_mask = edge_valid[b]
            if valid_mask.sum() > 0:
                all_data['euclid'].extend(eu_edges[b][valid_mask].numpy())
                all_data['gt_dist'].extend(gt_edges[b][valid_mask].numpy())
                all_data['log_detour'].extend(log_detour_edges[b][valid_mask].numpy())
                
                # Detour ratio
                ratio = (gt_edges[b][valid_mask] / eu_edges[b][valid_mask]).numpy()
                all_data['detour_ratio'].extend(ratio)
                
                # 源和目标坐标
                src_coords = coords[b, src[b][valid_mask]].numpy()
                dst_coords = coords[b, dst[b][valid_mask]].numpy()
                all_data['src_coord'].extend(src_coords)
                all_data['dst_coord'].extend(dst_coords)
    
    for key in all_data:
        all_data[key] = np.array(all_data[key])
    
    return all_data


def analyze_conditional_distribution(train_data, val_data, num_bins=10):
    """
    条件分布分析：在相同欧氏距离区间内，比较 detour 分布
    
    这是关键分析：控制欧氏距离后，看 detour 的差异
    """
    print("\n" + "=" * 80)
    print("条件分布分析：P(log_detour | euclidean_distance)")
    print("=" * 80)
    print("\n问题：在相同欧氏距离下，训练集和验证集的 detour 是否一致？")
    
    # 合并数据确定 bins
    all_euclid = np.concatenate([train_data['euclid'], val_data['euclid']])
    bin_edges = np.percentile(all_euclid, np.linspace(0, 100, num_bins + 1))
    bin_edges[-1] += 0.001  # 确保最大值被包含
    
    results = []
    
    print(f"\n{'Euclid Range':<25} {'Train Mean':<12} {'Val Mean':<12} {'Diff':<10} {'Diff%':<10} {'KS p-val':<12} {'Status'}")
    print("-" * 100)
    
    for i in range(num_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        
        # 筛选该区间的数据
        train_mask = (train_data['euclid'] >= low) & (train_data['euclid'] < high)
        val_mask = (val_data['euclid'] >= low) & (val_data['euclid'] < high)
        
        train_detour = train_data['log_detour'][train_mask]
        val_detour = val_data['log_detour'][val_mask]
        
        if len(train_detour) < 50 or len(val_detour) < 50:
            continue
        
        # 计算统计量
        train_mean = np.mean(train_detour)
        val_mean = np.mean(val_detour)
        diff = val_mean - train_mean
        diff_pct = diff / train_mean * 100 if train_mean != 0 else 0
        
        # KS 检验
        ks_stat, ks_pval = stats.ks_2samp(train_detour, val_detour)
        
        # 判断状态
        if abs(diff_pct) > 15 and ks_pval < 0.01:
            status = "🚨 SHIFT"
        elif abs(diff_pct) > 8 or ks_pval < 0.01:
            status = "⚠️  WARN"
        else:
            status = "✅ OK"
        
        results.append({
            'bin': (low, high),
            'train_mean': train_mean,
            'val_mean': val_mean,
            'diff_pct': diff_pct,
            'ks_pval': ks_pval,
            'status': status,
            'train_count': len(train_detour),
            'val_count': len(val_detour),
        })
        
        bin_str = f"[{low:.3f}, {high:.3f})"
        print(f"{bin_str:<25} {train_mean:>11.4f} {val_mean:>11.4f} {diff:>9.4f} {diff_pct:>9.1f}% {ks_pval:>11.2e} {status}")
    
    # 汇总
    print("\n[汇总]")
    shift_count = sum(1 for r in results if "SHIFT" in r['status'])
    warn_count = sum(1 for r in results if "WARN" in r['status'])
    ok_count = sum(1 for r in results if "OK" in r['status'])
    
    print(f"  域偏移区间: {shift_count}/{len(results)}")
    print(f"  警告区间: {warn_count}/{len(results)}")
    print(f"  正常区间: {ok_count}/{len(results)}")
    
    avg_diff_pct = np.mean([abs(r['diff_pct']) for r in results])
    print(f"  平均条件偏差: {avg_diff_pct:.2f}%")
    
    if shift_count >= 3 or avg_diff_pct > 10:
        print("\n  🚨 检测到明显的条件域偏移！")
        print("     这意味着：在相同欧氏距离下，验证集的路网更'绕'或更'直'")
        print("     这才是真正影响模型泛化的域偏移")
    elif warn_count >= 3 or avg_diff_pct > 5:
        print("\n  ⚠️  检测到轻度条件域偏移")
    else:
        print("\n  ✅ 条件分布基本一致，域偏移不严重")
    
    return results


def analyze_residuals(train_data, val_data):
    """
    残差分析：拟合简单的 Euclidean → log_detour 模型，比较残差
    
    思路：
    1. 用训练集拟合 log_detour = f(euclid)
    2. 在 train 和 val 上计算残差
    3. 如果 val 残差明显更大或有偏，说明路网特性不同
    """
    print("\n" + "=" * 80)
    print("残差分析：拟合基准模型后的偏差")
    print("=" * 80)
    
    # 用训练集拟合简单的多项式模型
    # log_detour ≈ a * euclid + b
    train_eu = train_data['euclid']
    train_ld = train_data['log_detour']
    
    # 线性拟合
    coeffs = np.polyfit(train_eu, train_ld, deg=2)
    poly = np.poly1d(coeffs)
    
    # 计算训练集残差
    train_pred = poly(train_eu)
    train_residuals = train_ld - train_pred
    
    # 计算验证集残差
    val_eu = val_data['euclid']
    val_ld = val_data['log_detour']
    val_pred = poly(val_eu)
    val_residuals = val_ld - val_pred
    
    print(f"\n基准模型: log_detour = {coeffs[0]:.4f}*eu^2 + {coeffs[1]:.4f}*eu + {coeffs[2]:.4f}")
    print(f"(使用训练集拟合)")
    
    print(f"\n残差统计:")
    print(f"{'指标':<20} {'训练集':<15} {'验证集':<15} {'差异':<15}")
    print("-" * 65)
    
    train_rmse = np.sqrt(np.mean(train_residuals ** 2))
    val_rmse = np.sqrt(np.mean(val_residuals ** 2))
    rmse_diff = (val_rmse - train_rmse) / train_rmse * 100
    print(f"{'RMSE':<20} {train_rmse:>14.4f} {val_rmse:>14.4f} {rmse_diff:>14.1f}%")
    
    train_mae = np.mean(np.abs(train_residuals))
    val_mae = np.mean(np.abs(val_residuals))
    mae_diff = (val_mae - train_mae) / train_mae * 100
    print(f"{'MAE':<20} {train_mae:>14.4f} {val_mae:>14.4f} {mae_diff:>14.1f}%")
    
    train_bias = np.mean(train_residuals)
    val_bias = np.mean(val_residuals)
    print(f"{'Bias (Mean)':<20} {train_bias:>14.4f} {val_bias:>14.4f} {val_bias - train_bias:>14.4f}")
    
    # KS 检验残差分布
    ks_stat, ks_pval = stats.ks_2samp(train_residuals, val_residuals)
    print(f"\n残差分布 KS 检验: p = {ks_pval:.2e}")
    
    # 判断
    print("\n[诊断]")
    if val_rmse / train_rmse > 1.2:
        print(f"  🚨 验证集 RMSE 高 {rmse_diff:.1f}%，模型在验证集上预测更差")
        print(f"     可能原因：验证集路网复杂度与训练集不同")
    elif val_rmse / train_rmse > 1.1:
        print(f"  ⚠️  验证集 RMSE 略高 {rmse_diff:.1f}%")
    else:
        print(f"  ✅ 训练集和验证集残差相近，基准模型泛化良好")
    
    if abs(val_bias) > 0.05:
        print(f"  🚨 验证集有系统偏差 (bias={val_bias:.4f})")
        if val_bias > 0:
            print(f"     验证集的实际距离普遍比预测更大（路更绕）")
        else:
            print(f"     验证集的实际距离普遍比预测更小（路更直）")
    
    return {
        'train_rmse': train_rmse,
        'val_rmse': val_rmse,
        'train_bias': train_bias,
        'val_bias': val_bias,
        'ks_pval': ks_pval,
    }


def analyze_confusing_pairs(train_data, val_data, eu_epsilon=0.02, gt_delta=0.15):
    """
    "混淆对"分析：欧氏距离相近但 GT 距离差异大的边
    
    这些边是模型最难预测的：
    - 两条边的欧氏距离几乎相同
    - 但实际路网距离差异很大
    
    如果验证集中这类边的比例更高，说明验证集更"难"
    """
    print("\n" + "=" * 80)
    print(f"'混淆对'分析 (eu_epsilon={eu_epsilon}, gt_delta={gt_delta})")
    print("=" * 80)
    print("\n定义：两条边欧氏距离相近 (|eu_i - eu_j| < epsilon)")
    print(f"      但实际距离差异大 (|gt_i - gt_j| > delta)")
    print("这类边是模型最难学习的'困难样本'")
    
    def count_confusing_pairs(data, max_pairs=10000):
        """统计数据中的混淆对数量"""
        eu = data['euclid']
        gt = data['gt_dist']
        n = len(eu)
        
        if n > 5000:
            # 随机采样以加速
            idx = np.random.choice(n, 5000, replace=False)
            eu = eu[idx]
            gt = gt[idx]
            n = 5000
        
        confusing_count = 0
        total_pairs = 0
        
        # 使用向量化计算
        eu_diff = np.abs(eu[:, None] - eu[None, :])
        gt_diff = np.abs(gt[:, None] - gt[None, :])
        
        # 只看上三角（避免重复）
        triu_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        
        confusing_mask = (eu_diff < eu_epsilon) & (gt_diff > gt_delta) & triu_mask
        confusing_count = confusing_mask.sum()
        
        # 总对数（相似欧氏距离的）
        similar_eu_mask = (eu_diff < eu_epsilon) & triu_mask
        similar_count = similar_eu_mask.sum()
        
        return confusing_count, similar_count
    
    train_confusing, train_similar = count_confusing_pairs(train_data)
    val_confusing, val_similar = count_confusing_pairs(val_data)
    
    train_ratio = train_confusing / train_similar * 100 if train_similar > 0 else 0
    val_ratio = val_confusing / val_similar * 100 if val_similar > 0 else 0
    
    print(f"\n{'数据集':<15} {'混淆对数量':<15} {'相似欧氏对数':<15} {'混淆比例':<15}")
    print("-" * 60)
    print(f"{'训练集':<15} {train_confusing:>14} {train_similar:>14} {train_ratio:>13.2f}%")
    print(f"{'验证集':<15} {val_confusing:>14} {val_similar:>14} {val_ratio:>13.2f}%")
    
    ratio_diff = val_ratio - train_ratio
    print(f"\n混淆比例差异: {ratio_diff:+.2f}%")
    
    if ratio_diff > 5:
        print("  🚨 验证集'混淆对'比例明显更高！")
        print("     这意味着验证集中有更多'欧氏距离相近但实际距离不同'的边")
        print("     模型在验证集上面临更大的预测难度")
    elif ratio_diff > 2:
        print("  ⚠️  验证集'混淆对'比例略高")
    elif ratio_diff < -2:
        print("  ℹ️  训练集'混淆对'比例更高（验证集可能更简单）")
    else:
        print("  ✅ 训练集和验证集的'混淆对'比例相近")
    
    return {
        'train_confusing': train_confusing,
        'val_confusing': val_confusing,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
    }


def analyze_detour_by_distance_ranges(train_data, val_data):
    """
    按欧氏距离分组，详细比较 detour ratio 的分布
    
    关键问题：短边和长边的 detour 特性是否在 train/val 间一致？
    """
    print("\n" + "=" * 80)
    print("按距离分组的 Detour Ratio 分析")
    print("=" * 80)
    
    # 定义距离范围
    ranges = [
        (0.0, 0.10, "Very Short"),
        (0.10, 0.15, "Short"),
        (0.15, 0.20, "Medium-Short"),
        (0.20, 0.25, "Medium"),
        (0.25, 0.35, "Medium-Long"),
        (0.35, 1.0, "Long"),
    ]
    
    print(f"\n{'Distance Range':<20} {'Train Ratio':<15} {'Val Ratio':<15} {'Diff':<10} {'Interpretation'}")
    print("-" * 80)
    
    for low, high, name in ranges:
        train_mask = (train_data['euclid'] >= low) & (train_data['euclid'] < high)
        val_mask = (val_data['euclid'] >= low) & (val_data['euclid'] < high)
        
        train_ratio = train_data['detour_ratio'][train_mask]
        val_ratio = val_data['detour_ratio'][val_mask]
        
        if len(train_ratio) < 30 or len(val_ratio) < 30:
            continue
        
        # 使用中位数（更稳健）
        train_median = np.median(train_ratio)
        val_median = np.median(val_ratio)
        diff = val_median - train_median
        diff_pct = diff / train_median * 100 if train_median > 0 else 0
        
        if abs(diff_pct) > 10:
            interp = "🚨 Val roads more winding" if diff > 0 else "🚨 Val roads more direct"
        elif abs(diff_pct) > 5:
            interp = "⚠️  Slight difference"
        else:
            interp = "✅ Similar"
        
        range_str = f"{name} [{low:.2f}, {high:.2f})"
        print(f"{range_str:<20} {train_median:>14.3f} {val_median:>14.3f} {diff_pct:>9.1f}% {interp}")
    
    return None


def plot_conditional_distributions(train_data, val_data, save_dir):
    """可视化条件分布对比"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Scatter plot: Euclidean vs Log-Detour (Train vs Val)
    ax = axes[0, 0]
    ax.scatter(train_data['euclid'][:5000], train_data['log_detour'][:5000], 
               alpha=0.3, s=5, c='blue', label='Train')
    ax.scatter(val_data['euclid'][:5000], val_data['log_detour'][:5000], 
               alpha=0.3, s=5, c='red', label='Val')
    ax.set_xlabel('Euclidean Distance')
    ax.set_ylabel('Log-Detour')
    ax.set_title('Euclidean vs Log-Detour', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Binned mean comparison
    ax = axes[0, 1]
    bins = np.linspace(0.05, 0.35, 20)
    train_means, val_means, bin_centers = [], [], []
    
    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        train_mask = (train_data['euclid'] >= low) & (train_data['euclid'] < high)
        val_mask = (val_data['euclid'] >= low) & (val_data['euclid'] < high)
        
        if train_mask.sum() > 20 and val_mask.sum() > 20:
            train_means.append(train_data['log_detour'][train_mask].mean())
            val_means.append(val_data['log_detour'][val_mask].mean())
            bin_centers.append((low + high) / 2)
    
    ax.plot(bin_centers, train_means, 'b-o', label='Train', linewidth=2, markersize=6)
    ax.plot(bin_centers, val_means, 'r-o', label='Val', linewidth=2, markersize=6)
    ax.set_xlabel('Euclidean Distance (bin center)')
    ax.set_ylabel('Mean Log-Detour')
    ax.set_title('Conditional Mean: E[log_detour | euclid]', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Difference in conditional mean
    ax = axes[0, 2]
    if len(train_means) > 0 and len(val_means) > 0:
        diff_means = np.array(val_means) - np.array(train_means)
        ax.bar(bin_centers, diff_means, width=bins[1] - bins[0], 
               color=['red' if d > 0 else 'blue' for d in diff_means], alpha=0.7)
        ax.axhline(0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Euclidean Distance (bin center)')
        ax.set_ylabel('Val Mean - Train Mean')
        ax.set_title('Conditional Mean Difference', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
    
    # 4. Detour Ratio by distance range
    ax = axes[1, 0]
    ranges = [(0.05, 0.15, 'Short'), (0.15, 0.25, 'Medium'), (0.25, 0.40, 'Long')]
    positions = [0.5, 1.5, 2.5]
    
    for idx, (low, high, name) in enumerate(ranges):
        train_mask = (train_data['euclid'] >= low) & (train_data['euclid'] < high)
        val_mask = (val_data['euclid'] >= low) & (val_data['euclid'] < high)
        
        train_ratio = train_data['detour_ratio'][train_mask]
        val_ratio = val_data['detour_ratio'][val_mask]
        
        # 去除极端值
        train_ratio = train_ratio[(train_ratio > 0.5) & (train_ratio < 10)]
        val_ratio = val_ratio[(val_ratio > 0.5) & (val_ratio < 10)]
        
        bp1 = ax.boxplot([train_ratio], positions=[positions[idx] - 0.2], widths=0.3,
                         patch_artist=True, boxprops=dict(facecolor='lightblue'))
        bp2 = ax.boxplot([val_ratio], positions=[positions[idx] + 0.2], widths=0.3,
                         patch_artist=True, boxprops=dict(facecolor='lightcoral'))
    
    ax.set_xticks(positions)
    ax.set_xticklabels(['Short\n[0.05,0.15)', 'Medium\n[0.15,0.25)', 'Long\n[0.25,0.40)'])
    ax.set_ylabel('Detour Ratio (GT/Euclidean)')
    ax.set_title('Detour Ratio by Distance Range', fontsize=12, fontweight='bold')
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Train', 'Val'], loc='upper right')
    ax.grid(alpha=0.3)
    
    # 5. Histogram of residuals
    ax = axes[1, 1]
    # Fit model on train
    coeffs = np.polyfit(train_data['euclid'], train_data['log_detour'], deg=2)
    poly = np.poly1d(coeffs)
    
    train_residuals = train_data['log_detour'] - poly(train_data['euclid'])
    val_residuals = val_data['log_detour'] - poly(val_data['euclid'])
    
    ax.hist(train_residuals, bins=50, alpha=0.6, label='Train', density=True, color='blue')
    ax.hist(val_residuals, bins=50, alpha=0.6, label='Val', density=True, color='red')
    ax.axvline(train_residuals.mean(), color='blue', linestyle='--', linewidth=2)
    ax.axvline(val_residuals.mean(), color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Residual (actual - predicted log_detour)')
    ax.set_ylabel('Density')
    ax.set_title('Residual Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 6. Summary stats
    ax = axes[1, 2]
    ax.axis('off')
    
    # Compute summary
    kl_div = 0.0  # placeholder
    train_mean = train_data['log_detour'].mean()
    val_mean = val_data['log_detour'].mean()
    
    summary_text = f"""
Domain Shift Diagnosis Summary (V2)

Marginal Statistics:
  Train log_detour mean: {train_mean:.4f}
  Val log_detour mean:   {val_mean:.4f}
  Difference: {(val_mean - train_mean) / train_mean * 100:+.2f}%

Residual Analysis:
  Train residual std: {train_residuals.std():.4f}
  Val residual std:   {val_residuals.std():.4f}
  Val bias: {val_residuals.mean():.4f}

Interpretation:
  - If Val bias > 0: Val roads are more winding
  - If Val residual std > Train: Val is more unpredictable
  - Large differences indicate domain shift

Recommendations:
  1. Check per-distance-range differences
  2. Monitor "confusing pairs" ratio
  3. Consider domain adaptation if shift is severe
    """
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'conditional_distribution_analysis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlots saved to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser("Domain Shift Diagnosis V2 - Conditional Analysis")
    
    # Dataset
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"])
    parser.add_argument("--npz_suffix", type=str, default="p20")
    
    # Sampling
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_train_samples", type=int, default=150)
    parser.add_argument("--num_val_samples", type=int, default=100)
    
    # ROI
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--roi_size", type=int, default=64)
    parser.add_argument("--max_edges_per_sample", type=int, default=100)
    
    # Output
    parser.add_argument("--save_dir", type=str, default="./domain_shift_analysis_v2")
    parser.add_argument("--seed", type=int, default=1234)
    
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    np.random.seed(args.seed)
    
    print("=" * 80)
    print("Domain Shift Diagnosis V2 - Conditional Distribution Analysis")
    print("=" * 80)
    print(f"\nKey Question: Given the same Euclidean distance,")
    print(f"              do train and val have the same detour distribution?")
    
    # Build datasets
    print("\nBuilding datasets...")
    regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)
    train_datasets, test_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix=args.npz_suffix
    )
    
    print(f"Train datasets: {len(train_datasets)}")
    print(f"Val datasets: {len(test_datasets)}")
    
    if len(test_datasets) == 0:
        test_datasets = train_datasets
    
    train_loader = MultiDatasetLoader(train_datasets, switch_interval=1)
    val_loader = MultiDatasetLoader(test_datasets, switch_interval=1)
    
    # Sample data
    print(f"\nSampling from training set ({args.num_train_samples} batches)...")
    train_data = sample_edge_data(train_loader, args.num_train_samples, args)
    print(f"  Total edges: {len(train_data['euclid'])}")
    
    print(f"Sampling from validation set ({args.num_val_samples} batches)...")
    val_data = sample_edge_data(val_loader, args.num_val_samples, args)
    print(f"  Total edges: {len(val_data['euclid'])}")
    
    # Run analyses
    conditional_results = analyze_conditional_distribution(train_data, val_data)
    residual_results = analyze_residuals(train_data, val_data)
    confusing_results = analyze_confusing_pairs(train_data, val_data)
    analyze_detour_by_distance_ranges(train_data, val_data)
    
    # Generate plots
    print("\nGenerating visualizations...")
    plot_conditional_distributions(train_data, val_data, args.save_dir)
    
    # Final summary
    print("\n" + "=" * 80)
    print("FINAL DIAGNOSIS")
    print("=" * 80)
    
    # Compute overall score
    score = 0
    reasons = []
    
    # 1. Conditional distribution shift
    avg_cond_diff = np.mean([abs(r['diff_pct']) for r in conditional_results])
    if avg_cond_diff > 10:
        score += 3
        reasons.append(f"Conditional mean diff {avg_cond_diff:.1f}% > 10%")
    elif avg_cond_diff > 5:
        score += 1
        reasons.append(f"Conditional mean diff {avg_cond_diff:.1f}% (5-10%)")
    
    # 2. Residual bias
    if abs(residual_results['val_bias']) > 0.05:
        score += 2
        reasons.append(f"Val bias {residual_results['val_bias']:.4f} (systematically off)")
    
    # 3. Residual variance increase
    rmse_increase = (residual_results['val_rmse'] - residual_results['train_rmse']) / residual_results['train_rmse'] * 100
    if rmse_increase > 15:
        score += 2
        reasons.append(f"Val RMSE {rmse_increase:.1f}% higher")
    elif rmse_increase > 8:
        score += 1
        reasons.append(f"Val RMSE {rmse_increase:.1f}% higher")
    
    # 4. Confusing pairs ratio
    ratio_diff = confusing_results['val_ratio'] - confusing_results['train_ratio']
    if ratio_diff > 5:
        score += 2
        reasons.append(f"Val has {ratio_diff:.1f}% more confusing pairs")
    
    print(f"\nConditional Domain Shift Score: {score}/10")
    
    if reasons:
        print("\nEvidence:")
        for r in reasons:
            print(f"  - {r}")
    
    if score >= 6:
        print("\n🚨 SIGNIFICANT CONDITIONAL DOMAIN SHIFT DETECTED!")
        print("\nThis means: Even controlling for Euclidean distance,")
        print("            val set has different road network characteristics.")
        print("\nThis is likely a MAJOR cause of train↓ val↑")
    elif score >= 3:
        print("\n⚠️  MODERATE conditional domain shift")
        print("\nThis contributes to train↓ val↑, but may not be the only cause")
    else:
        print("\n✅ Conditional domain shift is MINIMAL")
        print("\nThe train↓ val↑ problem is likely due to:")
        print("  1. Overfitting (insufficient regularization)")
        print("  2. Training too long")
        print("  3. Model capacity issues")
    
    print(f"\nAnalysis complete! Results saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
