#!/usr/bin/env python3
"""
Detour 变异性分析 & 图像特征相关性分析

核心问题：
1. 在相同欧氏距离下，detour（曲折度）的变异性有多大？
2. 如果变异性大，图像特征（SatDINO）能否解释这种变异？

如果变异性小 → 欧氏距离就够了，背景图没用
如果变异性大但图像无法解释 → 图像特征没有捕获路网信息
如果变异性大且图像能解释 → 图像特征是有价值的
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import argparse

# Setup path
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from MOTSProblemDef import MultiDatasetLoader
from roi_patch_modules import pairwise_euclidean
from utils_pretrain import (
    compute_log_detour,
    get_selected_regions,
    build_datasets_with_random_split,
    build_visible_edges_for_batch,
    gather_edge_values,
)


def sample_data_with_features(loader, num_samples, args):
    """采样数据，包括 SatDINO 特征"""
    all_data = {
        'euclid': [],
        'gt_dist': [],
        'log_detour': [],
        'detour_ratio': [],
        'src_coord': [],
        'dst_coord': [],
        'satdino_src': [],  # 源节点位置的 SatDINO 特征
        'satdino_dst': [],  # 目标节点位置的 SatDINO 特征
        'satdino_edge': [], # 边的 SatDINO 特征（两端均值或拼接）
    }
    
    for i in range(num_samples):
        problems, dist_matrix, euclid_dist, basemap_path, _, satdino_fmap_path, dataset_name = \
            loader.sample_batch(args.batch_size)
        
        coords = problems
        dist_mat = dist_matrix
        
        if euclid_dist is None:
            eu = pairwise_euclidean(coords)
        else:
            eu = euclid_dist
        
        log_detour = compute_log_detour(dist_mat, eu)
        
        # Load SatDINO feature map
        satdino_fmap = None
        if satdino_fmap_path is not None:
            try:
                fmap = np.load(satdino_fmap_path)  # (384, 14, 14)
                satdino_fmap = torch.tensor(fmap, dtype=torch.float32)
            except Exception as e:
                pass
        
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
            if valid_mask.sum() == 0:
                continue
            
            all_data['euclid'].extend(eu_edges[b][valid_mask].numpy())
            all_data['gt_dist'].extend(gt_edges[b][valid_mask].numpy())
            all_data['log_detour'].extend(log_detour_edges[b][valid_mask].numpy())
            
            ratio = (gt_edges[b][valid_mask] / eu_edges[b][valid_mask]).numpy()
            all_data['detour_ratio'].extend(ratio)
            
            src_coords = coords[b, src[b][valid_mask]].numpy()
            dst_coords = coords[b, dst[b][valid_mask]].numpy()
            all_data['src_coord'].extend(src_coords)
            all_data['dst_coord'].extend(dst_coords)
            
            # Extract SatDINO features at node positions
            if satdino_fmap is not None:
                fmap_size = satdino_fmap.shape[-1]  # 14
                
                for e_idx in range(valid_mask.sum()):
                    src_c = src_coords[e_idx]  # (2,) in [0, 1]
                    dst_c = dst_coords[e_idx]
                    
                    # Convert to feature map coordinates
                    src_fmap_y = int(src_c[0] * (fmap_size - 1))
                    src_fmap_x = int(src_c[1] * (fmap_size - 1))
                    dst_fmap_y = int(dst_c[0] * (fmap_size - 1))
                    dst_fmap_x = int(dst_c[1] * (fmap_size - 1))
                    
                    # Clamp to valid range
                    src_fmap_y = np.clip(src_fmap_y, 0, fmap_size - 1)
                    src_fmap_x = np.clip(src_fmap_x, 0, fmap_size - 1)
                    dst_fmap_y = np.clip(dst_fmap_y, 0, fmap_size - 1)
                    dst_fmap_x = np.clip(dst_fmap_x, 0, fmap_size - 1)
                    
                    # Get features
                    src_feat = satdino_fmap[:, src_fmap_y, src_fmap_x].numpy()  # (384,)
                    dst_feat = satdino_fmap[:, dst_fmap_y, dst_fmap_x].numpy()
                    
                    all_data['satdino_src'].append(src_feat)
                    all_data['satdino_dst'].append(dst_feat)
                    all_data['satdino_edge'].append((src_feat + dst_feat) / 2)  # 均值
            else:
                # No SatDINO features available
                for _ in range(valid_mask.sum()):
                    all_data['satdino_src'].append(None)
                    all_data['satdino_dst'].append(None)
                    all_data['satdino_edge'].append(None)
    
    # Convert to arrays
    for key in ['euclid', 'gt_dist', 'log_detour', 'detour_ratio']:
        all_data[key] = np.array(all_data[key])
    
    all_data['src_coord'] = np.array(all_data['src_coord'])
    all_data['dst_coord'] = np.array(all_data['dst_coord'])
    
    # Convert SatDINO features, handling None values
    valid_satdino = [f for f in all_data['satdino_edge'] if f is not None]
    if len(valid_satdino) > 0:
        all_data['satdino_edge'] = np.array(valid_satdino)
        all_data['satdino_src'] = np.array([f for f in all_data['satdino_src'] if f is not None])
        all_data['satdino_dst'] = np.array([f for f in all_data['satdino_dst'] if f is not None])
        all_data['has_satdino'] = True
    else:
        all_data['has_satdino'] = False
    
    return all_data


def analyze_detour_variability(data, num_bins=15):
    """
    分析问题1：在相同欧氏距离下，detour 的变异性有多大？
    """
    print("\n" + "=" * 80)
    print("问题1：相同欧氏距离下，Detour（曲折度）的变异性有多大？")
    print("=" * 80)
    print("\n如果变异性小：欧氏距离就够了，背景图没用")
    print("如果变异性大：需要额外信息（如图像特征）来预测")
    
    euclid = data['euclid']
    detour_ratio = data['detour_ratio']
    log_detour = data['log_detour']
    
    # 按欧氏距离分组
    bin_edges = np.percentile(euclid, np.linspace(0, 100, num_bins + 1))
    bin_edges[-1] += 0.001
    
    results = []
    
    print(f"\n{'Euclid Range':<22} {'Count':<10} {'Mean':<10} {'Std':<10} {'CV%':<10} {'IQR':<10} {'Min-Max Range'}")
    print("-" * 100)
    
    for i in range(num_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (euclid >= low) & (euclid < high)
        
        if mask.sum() < 50:
            continue
        
        dr = detour_ratio[mask]
        
        mean_dr = np.mean(dr)
        std_dr = np.std(dr)
        cv = (std_dr / mean_dr) * 100  # 变异系数 (Coefficient of Variation)
        q25, q75 = np.percentile(dr, [25, 75])
        iqr = q75 - q25
        dr_min, dr_max = np.min(dr), np.max(dr)
        
        results.append({
            'bin': (low, high),
            'count': mask.sum(),
            'mean': mean_dr,
            'std': std_dr,
            'cv': cv,
            'iqr': iqr,
            'range': dr_max - dr_min,
        })
        
        bin_str = f"[{low:.3f}, {high:.3f})"
        print(f"{bin_str:<22} {mask.sum():<10} {mean_dr:<10.3f} {std_dr:<10.3f} {cv:<10.1f} {iqr:<10.3f} [{dr_min:.2f}, {dr_max:.2f}]")
    
    # 总体统计（过滤 NaN）
    valid_cvs = [r['cv'] for r in results if not np.isnan(r['cv'])]
    valid_stds = [r['std'] for r in results if not np.isnan(r['std'])]
    valid_iqrs = [r['iqr'] for r in results if not np.isnan(r['iqr'])]
    
    avg_cv = np.mean(valid_cvs) if valid_cvs else 0
    avg_std = np.mean(valid_stds) if valid_stds else 0
    avg_iqr = np.mean(valid_iqrs) if valid_iqrs else 0
    
    print(f"\n[变异性总结]")
    print(f"  平均变异系数 (CV): {avg_cv:.1f}%")
    print(f"  平均标准差: {avg_std:.3f}")
    print(f"  平均 IQR: {avg_iqr:.3f}")
    
    # 过滤 NaN/Inf 后进行回归
    valid_mask = np.isfinite(euclid) & np.isfinite(detour_ratio)
    euclid_clean = euclid[valid_mask]
    detour_ratio_clean = detour_ratio[valid_mask]
    
    # 计算 "欧氏距离能解释多少 detour 的方差"
    # R² 从简单线性回归：detour_ratio ~ euclid
    reg = LinearRegression()
    reg.fit(euclid_clean.reshape(-1, 1), detour_ratio_clean)
    pred = reg.predict(euclid_clean.reshape(-1, 1))
    r2_euclid = r2_score(detour_ratio_clean, pred)
    
    # 多项式回归
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=3)
    euclid_poly = poly.fit_transform(euclid_clean.reshape(-1, 1))
    reg_poly = LinearRegression()
    reg_poly.fit(euclid_poly, detour_ratio_clean)
    pred_poly = reg_poly.predict(euclid_poly)
    r2_poly = r2_score(detour_ratio_clean, pred_poly)
    
    print(f"\n[欧氏距离能解释多少变异？]")
    print(f"  线性回归 R²: {r2_euclid:.4f} ({r2_euclid*100:.1f}% 的变异被欧氏距离解释)")
    print(f"  多项式回归(deg=3) R²: {r2_poly:.4f} ({r2_poly*100:.1f}%)")
    print(f"  剩余无法解释的变异: {(1-r2_poly)*100:.1f}%")
    
    if avg_cv > 30:
        print(f"\n  🚨 变异性很大！(CV={avg_cv:.1f}% > 30%)")
        print(f"     相同欧氏距离下，detour 差异很大")
        print(f"     → 需要额外信息（如图像特征）来预测")
    elif avg_cv > 15:
        print(f"\n  ⚠️  变异性中等 (CV={avg_cv:.1f}%)")
        print(f"     图像特征可能有一定价值")
    else:
        print(f"\n  ✅ 变异性较小 (CV={avg_cv:.1f}% < 15%)")
        print(f"     欧氏距离可能就够了")
    
    if (1 - r2_poly) > 0.3:
        print(f"\n  🔥 {(1-r2_poly)*100:.1f}% 的变异无法被欧氏距离解释")
        print(f"     这部分变异来自路网拓扑/复杂度")
        print(f"     图像特征有潜力捕获这些信息！")
    
    return results, r2_euclid, r2_poly


def analyze_confusing_pairs_features(data, eu_epsilon=0.02, gt_delta=0.2, max_pairs=5000):
    """
    分析"混淆对"的特征差异
    
    混淆对：欧氏距离相近，但 detour 差异大的边
    如果这些边的 SatDINO 特征也不同，说明图像能区分它们
    """
    print("\n" + "=" * 80)
    print("问题2：'混淆对'的 SatDINO 特征是否不同？")
    print("=" * 80)
    print(f"\n混淆对定义：|eu_i - eu_j| < {eu_epsilon}, |detour_i - detour_j| > {gt_delta}")
    print("如果混淆对的 SatDINO 特征差异大 → 图像能区分它们 → 图像特征有用")
    print("如果混淆对的 SatDINO 特征相似 → 图像无法区分 → 图像特征可能没用")
    
    if not data['has_satdino']:
        print("\n⚠️  没有 SatDINO 特征，跳过此分析")
        return None
    
    euclid = data['euclid']
    detour_ratio = data['detour_ratio']
    satdino = data['satdino_edge']
    
    # 确保数据长度一致
    n = min(len(euclid), len(satdino))
    if n > max_pairs:
        idx = np.random.choice(n, max_pairs, replace=False)
        euclid = euclid[idx]
        detour_ratio = detour_ratio[idx]
        satdino = satdino[idx]
        n = max_pairs
    else:
        euclid = euclid[:n]
        detour_ratio = detour_ratio[:n]
        satdino = satdino[:n]
    
    print(f"\n分析 {n} 条边...")
    
    # 找混淆对
    confusing_pairs = []
    similar_pairs = []  # 欧氏相近且 detour 也相近的对（对照组）
    
    # 采样策略：随机采样边对
    num_samples = min(500000, n * (n - 1) // 2)
    sampled = 0
    
    for _ in range(num_samples):
        i, j = np.random.randint(0, n, 2)
        if i == j:
            continue
        
        eu_diff = abs(euclid[i] - euclid[j])
        dr_diff = abs(detour_ratio[i] - detour_ratio[j])
        
        if eu_diff < eu_epsilon:
            feat_diff = np.linalg.norm(satdino[i] - satdino[j])
            
            if dr_diff > gt_delta:
                confusing_pairs.append({
                    'eu_diff': eu_diff,
                    'dr_diff': dr_diff,
                    'feat_diff': feat_diff,
                })
            elif dr_diff < gt_delta / 3:  # 对照组：detour 也相近
                similar_pairs.append({
                    'eu_diff': eu_diff,
                    'dr_diff': dr_diff,
                    'feat_diff': feat_diff,
                })
        
        sampled += 1
        if len(confusing_pairs) >= 10000 and len(similar_pairs) >= 10000:
            break
    
    print(f"\n找到混淆对: {len(confusing_pairs)}")
    print(f"找到相似对（对照组）: {len(similar_pairs)}")
    
    if len(confusing_pairs) < 100 or len(similar_pairs) < 100:
        print("⚠️  样本太少，无法得出可靠结论")
        return None
    
    # 比较特征差异
    confusing_feat_diffs = np.array([p['feat_diff'] for p in confusing_pairs])
    similar_feat_diffs = np.array([p['feat_diff'] for p in similar_pairs])
    
    print(f"\n[SatDINO 特征差异统计]")
    print(f"{'类型':<20} {'特征差异均值':<15} {'特征差异中位数':<15} {'特征差异std'}")
    print("-" * 65)
    print(f"{'混淆对':<20} {confusing_feat_diffs.mean():<15.4f} {np.median(confusing_feat_diffs):<15.4f} {confusing_feat_diffs.std():.4f}")
    print(f"{'相似对（对照）':<20} {similar_feat_diffs.mean():<15.4f} {np.median(similar_feat_diffs):<15.4f} {similar_feat_diffs.std():.4f}")
    
    # 统计检验
    ks_stat, ks_pval = stats.ks_2samp(confusing_feat_diffs, similar_feat_diffs)
    mw_stat, mw_pval = stats.mannwhitneyu(confusing_feat_diffs, similar_feat_diffs, alternative='greater')
    
    print(f"\n[统计检验: 混淆对的特征差异是否 > 相似对？]")
    print(f"  Mann-Whitney U (单侧): p = {mw_pval:.4e}")
    print(f"  KS 检验: p = {ks_pval:.4e}")
    
    # 计算效应量
    diff_ratio = confusing_feat_diffs.mean() / similar_feat_diffs.mean()
    print(f"\n  特征差异比值: {diff_ratio:.3f} (混淆对/相似对)")
    
    if diff_ratio > 1.2 and mw_pval < 0.01:
        print(f"\n  🎉 混淆对的 SatDINO 特征差异显著更大！(比值={diff_ratio:.2f})")
        print(f"     → 图像特征能区分'欧氏相近但 detour 不同'的边")
        print(f"     → 图像特征是有价值的！背景图有用！")
    elif diff_ratio > 1.1:
        print(f"\n  ⚠️  混淆对的特征差异略大 (比值={diff_ratio:.2f})")
        print(f"     图像特征可能有一定价值")
    else:
        print(f"\n  ❌ 混淆对和相似对的特征差异相近 (比值={diff_ratio:.2f})")
        print(f"     → 图像特征无法区分这些边")
        print(f"     → 背景图可能没有提供有用信息")
    
    return {
        'confusing_feat_mean': confusing_feat_diffs.mean(),
        'similar_feat_mean': similar_feat_diffs.mean(),
        'diff_ratio': diff_ratio,
        'mw_pval': mw_pval,
    }


def analyze_feature_detour_correlation(data):
    """
    分析 SatDINO 特征与 detour 的相关性
    
    使用 PCA 降维后的特征与 detour 的相关性
    """
    print("\n" + "=" * 80)
    print("问题3：SatDINO 特征与 Detour 的相关性")
    print("=" * 80)
    
    if not data['has_satdino']:
        print("\n⚠️  没有 SatDINO 特征，跳过此分析")
        return None
    
    from sklearn.decomposition import PCA
    
    satdino = data['satdino_edge']
    detour_ratio = data['detour_ratio']
    euclid = data['euclid']
    log_detour = data['log_detour']
    
    n = min(len(satdino), len(detour_ratio))
    satdino = satdino[:n]
    detour_ratio = detour_ratio[:n]
    euclid = euclid[:n]
    log_detour = log_detour[:n]
    
    # Filter NaN/Inf
    valid_mask = np.isfinite(log_detour) & np.isfinite(euclid) & np.isfinite(detour_ratio)
    satdino = satdino[valid_mask]
    detour_ratio = detour_ratio[valid_mask]
    euclid = euclid[valid_mask]
    log_detour = log_detour[valid_mask]
    n = len(log_detour)
    
    print(f"\n分析 {n} 条边的 SatDINO 特征 (维度: {satdino.shape[1]})")
    
    # PCA 降维
    pca = PCA(n_components=50)
    satdino_pca = pca.fit_transform(satdino)
    print(f"PCA 降维到 50 维，解释方差: {pca.explained_variance_ratio_.sum():.2%}")
    
    # 1. 特征与 log_detour 的线性回归
    reg = LinearRegression()
    reg.fit(satdino_pca, log_detour)
    pred = reg.predict(satdino_pca)
    r2_feat_only = r2_score(log_detour, pred)
    
    # 2. 特征 + 欧氏距离 与 log_detour 的回归
    X_combined = np.column_stack([satdino_pca, euclid])
    reg_combined = LinearRegression()
    reg_combined.fit(X_combined, log_detour)
    pred_combined = reg_combined.predict(X_combined)
    r2_combined = r2_score(log_detour, pred_combined)
    
    # 3. 仅欧氏距离
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=3)
    euclid_poly = poly.fit_transform(euclid.reshape(-1, 1))
    reg_euclid = LinearRegression()
    reg_euclid.fit(euclid_poly, log_detour)
    pred_euclid = reg_euclid.predict(euclid_poly)
    r2_euclid = r2_score(log_detour, pred_euclid)
    
    print(f"\n[R² 比较: 不同输入能解释多少 log_detour 的变异]")
    print(f"{'输入':<40} {'R²':<10} {'解释变异%'}")
    print("-" * 60)
    print(f"{'仅欧氏距离 (多项式)':<40} {r2_euclid:<10.4f} {r2_euclid*100:.1f}%")
    print(f"{'仅 SatDINO 特征 (PCA-50)':<40} {r2_feat_only:<10.4f} {r2_feat_only*100:.1f}%")
    print(f"{'欧氏距离 + SatDINO 特征':<40} {r2_combined:<10.4f} {r2_combined*100:.1f}%")
    
    improvement = r2_combined - r2_euclid
    print(f"\n[关键指标]")
    print(f"  SatDINO 额外贡献: {improvement*100:.2f}%")
    print(f"  (在欧氏距离基础上，SatDINO 额外解释了 {improvement*100:.2f}% 的变异)")
    
    if improvement > 0.05:
        print(f"\n  🎉 SatDINO 特征显著提升预测能力！(+{improvement*100:.1f}%)")
        print(f"     → 图像特征能捕获欧氏距离无法解释的路网信息")
        print(f"     → 背景图是有价值的！")
    elif improvement > 0.02:
        print(f"\n  ⚠️  SatDINO 特征有一定贡献 (+{improvement*100:.1f}%)")
        print(f"     图像特征有一定价值，但提升有限")
    else:
        print(f"\n  ❌ SatDINO 特征几乎没有额外贡献 (+{improvement*100:.1f}%)")
        print(f"     → 图像特征可能没有提供有用信息")
        print(f"     → 或者当前的特征提取/融合方式不够好")
    
    return {
        'r2_euclid': r2_euclid,
        'r2_feat_only': r2_feat_only,
        'r2_combined': r2_combined,
        'improvement': improvement,
    }


def plot_variability_analysis(data, save_dir):
    """可视化变异性分析"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    euclid = data['euclid']
    detour_ratio = data['detour_ratio']
    log_detour = data['log_detour']
    
    # Filter NaN/Inf
    valid_mask = np.isfinite(euclid) & np.isfinite(detour_ratio) & np.isfinite(log_detour)
    euclid = euclid[valid_mask]
    detour_ratio = detour_ratio[valid_mask]
    log_detour = log_detour[valid_mask]
    
    # 1. Scatter: Euclidean vs Detour Ratio
    ax = axes[0, 0]
    idx = np.random.choice(len(euclid), min(10000, len(euclid)), replace=False)
    ax.scatter(euclid[idx], detour_ratio[idx], alpha=0.2, s=5, c='blue')
    ax.set_xlabel('Euclidean Distance', fontsize=12)
    ax.set_ylabel('Detour Ratio (GT/Euclidean)', fontsize=12)
    ax.set_title('Euclidean vs Detour Ratio\n(High scatter = high variability)', fontsize=12, fontweight='bold')
    ax.set_ylim([0.8, 8])
    ax.grid(alpha=0.3)
    
    # Add regression line
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=2)
    eu_sorted = np.linspace(euclid.min(), euclid.max(), 100)
    eu_poly = poly.fit_transform(euclid.reshape(-1, 1))
    reg = LinearRegression().fit(eu_poly, detour_ratio)
    pred = reg.predict(poly.transform(eu_sorted.reshape(-1, 1)))
    ax.plot(eu_sorted, pred, 'r-', linewidth=2, label='Polynomial fit')
    ax.legend()
    
    # 2. Box plot by distance range
    ax = axes[0, 1]
    bins = np.percentile(euclid, [0, 20, 40, 60, 80, 100])
    bin_labels = [f'[{bins[i]:.2f}, {bins[i+1]:.2f})' for i in range(len(bins)-1)]
    bin_data = []
    for i in range(len(bins) - 1):
        mask = (euclid >= bins[i]) & (euclid < bins[i + 1])
        bin_data.append(detour_ratio[mask])
    
    bp = ax.boxplot(bin_data, labels=['Very\nShort', 'Short', 'Medium', 'Long', 'Very\nLong'],
                    patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax.set_xlabel('Euclidean Distance Range', fontsize=12)
    ax.set_ylabel('Detour Ratio', fontsize=12)
    ax.set_title('Detour Ratio Distribution by Distance\n(Large boxes = high variability)', fontsize=12, fontweight='bold')
    ax.set_ylim([0.8, 6])
    ax.grid(alpha=0.3, axis='y')
    
    # 3. CV (Coefficient of Variation) by distance
    ax = axes[1, 0]
    num_bins = 20
    bin_edges = np.percentile(euclid, np.linspace(0, 100, num_bins + 1))
    cvs = []
    centers = []
    for i in range(num_bins):
        mask = (euclid >= bin_edges[i]) & (euclid < bin_edges[i + 1])
        if mask.sum() > 30:
            dr = detour_ratio[mask]
            cv = np.std(dr) / np.mean(dr) * 100
            cvs.append(cv)
            centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
    
    ax.bar(centers, cvs, width=(centers[1] - centers[0]) * 0.8, color='steelblue', alpha=0.7)
    ax.axhline(30, color='red', linestyle='--', label='High variability (CV=30%)')
    ax.axhline(15, color='orange', linestyle='--', label='Moderate variability (CV=15%)')
    ax.set_xlabel('Euclidean Distance', fontsize=12)
    ax.set_ylabel('Coefficient of Variation (%)', fontsize=12)
    ax.set_title('Variability (CV) by Distance Range\n(Higher = more unpredictable)', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    
    # 4. Histogram of detour ratio
    ax = axes[1, 1]
    dr_clipped = detour_ratio[(detour_ratio > 0.9) & (detour_ratio < 6)]
    ax.hist(dr_clipped, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')
    ax.axvline(1.0, color='green', linestyle='--', linewidth=2, label='No detour (ratio=1)')
    ax.axvline(np.median(dr_clipped), color='red', linestyle='-', linewidth=2, 
               label=f'Median={np.median(dr_clipped):.2f}')
    ax.set_xlabel('Detour Ratio (GT/Euclidean)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Distribution of Detour Ratio\n(Wide spread = high variability)', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'detour_variability_analysis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlots saved to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser("Detour Variability & Feature Correlation Analysis")
    
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"])
    parser.add_argument("--npz_suffix", type=str, default="p20")
    
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_samples", type=int, default=200)
    
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--roi_size", type=int, default=64)
    parser.add_argument("--max_edges_per_sample", type=int, default=100)
    
    parser.add_argument("--save_dir", type=str, default="./detour_variability_analysis")
    parser.add_argument("--seed", type=int, default=1234)
    
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    np.random.seed(args.seed)
    
    print("=" * 80)
    print("Detour 变异性分析 & 图像特征相关性分析")
    print("=" * 80)
    print("\n核心问题：")
    print("1. 相同欧氏距离下，detour 的变异性有多大？")
    print("2. 如果变异性大，SatDINO 图像特征能否解释这种变异？")
    
    # Build datasets
    print("\nBuilding datasets...")
    regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)
    train_datasets, test_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix=args.npz_suffix
    )
    
    print(f"Train datasets: {len(train_datasets)}")
    
    train_loader = MultiDatasetLoader(train_datasets, switch_interval=1)
    
    # Sample data
    print(f"\nSampling data ({args.num_samples} batches)...")
    data = sample_data_with_features(train_loader, args.num_samples, args)
    print(f"  Total edges: {len(data['euclid'])}")
    print(f"  Has SatDINO features: {data['has_satdino']}")
    
    # Analysis 1: Detour variability
    var_results, r2_linear, r2_poly = analyze_detour_variability(data)
    
    # Analysis 2: Confusing pairs
    confusing_results = analyze_confusing_pairs_features(data)
    
    # Analysis 3: Feature-detour correlation
    corr_results = analyze_feature_detour_correlation(data)
    
    # Generate plots
    print("\nGenerating visualizations...")
    plot_variability_analysis(data, args.save_dir)
    
    # Final summary
    print("\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)
    
    print("\n[问题1: Detour 变异性]")
    unexplained = (1 - r2_poly) * 100
    print(f"  欧氏距离能解释 {r2_poly*100:.1f}% 的 detour 变异")
    print(f"  剩余 {unexplained:.1f}% 无法解释 → 需要额外信息")
    
    if data['has_satdino'] and corr_results is not None:
        print(f"\n[问题2: SatDINO 特征的价值]")
        improvement = corr_results['improvement'] * 100
        print(f"  SatDINO 额外解释了 {improvement:.2f}% 的变异")
        
        if improvement > 5:
            print(f"\n  🎉 结论：背景图/SatDINO 特征是有价值的！")
            print(f"     它能捕获欧氏距离无法解释的路网信息")
        elif improvement > 2:
            print(f"\n  ⚠️  结论：SatDINO 特征有一定价值，但提升有限")
            print(f"     可能需要更好的特征提取或融合方式")
        else:
            print(f"\n  ❌ 结论：当前 SatDINO 特征几乎没有额外贡献")
            print(f"     可能原因：")
            print(f"     1. 特征提取方式不够好（单点采样 vs ROI 聚合）")
            print(f"     2. 特征融合方式不够好")
            print(f"     3. SatDINO 预训练任务与路网预测任务不匹配")
    
    if confusing_results is not None and confusing_results['diff_ratio'] > 1.15:
        print(f"\n  ℹ️  但混淆对分析显示：")
        print(f"     欧氏相近但 detour 不同的边，其 SatDINO 特征差异更大")
        print(f"     → 图像能区分这些边，只是当前模型没有充分利用")
    
    print(f"\n[行动建议]")
    if unexplained > 30:
        print(f"  1. 变异性高 ({unexplained:.0f}%)，模型有学习空间")
    if data['has_satdino'] and corr_results is not None and corr_results['improvement'] < 0.05:
        print(f"  2. 考虑改进 SatDINO 特征的使用方式：")
        print(f"     - 使用 ROI 区域聚合而非单点采样")
        print(f"     - 使用边两端的特征差异/拼接")
        print(f"     - 增加特征交互层")
    
    print(f"\n分析完成！结果保存到 {args.save_dir}/")


if __name__ == "__main__":
    main()
