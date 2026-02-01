#!/usr/bin/env python3
"""
最纯粹的分析：原始 SatDINO Patch 特征 + Basemap ROI 特征 vs Detour

核心思路：
- 不使用任何随机初始化的网络层（Attention、MLP等）
- 直接提取 16 个原始 SatDINO patch 特征
- 直接提取 Basemap (道路分割图) 的 ROI 特征
- 简单聚合（Mean Pooling 或 PCA）
- 岭回归验证特征与 detour 的相关性

如果这样跑出来 R² 提升很大，说明数据源没问题，模型训练效果不好就是模型设计问题。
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
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
from PIL import Image
import argparse

# Setup path
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from MOTSProblemDef import MultiDatasetLoader
from roi_patch_modules import pairwise_euclidean, make_edge_geom_features, extract_roi_patches
from utils_pretrain import (
    compute_log_detour,
    get_selected_regions,
    build_datasets_with_random_split,
    build_visible_edges_for_batch,
    gather_edge_values,
)


def extract_raw_roi_patches(
    satdino_fmap: torch.Tensor,
    coords: torch.Tensor,
    roi_grid_size: int = 4,
    img_size: int = 128,
    fmap_size: int = 14,
) -> torch.Tensor:
    """
    提取原始的 ROI patches，不做任何变换
    
    这是最纯粹的特征提取：只是在 SatDINO 特征图上做双线性采样
    
    Args:
        satdino_fmap: (B, C, H_f, W_f) SatDINO 特征图，通常 (B, 384, 14, 14)
        coords: (B, N, 2) 节点坐标 [0, 1]
        roi_grid_size: ROI 网格大小 (4 = 4x4 = 16 patches)
        img_size: 原始图像大小 (128)
        fmap_size: 特征图大小 (14)
    
    Returns:
        patches: (B, N, P, D) 原始 patch 特征，P=16, D=384
    """
    B, C, H_f, W_f = satdino_fmap.shape
    N = coords.size(1)
    device = satdino_fmap.device
    dtype = satdino_fmap.dtype
    
    G = roi_grid_size
    num_patches = G ** 2  # 16
    
    # ROI 范围：64x64 像素 -> 7x7 特征图单元
    roi_span_fmap = (64.0 / img_size) * fmap_size  # ~7
    half_span = roi_span_fmap / 2.0  # ~3.5
    
    # 构建采样网格偏移
    offsets_1d = torch.linspace(-half_span + half_span/G, half_span - half_span/G, G, 
                                 device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(offsets_1d, offsets_1d, indexing='ij')
    offsets_grid = torch.stack([grid_y, grid_x], dim=-1)  # (G, G, 2)
    offsets_flat = offsets_grid.view(1, 1, num_patches, 2)  # (1, 1, P, 2)
    
    # 节点坐标转换到特征图坐标
    node_fmap_pos = coords * (fmap_size - 1)  # (B, N, 2)
    node_fmap_pos = node_fmap_pos.unsqueeze(2)  # (B, N, 1, 2)
    
    # 采样位置 = 节点中心 + 偏移
    sample_fmap_pos = node_fmap_pos + offsets_flat  # (B, N, P, 2)
    
    # 转换为 grid_sample 坐标 [-1, 1]
    grid_x = sample_fmap_pos[..., 1] / (W_f - 1) * 2.0 - 1.0
    grid_y = sample_fmap_pos[..., 0] / (H_f - 1) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, N, P, 2)
    
    # 重塑为 grid_sample 输入
    grid_flat = grid.view(B, N * num_patches, 1, 2)
    
    # 双线性采样
    sampled = F.grid_sample(
        satdino_fmap,
        grid_flat,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True,
    )  # (B, C, N*P, 1)
    
    # 重塑为 (B, N, P, C)
    sampled = sampled.squeeze(-1).view(B, C, N, num_patches)
    patches = sampled.permute(0, 2, 3, 1)  # (B, N, P, C)
    
    return patches


def load_basemap(basemap_path, target_size=128, device='cpu'):
    """
    加载 basemap (道路分割概率图)
    
    Args:
        basemap_path: 路径到 mask_prob_*.tif 文件
        target_size: 目标尺寸 (128x128)
        device: 设备
    
    Returns:
        basemap: (1, 1, H, W) tensor，值域 [0, 1]
    """
    img = Image.open(basemap_path)
    basemap_array = np.array(img, dtype=np.float32)
    
    # 如果需要下采样
    if basemap_array.shape[0] != target_size:
        img_resized = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
        basemap_array = np.array(img_resized, dtype=np.float32)
    
    # 归一化到 [0, 1]
    if basemap_array.max() > 1.0:
        basemap_array = basemap_array / 255.0
    
    basemap = torch.tensor(basemap_array, dtype=torch.float32, device=device)
    basemap = basemap.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    
    return basemap


def extract_basemap_roi_features(basemap, coords, roi_size=64, img_size=128, pool_size=8):
    """
    从 basemap 提取 ROI 特征
    
    策略：
    1. 提取 64x64 ROI
    2. 池化到 pool_size x pool_size (e.g., 8x8 = 64 维)
    3. 展平作为特征
    
    Args:
        basemap: (B, 1, H, W) 道路分割图
        coords: (B, N, 2) 节点坐标 [0, 1]
        roi_size: ROI 大小 (64)
        img_size: 图像大小 (128)
        pool_size: 池化后的大小 (8 -> 64 维)
    
    Returns:
        features: (B, N, pool_size^2) 特征向量
    """
    B, C, H, W = basemap.shape
    N = coords.size(1)
    device = basemap.device
    
    # 使用 extract_roi_patches 提取 ROI
    # roi_patches: (B, N, C, roi_size, roi_size)
    roi_patches = extract_roi_patches(
        basemap, coords, 
        roi_size=roi_size, 
        img_size=img_size, 
        boundary_aware=False
    )
    
    # 池化: (B, N, 1, 64, 64) -> (B, N, 1, pool_size, pool_size)
    roi_flat = roi_patches.view(B * N, C, roi_size, roi_size)
    pooled = F.adaptive_avg_pool2d(roi_flat, (pool_size, pool_size))
    
    # 展平: (B*N, 1, pool_size, pool_size) -> (B, N, pool_size^2)
    features = pooled.view(B, N, -1)
    
    return features


def compute_basemap_statistics(basemap, coords, roi_size=64, img_size=128):
    """
    计算 basemap ROI 的统计特征
    
    特征包括：
    - mean: 道路覆盖率
    - std: 道路分布变化
    - max/min: 极值
    - center_mean: 中心区域覆盖率
    - edge_mean: 边缘区域覆盖率
    
    Args:
        basemap: (B, 1, H, W) 道路分割图
        coords: (B, N, 2) 节点坐标
    
    Returns:
        stats: (B, N, num_stats) 统计特征
    """
    B, C, H, W = basemap.shape
    N = coords.size(1)
    
    # 提取 ROI
    roi_patches = extract_roi_patches(
        basemap, coords, 
        roi_size=roi_size, 
        img_size=img_size
    )  # (B, N, 1, 64, 64)
    
    roi = roi_patches.squeeze(2)  # (B, N, 64, 64)
    
    # 统计特征
    mean_val = roi.mean(dim=(-2, -1))  # (B, N) 整体道路覆盖率
    std_val = roi.std(dim=(-2, -1))    # (B, N) 分布变化
    max_val = roi.amax(dim=(-2, -1))   # (B, N)
    min_val = roi.amin(dim=(-2, -1))   # (B, N)
    
    # 中心区域 (内部 32x32)
    center = roi[:, :, 16:48, 16:48]
    center_mean = center.mean(dim=(-2, -1))
    
    # 边缘区域
    edge_mask = torch.ones_like(roi, dtype=torch.bool)
    edge_mask[:, :, 16:48, 16:48] = False
    edge_vals = roi * edge_mask.float()
    edge_sum = edge_vals.sum(dim=(-2, -1))
    edge_count = edge_mask.sum(dim=(-2, -1)).float()
    edge_mean = edge_sum / edge_count.clamp(min=1)
    
    # 道路连通性指标: 中心比边缘
    connectivity = center_mean / (edge_mean + 1e-6)
    
    # 组合特征
    stats = torch.stack([
        mean_val,       # 整体覆盖率
        std_val,        # 变化度
        max_val,        # 最大值
        min_val,        # 最小值
        center_mean,    # 中心覆盖率
        edge_mean,      # 边缘覆盖率
        connectivity,   # 连通性
    ], dim=-1)  # (B, N, 7)
    
    return stats


def sample_data_with_raw_patches(loader, num_samples, args, device):
    """
    采样数据 - 优化版 (含 Basemap 特征)
    
    策略：
    1. Mean Pooling 特征：收集所有数据（内存占用小，统计更准）
    2. Basemap ROI 特征：道路分割图的池化特征和统计特征
    3. Flatten 特征：最多收集 20,000 条（防止内存爆炸，足够验证有效性）
    """
    
    all_data = {
        'euclid': [],
        'log_detour': [],
        'edge_geom': [],
        # SatDINO 特征
        'src_mean': [], 
        'dst_mean': [],
        # Basemap 特征 (新增)
        'src_basemap_pool': [],   # 池化后的 ROI (64维)
        'dst_basemap_pool': [],
        'src_basemap_stats': [],  # 统计特征 (7维)
        'dst_basemap_stats': [],
        # Flatten 特征只收集部分
        'src_flat': [], 
        'dst_flat': [],
        'log_detour_flat_subset': [],
        'edge_geom_flat_subset': [],
    }
    
    # 设定 Flatten 特征的采样上限
    MAX_FLAT_SAMPLES = 20000 
    flat_count = 0
    
    print(f"\n采样数据中... (为了速度，Flatten 特征仅采集前 {MAX_FLAT_SAMPLES} 条)")
    print(f"  含 Basemap (道路分割图) ROI 特征提取")
    
    basemap_cache = {}  # 缓存 basemap 避免重复加载
    
    for i in range(num_samples):
        if (i + 1) % 20 == 0:
            print(f"  Batch {i + 1}/{num_samples} | Mean样本: {len(all_data['log_detour'])} | Flatten样本: {flat_count}")
        
        try:
            problems, dist_matrix, euclid_dist, basemap_path, _, satdino_fmap_path, dataset_name = \
                loader.sample_batch(args.batch_size)
            
            coords = problems.to(device)
            dist_mat = dist_matrix.to(device)
            
            if euclid_dist is None:
                eu = pairwise_euclidean(coords)
            else:
                eu = euclid_dist.to(device)
            
            log_detour = compute_log_detour(dist_mat, eu)
            
            # Load SatDINO feature map
            if satdino_fmap_path is None:
                continue
            
            fmap = np.load(satdino_fmap_path)  # (384, 14, 14)
            satdino_fmap = torch.tensor(fmap, dtype=torch.float32).to(device)
            satdino_fmap = satdino_fmap.unsqueeze(0).expand(args.batch_size, -1, -1, -1)
            
            # Load Basemap (道路分割图)
            if basemap_path is None:
                continue
            
            if basemap_path not in basemap_cache:
                basemap_cache[basemap_path] = load_basemap(
                    basemap_path, target_size=args.img_size, device=device
                )
            basemap = basemap_cache[basemap_path].expand(args.batch_size, -1, -1, -1)
            
            # Build visible edges
            src, dst, edge_valid = build_visible_edges_for_batch(
                coords, eu,
                roi_size=args.roi_size,
                img_size=args.img_size,
                max_edges_per_sample=args.max_edges_per_sample,
                require_mutual_visibility=True,
            )
            
            # 提取原始 patches（不经过任何网络层！）
            with torch.no_grad():
                # SatDINO patches
                patches = extract_raw_roi_patches(
                    satdino_fmap, coords,
                    roi_grid_size=args.roi_grid_size,
                    img_size=args.img_size,
                    fmap_size=args.fmap_size,
                )  # (B, N, 16, 384)
                
                # Basemap ROI 特征
                basemap_pool = extract_basemap_roi_features(
                    basemap, coords,
                    roi_size=args.roi_size,
                    img_size=args.img_size,
                    pool_size=8,  # 8x8 = 64 维
                )  # (B, N, 64)
                
                basemap_stats = compute_basemap_statistics(
                    basemap, coords,
                    roi_size=args.roi_size,
                    img_size=args.img_size,
                )  # (B, N, 7)
            
            # 计算几何特征
            edge_geom = make_edge_geom_features(coords, src, dst, eu)
            
            # Gather ground truth
            log_detour_edges = gather_edge_values(log_detour, src, dst)
            eu_edges = gather_edge_values(eu, src, dst)
            
            # 收集数据
            B, N, P, D = patches.shape
            
            for b in range(args.batch_size):
                valid_mask = edge_valid[b]
                if valid_mask.sum() == 0:
                    continue
                
                # 1. 基础数据 (全量收集)
                all_data['euclid'].extend(eu_edges[b][valid_mask].cpu().numpy())
                all_data['log_detour'].extend(log_detour_edges[b][valid_mask].cpu().numpy())
                all_data['edge_geom'].extend(edge_geom[b][valid_mask].cpu().numpy())
                
                src_idx = src[b][valid_mask]
                dst_idx = dst[b][valid_mask]
                
                # 2. SatDINO Mean特征 (全量)
                src_p = patches[b, src_idx]  # (E, 16, 384)
                dst_p = patches[b, dst_idx]
                all_data['src_mean'].extend(src_p.mean(dim=1).cpu().numpy())
                all_data['dst_mean'].extend(dst_p.mean(dim=1).cpu().numpy())
                
                # 3. Basemap 特征 (全量，因为维度小)
                src_bp = basemap_pool[b, src_idx]  # (E, 64)
                dst_bp = basemap_pool[b, dst_idx]
                all_data['src_basemap_pool'].extend(src_bp.cpu().numpy())
                all_data['dst_basemap_pool'].extend(dst_bp.cpu().numpy())
                
                src_bs = basemap_stats[b, src_idx]  # (E, 7)
                dst_bs = basemap_stats[b, dst_idx]
                all_data['src_basemap_stats'].extend(src_bs.cpu().numpy())
                all_data['dst_basemap_stats'].extend(dst_bs.cpu().numpy())
                
                # 4. Flatten 特征 (限量收集)
                if flat_count < MAX_FLAT_SAMPLES:
                    current_edges = len(src_idx)
                    take = min(current_edges, MAX_FLAT_SAMPLES - flat_count)
                    
                    if take > 0:
                        s_flat = src_p[:take].reshape(-1, P * D).cpu().numpy()
                        d_flat = dst_p[:take].reshape(-1, P * D).cpu().numpy()
                        ld_subset = log_detour_edges[b][valid_mask][:take].cpu().numpy()
                        geom_subset = edge_geom[b][valid_mask][:take].cpu().numpy()
                        
                        all_data['src_flat'].extend(s_flat)
                        all_data['dst_flat'].extend(d_flat)
                        all_data['log_detour_flat_subset'].extend(ld_subset)
                        all_data['edge_geom_flat_subset'].extend(geom_subset)
                        
                        flat_count += take
        
        except Exception as e:
            print(f"Error in batch {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 清理 basemap 缓存
    basemap_cache.clear()
    
    # 转换为数组
    for key in all_data:
        all_data[key] = np.array(all_data[key])
    
    print(f"\n采样完成:")
    print(f"  Mean样本={len(all_data['log_detour'])}")
    print(f"  Basemap样本={len(all_data['src_basemap_pool'])}")
    print(f"  Flatten样本={len(all_data['src_flat'])}")
    
    return all_data


def analyze_raw_features(data):
    """
    分析原始 patch 特征的预测能力 - 优化版 (含 Basemap)
    
    策略：
    1. Mean Pooling (384 dim per node) - SatDINO 特征
    2. Basemap ROI 特征 - 道路分割图
    3. 组合特征 - SatDINO + Basemap
    4. Flatten (6144 dim per node) + PCA - 使用子集数据
    """
    print("\n" + "=" * 80)
    print("原始特征分析 (SatDINO + Basemap 道路分割图)")
    print("=" * 80)
    print("\n这是最纯粹的分析：直接验证原始数据是否包含 detour 信息")
    
    results = {}
    alpha = 1.0  # Ridge 正则化
    
    # ============================================================
    # Part 1: 基础数据准备 (使用全量数据)
    # ============================================================
    log_detour = data['log_detour']
    geom = data['edge_geom']
    src_mean = data['src_mean']
    dst_mean = data['dst_mean']
    src_bp = data['src_basemap_pool']
    dst_bp = data['dst_basemap_pool']
    src_bs = data['src_basemap_stats']
    dst_bs = data['dst_basemap_stats']
    
    # 过滤 NaN
    valid = np.isfinite(log_detour)
    y_full = log_detour[valid]
    X_geom_full = geom[valid]
    src_mean_v = src_mean[valid]
    dst_mean_v = dst_mean[valid]
    src_bp_v = src_bp[valid]
    dst_bp_v = dst_bp[valid]
    src_bs_v = src_bs[valid]
    dst_bs_v = dst_bs[valid]
    
    n_full = len(y_full)
    print(f"\n[数据概览] 样本量: {n_full}")
    print(f"  SatDINO Mean 特征维度: {src_mean_v.shape[1]} (per node)")
    print(f"  Basemap Pool 特征维度: {src_bp_v.shape[1]} (per node)")
    print(f"  Basemap Stats 特征维度: {src_bs_v.shape[1]} (per node)")
    
    # ============================================================
    # Part 2: SatDINO Mean Pooling 分析
    # ============================================================
    print(f"\n[Part 1] SatDINO Mean Pooling 分析")
    
    # 构建 SatDINO 视觉特征 [hi, hj, |hi-hj|]
    visual_mean = np.concatenate([
        src_mean_v, 
        dst_mean_v, 
        np.abs(src_mean_v - dst_mean_v)
    ], axis=1)  # (N, 384*3) = (N, 1152)
    
    # Baseline: 仅几何特征
    reg = Ridge(alpha=alpha).fit(X_geom_full, y_full)
    results['geom_only'] = r2_score(y_full, reg.predict(X_geom_full))
    
    # 仅 SatDINO Mean Pooling
    reg = Ridge(alpha=alpha).fit(visual_mean, y_full)
    results['satdino_mean_only'] = r2_score(y_full, reg.predict(visual_mean))
    
    # SatDINO Mean + 几何
    X_satdino_geom = np.concatenate([visual_mean, X_geom_full], axis=1)
    reg = Ridge(alpha=alpha).fit(X_satdino_geom, y_full)
    results['satdino_geom'] = r2_score(y_full, reg.predict(X_satdino_geom))
    
    satdino_contribution = results['satdino_geom'] - results['geom_only']
    
    print(f"  仅几何特征 R²: {results['geom_only']*100:.2f}%")
    print(f"  仅 SatDINO Mean R²: {results['satdino_mean_only']*100:.2f}%")
    print(f"  几何 + SatDINO R²: {results['satdino_geom']*100:.2f}%")
    print(f"  SatDINO 贡献: +{satdino_contribution*100:.2f}%")
    
    # ============================================================
    # Part 3: Basemap (道路分割图) 分析
    # ============================================================
    print(f"\n[Part 2] Basemap (道路分割图) 分析")
    
    # 构建 Basemap Pool 特征 [hi, hj, |hi-hj|]
    basemap_pool = np.concatenate([
        src_bp_v, 
        dst_bp_v, 
        np.abs(src_bp_v - dst_bp_v)
    ], axis=1)  # (N, 64*3) = (N, 192)
    
    # 构建 Basemap Stats 特征 [hi, hj, |hi-hj|]
    basemap_stats = np.concatenate([
        src_bs_v, 
        dst_bs_v, 
        np.abs(src_bs_v - dst_bs_v)
    ], axis=1)  # (N, 7*3) = (N, 21)
    
    # 组合所有 Basemap 特征
    basemap_all = np.concatenate([basemap_pool, basemap_stats], axis=1)  # (N, 213)
    
    print(f"  Basemap Pool 边特征维度: {basemap_pool.shape[1]}")
    print(f"  Basemap Stats 边特征维度: {basemap_stats.shape[1]}")
    
    # 仅 Basemap Pool
    reg = Ridge(alpha=alpha).fit(basemap_pool, y_full)
    results['basemap_pool_only'] = r2_score(y_full, reg.predict(basemap_pool))
    
    # 仅 Basemap Stats
    reg = Ridge(alpha=alpha).fit(basemap_stats, y_full)
    results['basemap_stats_only'] = r2_score(y_full, reg.predict(basemap_stats))
    
    # Basemap All
    reg = Ridge(alpha=alpha).fit(basemap_all, y_full)
    results['basemap_all_only'] = r2_score(y_full, reg.predict(basemap_all))
    
    # Basemap + 几何
    X_basemap_geom = np.concatenate([basemap_all, X_geom_full], axis=1)
    reg = Ridge(alpha=alpha).fit(X_basemap_geom, y_full)
    results['basemap_geom'] = r2_score(y_full, reg.predict(X_basemap_geom))
    
    basemap_contribution = results['basemap_geom'] - results['geom_only']
    
    print(f"  仅 Basemap Pool R²: {results['basemap_pool_only']*100:.2f}%")
    print(f"  仅 Basemap Stats R²: {results['basemap_stats_only']*100:.2f}%")
    print(f"  仅 Basemap All R²: {results['basemap_all_only']*100:.2f}%")
    print(f"  几何 + Basemap R²: {results['basemap_geom']*100:.2f}%")
    print(f"  Basemap 贡献: +{basemap_contribution*100:.2f}%")
    
    # ============================================================
    # Part 4: 组合分析 (SatDINO + Basemap)
    # ============================================================
    print(f"\n[Part 3] 组合分析 (SatDINO + Basemap)")
    
    # SatDINO + Basemap (不含几何)
    combined_visual = np.concatenate([visual_mean, basemap_all], axis=1)
    reg = Ridge(alpha=alpha).fit(combined_visual, y_full)
    results['combined_visual_only'] = r2_score(y_full, reg.predict(combined_visual))
    
    # SatDINO + Basemap + 几何 (完整模型)
    X_full_model = np.concatenate([visual_mean, basemap_all, X_geom_full], axis=1)
    reg = Ridge(alpha=alpha).fit(X_full_model, y_full)
    results['full_model'] = r2_score(y_full, reg.predict(X_full_model))
    
    full_contribution = results['full_model'] - results['geom_only']
    
    print(f"  SatDINO + Basemap (无几何) R²: {results['combined_visual_only']*100:.2f}%")
    print(f"  完整模型 (SatDINO+Basemap+Geom) R²: {results['full_model']*100:.2f}%")
    print(f"  完整视觉特征贡献: +{full_contribution*100:.2f}%")
    
    # 增量分析
    basemap_incremental = results['full_model'] - results['satdino_geom']
    print(f"\n  [增量分析]")
    print(f"    SatDINO 单独贡献: +{satdino_contribution*100:.2f}%")
    print(f"    Basemap 在 SatDINO 基础上的增量: +{basemap_incremental*100:.2f}%")
    
    # 保存 Mean Pooling 贡献用于向后兼容
    results['mean_geom'] = results['satdino_geom']
    results['geom_only'] = results['geom_only']
    
    # ============================================================
    # Part 5: Flatten + PCA 分析 (使用子集数据)
    # ============================================================
    y_flat = data['log_detour_flat_subset']
    geom_flat = data['edge_geom_flat_subset']
    src_flat = data['src_flat']
    dst_flat = data['dst_flat']
    
    n_flat = len(y_flat)
    
    if n_flat < 100:
        print("\n⚠️  Flatten 样本太少，跳过 PCA 分析")
        results['visual_flat_pca_only'] = 0
        results['flat_pca_geom'] = results['geom_only']
    else:
        # 过滤 NaN
        valid_sub = np.isfinite(y_flat)
        y_flat = y_flat[valid_sub]
        geom_flat = geom_flat[valid_sub]
        src_flat = src_flat[valid_sub]
        dst_flat = dst_flat[valid_sub]
        n_flat = len(y_flat)
        
        print(f"\n[Part 4] Flatten + PCA 分析 (子集)")
        print(f"  样本量: {n_flat}")
        print(f"  Flatten 特征维度: {src_flat.shape[1]} (per node)")
        
        # 构建高维特征 [hi, hj, |hi-hj|]
        visual_flat = np.concatenate([
            src_flat, 
            dst_flat, 
            np.abs(src_flat - dst_flat)
        ], axis=1)  # (N, 6144*3) = (N, 18432)
        
        print(f"  边特征维度: {visual_flat.shape[1]}")
        
        # PCA 降维
        n_components = min(200, visual_flat.shape[1], n_flat - 1)
        print(f"  正在进行 PCA (降至 {n_components} 维)...")
        pca = PCA(n_components=n_components)
        visual_flat_pca = pca.fit_transform(visual_flat)
        pca_var = pca.explained_variance_ratio_.sum()
        print(f"  PCA 保留方差: {pca_var:.1%}")
        
        # 在子集上计算 Baseline (为了公平比较)
        reg = Ridge(alpha=alpha).fit(geom_flat, y_flat)
        r2_geom_sub = r2_score(y_flat, reg.predict(geom_flat))
        
        # 仅 Flatten 视觉
        reg = Ridge(alpha=alpha).fit(visual_flat_pca, y_flat)
        results['visual_flat_pca_only'] = r2_score(y_flat, reg.predict(visual_flat_pca))
        
        # Flatten + 几何
        X_flat_geom = np.concatenate([visual_flat_pca, geom_flat], axis=1)
        reg = Ridge(alpha=alpha).fit(X_flat_geom, y_flat)
        results['flat_pca_geom'] = r2_score(y_flat, reg.predict(X_flat_geom))
        
        flat_contribution = results['flat_pca_geom'] - r2_geom_sub
        
        print(f"\n  (子集) 仅几何特征 R²: {r2_geom_sub*100:.2f}%")
        print(f"  (子集) 仅 Flatten+PCA R²: {results['visual_flat_pca_only']*100:.2f}%")
        print(f"  (子集) 几何 + Flatten R²: {results['flat_pca_geom']*100:.2f}%")
        print(f"  Flatten+PCA 贡献: +{flat_contribution*100:.2f}%")
    
    # ============================================================
    # 打印总结
    # ============================================================
    print(f"\n{'='*80}")
    print("最终对比 (增量贡献 vs 仅几何特征)")
    print(f"{'='*80}")
    
    satdino_imp = results['satdino_geom'] - results['geom_only']
    basemap_imp = results['basemap_geom'] - results['geom_only']
    full_imp = results['full_model'] - results['geom_only']
    flat_imp = results.get('flat_pca_geom', results['geom_only']) - results['geom_only']
    
    print(f"\n  {'特征组合':<35} {'R²':<12} {'贡献'}")
    print(f"  {'-'*60}")
    print(f"  {'仅几何特征 (Baseline)':<35} {results['geom_only']*100:>8.2f}%  {'---':>8}")
    print(f"  {'几何 + SatDINO Mean':<35} {results['satdino_geom']*100:>8.2f}%  +{satdino_imp*100:.2f}%")
    print(f"  {'几何 + Basemap':<35} {results['basemap_geom']*100:>8.2f}%  +{basemap_imp*100:.2f}%")
    print(f"  {'几何 + SatDINO + Basemap (完整)':<35} {results['full_model']*100:>8.2f}%  +{full_imp*100:.2f}%")
    print(f"  {'几何 + Flatten+PCA (子集)':<35} {results.get('flat_pca_geom', 0)*100:>8.2f}%  +{flat_imp*100:.2f}%")
    
    print(f"\n{'='*80}")
    print("关键解读")
    print(f"{'='*80}")
    
    if full_imp > 0.10:
        print(f"\n  🎉 组合视觉特征贡献非常显著 (+{full_imp*100:.1f}%)")
        print(f"     原始数据确实包含丰富的 detour 信息！")
    elif full_imp > 0.05:
        print(f"\n  ✅ 组合视觉特征有明显贡献 (+{full_imp*100:.1f}%)")
        print(f"     数据源有效，需要非线性模型充分利用")
    else:
        print(f"\n  ⚠️  视觉特征线性贡献有限 (+{full_imp*100:.1f}%)")
    
    # 比较 SatDINO vs Basemap
    print(f"\n  [SatDINO vs Basemap 对比]")
    if satdino_imp > basemap_imp:
        print(f"    SatDINO (+{satdino_imp*100:.2f}%) > Basemap (+{basemap_imp*100:.2f}%)")
        print(f"    → SatDINO 语义特征更有效")
    else:
        print(f"    Basemap (+{basemap_imp*100:.2f}%) > SatDINO (+{satdino_imp*100:.2f}%)")
        print(f"    → 道路分割图直接信息更有效")
    
    # 互补性分析
    expected_sum = satdino_imp + basemap_imp
    synergy = full_imp - expected_sum
    if abs(synergy) > 0.01:
        if synergy > 0:
            print(f"\n  [协同效应] SatDINO + Basemap 产生正向协同 (+{synergy*100:.2f}%)")
        else:
            print(f"\n  [冗余效应] SatDINO 和 Basemap 信息有重叠 ({synergy*100:.2f}%)")
    
    best_r2 = results['full_model']
    unexplained = 1 - best_r2
    print(f"\n  📊 线性模型上限: {best_r2*100:.1f}%")
    print(f"     剩余 {unexplained*100:.1f}% 需要非线性模型（神经网络）")
    
    return results


def analyze_by_distance(data, num_bins=6):
    """按欧氏距离范围分析视觉特征贡献"""
    print("\n" + "=" * 80)
    print("按距离范围分析（原始特征）")
    print("=" * 80)
    
    log_detour = data['log_detour']
    euclid = data['euclid']
    geom = data['edge_geom']
    src_mean = data['src_mean']
    dst_mean = data['dst_mean']
    
    valid = np.isfinite(log_detour)
    log_detour = log_detour[valid]
    euclid = euclid[valid]
    geom = geom[valid]
    src_mean = src_mean[valid]
    dst_mean = dst_mean[valid]
    
    visual_mean = np.concatenate([
        src_mean, dst_mean, np.abs(src_mean - dst_mean)
    ], axis=1)
    
    bin_edges = np.percentile(euclid, np.linspace(0, 100, num_bins + 1))
    
    print(f"\n{'Distance Range':<22} {'N':<8} {'CV%':<10} {'Geom R²':<10} {'Visual R²':<10} {'Comb R²':<10} {'Visual+%'}")
    print("-" * 90)
    
    results = []
    alpha = 1.0
    
    for i in range(num_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (euclid >= low) & (euclid < high + 0.001)
        
        if mask.sum() < 200:
            continue
        
        ld = log_detour[mask]
        geo = geom[mask]
        vis = visual_mean[mask]
        
        # CV
        dr = np.exp(ld)
        cv = np.std(dr) / np.mean(dr) * 100
        
        # Geom only
        r2_geom = r2_score(ld, Ridge(alpha=alpha).fit(geo, ld).predict(geo))
        
        # Visual only
        r2_vis = r2_score(ld, Ridge(alpha=alpha).fit(vis, ld).predict(vis))
        
        # Combined
        X = np.concatenate([vis, geo], axis=1)
        r2_comb = r2_score(ld, Ridge(alpha=alpha).fit(X, ld).predict(X))
        
        improvement = (r2_comb - r2_geom) * 100
        
        range_str = f"[{low:.3f}, {high:.3f})"
        print(f"{range_str:<22} {mask.sum():<8} {cv:<10.1f} {r2_geom:<10.4f} {r2_vis:<10.4f} {r2_comb:<10.4f} +{improvement:.1f}%")
        
        results.append({
            'range': (low, high),
            'cv': cv,
            'improvement': improvement
        })
    
    avg_imp = np.mean([r['improvement'] for r in results])
    print(f"\n  平均视觉特征贡献: +{avg_imp:.1f}%")
    
    return results


def analyze_confusing_pairs(data, eu_epsilon=0.02, ld_delta=0.3):
    """混淆对分析（使用原始特征）"""
    print("\n" + "=" * 80)
    print("混淆对分析（原始 Mean Pooling 特征）")
    print("=" * 80)
    
    euclid = data['euclid']
    log_detour = data['log_detour']
    src_mean = data['src_mean']
    dst_mean = data['dst_mean']
    
    valid = np.isfinite(log_detour)
    euclid = euclid[valid]
    log_detour = log_detour[valid]
    src_mean = src_mean[valid]
    dst_mean = dst_mean[valid]
    
    # 边特征
    visual = np.concatenate([
        src_mean, dst_mean, np.abs(src_mean - dst_mean)
    ], axis=1)
    
    n = min(len(euclid), 15000)
    idx = np.random.choice(len(euclid), n, replace=False)
    euclid = euclid[idx]
    log_detour = log_detour[idx]
    visual = visual[idx]
    
    print(f"\n分析 {n} 条边...")
    print(f"混淆对定义：|eu_i - eu_j| < {eu_epsilon}, |ld_i - ld_j| > {ld_delta}")
    
    confusing = []
    similar = []
    
    for _ in range(min(1000000, n * (n - 1) // 2)):
        i, j = np.random.randint(0, n, 2)
        if i == j:
            continue
        
        eu_diff = abs(euclid[i] - euclid[j])
        ld_diff = abs(log_detour[i] - log_detour[j])
        
        if eu_diff < eu_epsilon:
            feat_diff = np.linalg.norm(visual[i] - visual[j])
            
            if ld_diff > ld_delta:
                confusing.append(feat_diff)
            elif ld_diff < ld_delta / 4:
                similar.append(feat_diff)
        
        if len(confusing) >= 10000 and len(similar) >= 10000:
            break
    
    print(f"\n找到混淆对: {len(confusing)}")
    print(f"找到相似对: {len(similar)}")
    
    if len(confusing) < 100 or len(similar) < 100:
        print("⚠️  样本太少")
        return
    
    conf = np.array(confusing)
    sim = np.array(similar)
    
    print(f"\n{'类型':<15} {'特征差异均值':<15} {'中位数':<15}")
    print("-" * 50)
    print(f"{'混淆对':<15} {conf.mean():<15.4f} {np.median(conf):<15.4f}")
    print(f"{'相似对':<15} {sim.mean():<15.4f} {np.median(sim):<15.4f}")
    
    ratio = conf.mean() / sim.mean()
    _, pval = stats.mannwhitneyu(conf, sim, alternative='greater')
    
    print(f"\n  比值: {ratio:.3f}")
    print(f"  Mann-Whitney p: {pval:.4e}")
    
    if ratio > 1.15:
        print(f"\n  🎉 混淆对的原始特征差异显著更大！")
        print(f"     原始 SatDINO patches 能区分 detour 不同的边！")
    else:
        print(f"\n  ⚠️  混淆对和相似对特征差异相近")


def main():
    parser = argparse.ArgumentParser("Raw SatDINO Patch Analysis")
    
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"])
    parser.add_argument("--npz_suffix", type=str, default="p20")
    
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_samples", type=int, default=200)
    
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--roi_size", type=int, default=64)
    parser.add_argument("--fmap_size", type=int, default=14)
    parser.add_argument("--roi_grid_size", type=int, default=4)
    parser.add_argument("--max_edges_per_sample", type=int, default=100)
    
    parser.add_argument("--save_dir", type=str, default="./raw_patch_analysis")
    parser.add_argument("--seed", type=int, default=1234)
    
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("=" * 80)
    print("原始 SatDINO Patch 特征分析")
    print("=" * 80)
    print("\n核心问题：原始数据（不经过任何网络层）是否包含 detour 信息？")
    print("方法：直接提取 16 个 patch 特征，简单聚合后做岭回归")
    
    # Build datasets
    print("\nLoading datasets...")
    regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)
    train_datasets, test_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix=args.npz_suffix
    )
    
    print(f"Train datasets: {len(train_datasets)}")
    train_loader = MultiDatasetLoader(train_datasets, switch_interval=1)
    
    # Sample data
    data = sample_data_with_raw_patches(train_loader, args.num_samples, args, device)
    print(f"\nTotal edges: {len(data['log_detour'])}")
    
    # Analysis
    results = analyze_raw_features(data)
    range_results = analyze_by_distance(data)
    analyze_confusing_pairs(data)
    
    # Final summary
    print("\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)
    
    mean_contrib = (results['mean_geom'] - results['geom_only']) * 100
    flat_contrib = (results['flat_pca_geom'] - results['geom_only']) * 100
    
    print(f"\n[原始数据价值]")
    print(f"  Mean Pooling 视觉贡献: +{mean_contrib:.1f}%")
    print(f"  Flatten+PCA 视觉贡献:  +{flat_contrib:.1f}%")
    
    if flat_contrib > 5:
        print(f"\n  🎉 结论：原始 SatDINO patches 确实包含 detour 信息！")
        print(f"     数据源没问题，模型训练效果不好是模型设计/训练问题")
    elif flat_contrib > 2:
        print(f"\n  ⚠️  结论：原始数据有一定信息，但线性关系较弱")
        print(f"     需要神经网络学习非线性映射")
    else:
        print(f"\n  ❌ 结论：原始数据的线性解释能力很弱")
        print(f"     可能需要更高分辨率的特征图或更好的预训练模型")
    
    print(f"\n  📊 线性模型上限: {results['flat_pca_geom']*100:.1f}%")
    print(f"     神经网络潜力: 可能达到 {results['flat_pca_geom']*100*2:.0f}%+ (通过非线性拟合)")
    
    print(f"\n分析完成！")


if __name__ == "__main__":
    main()
