#!/usr/bin/env python3
"""
测试不同正则化强度对泛化的影响

关键发现：原始特征在训练集有效但不泛化
原因：1152 维太高，存在虚假相关性

解决方案：
1. 增加 Ridge 正则化强度
2. 用 PCA 降维
3. 只用更简单的特征（均值）
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.decomposition import PCA
import argparse

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from MOTSProblemDef import MultiDatasetLoader
from roi_patch_modules import pairwise_euclidean, make_edge_geom_features
from utils_pretrain import (
    compute_log_detour,
    get_selected_regions,
    build_datasets_with_random_split,
    build_visible_edges_for_batch,
    gather_edge_values,
)


def extract_raw_roi_patches(satdino_fmap, coords, roi_grid_size=4, img_size=128, fmap_size=14):
    B, C, H_f, W_f = satdino_fmap.shape
    N = coords.size(1)
    device = satdino_fmap.device
    dtype = satdino_fmap.dtype
    G = roi_grid_size
    num_patches = G ** 2
    roi_span_fmap = (64.0 / img_size) * fmap_size
    half_span = roi_span_fmap / 2.0
    offsets_1d = torch.linspace(-half_span + half_span/G, half_span - half_span/G, G, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(offsets_1d, offsets_1d, indexing='ij')
    offsets_grid = torch.stack([grid_y, grid_x], dim=-1)
    offsets_flat = offsets_grid.view(1, 1, num_patches, 2)
    node_fmap_pos = coords * (fmap_size - 1)
    node_fmap_pos = node_fmap_pos.unsqueeze(2)
    sample_fmap_pos = node_fmap_pos + offsets_flat
    grid_x = sample_fmap_pos[..., 1] / (W_f - 1) * 2.0 - 1.0
    grid_y = sample_fmap_pos[..., 0] / (H_f - 1) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    grid_flat = grid.view(B, N * num_patches, 1, 2)
    sampled = F.grid_sample(satdino_fmap, grid_flat, mode='bilinear', padding_mode='zeros', align_corners=True)
    sampled = sampled.squeeze(-1).view(B, C, N, num_patches)
    patches = sampled.permute(0, 2, 3, 1)
    return patches


def sample_data(loader, num_samples, args, device):
    all_data = {'log_detour': [], 'edge_geom': [], 'src_mean': [], 'dst_mean': []}
    
    for i in range(num_samples):
        try:
            problems, dist_matrix, euclid_dist, _, _, satdino_fmap_path, _ = loader.sample_batch(args.batch_size)
            coords = problems.to(device)
            dist_mat = dist_matrix.to(device)
            if euclid_dist is None: eu = pairwise_euclidean(coords)
            else: eu = euclid_dist.to(device)
            log_detour = compute_log_detour(dist_mat, eu)
            if satdino_fmap_path is None: continue
            fmap = np.load(satdino_fmap_path)
            satdino_fmap = torch.tensor(fmap, dtype=torch.float32).to(device)
            satdino_fmap = satdino_fmap.unsqueeze(0).expand(args.batch_size, -1, -1, -1)
            src, dst, edge_valid = build_visible_edges_for_batch(
                coords, eu, roi_size=args.roi_size, img_size=args.img_size,
                max_edges_per_sample=args.max_edges_per_sample, require_mutual_visibility=True)
            with torch.no_grad():
                patches = extract_raw_roi_patches(satdino_fmap, coords, roi_grid_size=args.roi_grid_size,
                                                   img_size=args.img_size, fmap_size=args.fmap_size)
            edge_geom = make_edge_geom_features(coords, src, dst, eu)
            log_detour_edges = gather_edge_values(log_detour, src, dst)
            B, N, P, D = patches.shape
            for b in range(args.batch_size):
                valid_mask = edge_valid[b]
                if valid_mask.sum() == 0: continue
                all_data['log_detour'].extend(log_detour_edges[b][valid_mask].cpu().numpy())
                all_data['edge_geom'].extend(edge_geom[b][valid_mask].cpu().numpy())
                src_idx = src[b][valid_mask]
                dst_idx = dst[b][valid_mask]
                src_p = patches[b, src_idx]
                dst_p = patches[b, dst_idx]
                all_data['src_mean'].extend(src_p.mean(dim=1).cpu().numpy())
                all_data['dst_mean'].extend(dst_p.mean(dim=1).cpu().numpy())
        except: continue
    for key in all_data: all_data[key] = np.array(all_data[key])
    return all_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset')
    parser.add_argument("--regions", type=str, nargs="+", default=["all"])
    parser.add_argument("--npz_suffix", type=str, default="p20")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--train_samples", type=int, default=100)
    parser.add_argument("--val_samples", type=int, default=50)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--roi_size", type=int, default=64)
    parser.add_argument("--fmap_size", type=int, default=14)
    parser.add_argument("--roi_grid_size", type=int, default=4)
    parser.add_argument("--max_edges_per_sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 80)
    print("测试正则化对泛化的影响")
    print("=" * 80)
    
    # Load data
    regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)
    train_datasets, val_datasets = build_datasets_with_random_split(
        args.dataset_root, regions, split_seed=args.seed, npz_suffix=args.npz_suffix)
    
    train_loader = MultiDatasetLoader(train_datasets, switch_interval=1)
    val_loader = MultiDatasetLoader(val_datasets, switch_interval=1)
    
    print("\n采样训练数据...")
    train_data = sample_data(train_loader, args.train_samples, args, device)
    print(f"  训练样本: {len(train_data['log_detour'])}")
    
    print("采样验证数据...")
    val_data = sample_data(val_loader, args.val_samples, args, device)
    print(f"  验证样本: {len(val_data['log_detour'])}")
    
    # Build features
    def build_features(data):
        src = data['src_mean']
        dst = data['dst_mean']
        geom = data['edge_geom']
        # 1. Full: [hi, hj, |hi-hj|, geom] - 1157 dim
        full = np.concatenate([src, dst, np.abs(src - dst), geom], axis=1)
        # 2. Simple: [|hi-hj|, geom] - 389 dim
        simple = np.concatenate([np.abs(src - dst), geom], axis=1)
        # 3. Very simple: mean of |hi-hj| across 384 dims + geom - 6 dim
        very_simple = np.concatenate([
            np.abs(src - dst).mean(axis=1, keepdims=True),
            np.abs(src - dst).std(axis=1, keepdims=True),
            geom
        ], axis=1)
        return full, simple, very_simple, geom
    
    X_train_full, X_train_simple, X_train_vs, geom_train = build_features(train_data)
    X_val_full, X_val_simple, X_val_vs, geom_val = build_features(val_data)
    y_train = train_data['log_detour']
    y_val = val_data['log_detour']
    
    # Filter NaN
    train_valid = np.isfinite(y_train)
    val_valid = np.isfinite(y_val)
    X_train_full, X_train_simple, X_train_vs, geom_train, y_train = \
        X_train_full[train_valid], X_train_simple[train_valid], X_train_vs[train_valid], geom_train[train_valid], y_train[train_valid]
    X_val_full, X_val_simple, X_val_vs, geom_val, y_val = \
        X_val_full[val_valid], X_val_simple[val_valid], X_val_vs[val_valid], geom_val[val_valid], y_val[val_valid]
    
    print(f"\n有效样本: 训练 {len(y_train)}, 验证 {len(y_val)}")
    
    # =========================================================================
    # Test different regularization strengths
    # =========================================================================
    print("\n" + "=" * 80)
    print("实验1: 不同正则化强度 (Full Features: 1157 dim)")
    print("=" * 80)
    
    alphas = [0.01, 0.1, 1, 10, 100, 1000, 10000]
    
    print(f"\n{'Alpha':<12} {'Train R²':<12} {'Val R²':<12} {'Gap':<12} {'状态'}")
    print("-" * 60)
    
    for alpha in alphas:
        reg = Ridge(alpha=alpha).fit(X_train_full, y_train)
        train_r2 = r2_score(y_train, reg.predict(X_train_full)) * 100
        val_r2 = r2_score(y_val, reg.predict(X_val_full)) * 100
        gap = train_r2 - val_r2
        
        if gap < 5 and val_r2 > 0:
            status = "✅"
        elif val_r2 > 0:
            status = "⚠️"
        else:
            status = "❌"
        
        print(f"{alpha:<12} {train_r2:<12.2f} {val_r2:<12.2f} {gap:<12.2f} {status}")
    
    # =========================================================================
    # Test with PCA
    # =========================================================================
    print("\n" + "=" * 80)
    print("实验2: PCA 降维后再回归 (alpha=1)")
    print("=" * 80)
    
    pca_dims = [10, 20, 50, 100, 200]
    
    print(f"\n{'PCA dims':<12} {'Train R²':<12} {'Val R²':<12} {'Gap':<12} {'状态'}")
    print("-" * 60)
    
    for n_comp in pca_dims:
        pca = PCA(n_components=n_comp)
        X_train_pca = pca.fit_transform(X_train_full)
        X_val_pca = pca.transform(X_val_full)
        
        reg = Ridge(alpha=1).fit(X_train_pca, y_train)
        train_r2 = r2_score(y_train, reg.predict(X_train_pca)) * 100
        val_r2 = r2_score(y_val, reg.predict(X_val_pca)) * 100
        gap = train_r2 - val_r2
        
        if gap < 5 and val_r2 > 0:
            status = "✅"
        elif val_r2 > 0:
            status = "⚠️"
        else:
            status = "❌"
        
        var_explained = pca.explained_variance_ratio_.sum() * 100
        print(f"{n_comp:<12} {train_r2:<12.2f} {val_r2:<12.2f} {gap:<12.2f} {status} (var={var_explained:.1f}%)")
    
    # =========================================================================
    # Test simpler features
    # =========================================================================
    print("\n" + "=" * 80)
    print("实验3: 更简单的特征 (alpha=1)")
    print("=" * 80)
    
    features = [
        ('Geom only (5 dim)', geom_train, geom_val),
        ('Very simple (7 dim)', X_train_vs, X_val_vs),
        ('Simple (389 dim)', X_train_simple, X_val_simple),
        ('Full (1157 dim)', X_train_full, X_val_full),
    ]
    
    print(f"\n{'Features':<25} {'Dim':<8} {'Train R²':<12} {'Val R²':<12} {'Gap':<12} {'状态'}")
    print("-" * 80)
    
    for name, X_tr, X_va in features:
        reg = Ridge(alpha=1).fit(X_tr, y_train)
        train_r2 = r2_score(y_train, reg.predict(X_tr)) * 100
        val_r2 = r2_score(y_val, reg.predict(X_va)) * 100
        gap = train_r2 - val_r2
        
        if gap < 5 and val_r2 > 0:
            status = "✅"
        elif val_r2 > 0:
            status = "⚠️"
        else:
            status = "❌"
        
        print(f"{name:<25} {X_tr.shape[1]:<8} {train_r2:<12.2f} {val_r2:<12.2f} {gap:<12.2f} {status}")
    
    # =========================================================================
    # Test simpler features with strong regularization
    # =========================================================================
    print("\n" + "=" * 80)
    print("实验4: Simple 特征 + 强正则化")
    print("=" * 80)
    
    print(f"\n{'Alpha':<12} {'Train R²':<12} {'Val R²':<12} {'Gap':<12} {'状态'}")
    print("-" * 60)
    
    for alpha in [1, 10, 100, 1000]:
        reg = Ridge(alpha=alpha).fit(X_train_simple, y_train)
        train_r2 = r2_score(y_train, reg.predict(X_train_simple)) * 100
        val_r2 = r2_score(y_val, reg.predict(X_val_simple)) * 100
        gap = train_r2 - val_r2
        
        if gap < 3 and val_r2 > 2:
            status = "✅ 最佳"
        elif gap < 5 and val_r2 > 0:
            status = "✅"
        elif val_r2 > 0:
            status = "⚠️"
        else:
            status = "❌"
        
        print(f"{alpha:<12} {train_r2:<12.2f} {val_r2:<12.2f} {gap:<12.2f} {status}")
    
    # =========================================================================
    # Final summary
    # =========================================================================
    print("\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)
    
    # Best model: Simple features with alpha=100
    reg_best = Ridge(alpha=100).fit(X_train_simple, y_train)
    train_r2 = r2_score(y_train, reg_best.predict(X_train_simple)) * 100
    val_r2 = r2_score(y_val, reg_best.predict(X_val_simple)) * 100
    
    # Geom baseline
    reg_geom = Ridge(alpha=1).fit(geom_train, y_train)
    geom_val_r2 = r2_score(y_val, reg_geom.predict(geom_val)) * 100
    
    visual_contribution = val_r2 - geom_val_r2
    
    print(f"\n[最佳配置] Simple Features (|hi-hj| + geom) + alpha=100")
    print(f"  Train R²: {train_r2:.2f}%")
    print(f"  Val R²:   {val_r2:.2f}%")
    print(f"  Gap:      {train_r2 - val_r2:.2f}%")
    
    print(f"\n[验证集上的视觉特征贡献]")
    print(f"  Geom-only Val R²: {geom_val_r2:.2f}%")
    print(f"  Best Val R²:      {val_r2:.2f}%")
    print(f"  视觉特征贡献:     +{visual_contribution:.2f}%")
    
    if visual_contribution > 2:
        print(f"\n  🎉 在足够正则化下，视觉特征确实能泛化！")
        print(f"     贡献了 +{visual_contribution:.1f}% 的额外解释能力")
    elif visual_contribution > 0:
        print(f"\n  ⚠️  视觉特征有轻微泛化能力 (+{visual_contribution:.1f}%)")
    else:
        print(f"\n  ❌ 视觉特征无法泛化")
    
    print(f"\n[关键洞察]")
    print(f"  1. 高维特征(1157 dim) + 弱正则化 → 严重过拟合")
    print(f"  2. 需要强正则化或降维来获得泛化能力")
    print(f"  3. 神经网络模型可能面临同样的问题！")
    print(f"     → 需要更强的 weight_decay 和 dropout")


if __name__ == "__main__":
    main()
