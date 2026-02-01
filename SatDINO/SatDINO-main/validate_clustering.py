"""
验证 SatDINO 模型是否能有效区分不同城市的卫星图
- 提取每个图的特征
- 使用聚类算法（K-Means）进行聚类
- 评估聚类效果（与真实城市标签对比）
- 可视化（t-SNE降维）
"""

import os
import json
import hashlib
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，适合服务器环境
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

from torchvision import transforms
from satdino.vision_transformer_satdino import vit_small

# 复用 load_model.py 中的函数
from load_model import (
    read_tif_as_rgb_tensor,
    collect_tif_paths,
    TifFolderDataset,
    estimate_mean_std,
    extract_features
)


def compute_dataset_fingerprint(tif_paths: list) -> str:
    """
    计算数据集的指纹（用于检测数据集是否发生变化）
    基于：文件数量 + 排序后的文件路径列表的 hash
    """
    sorted_paths = sorted(tif_paths)
    content = f"{len(sorted_paths)}:" + "\n".join(sorted_paths)
    return hashlib.md5(content.encode()).hexdigest()


def load_cached_stats(cache_path: str, current_fingerprint: str):
    """
    加载缓存的 mean/std 统计量
    返回 (mean, std) 或 None（如果缓存不存在或指纹不匹配）
    """
    if not os.path.exists(cache_path):
        return None
    
    try:
        with open(cache_path, 'r') as f:
            cache = json.load(f)
        
        if cache.get('fingerprint') != current_fingerprint:
            print("[INFO] Dataset changed, cached stats invalid")
            return None
        
        mean = cache['mean']
        std = cache['std']
        print(f"[INFO] Loaded cached stats (fingerprint: {current_fingerprint[:8]}...)")
        return mean, std
    except Exception as e:
        print(f"[WARN] Failed to load cache: {e}")
        return None


def save_stats_cache(cache_path: str, fingerprint: str, mean: list, std: list):
    """
    保存 mean/std 统计量到缓存文件
    """
    cache = {
        'fingerprint': fingerprint,
        'mean': mean,
        'std': std
    }
    try:
        with open(cache_path, 'w') as f:
            json.dump(cache, f, indent=2)
        print(f"[INFO] Saved stats cache to {cache_path}")
    except Exception as e:
        print(f"[WARN] Failed to save cache: {e}")


def get_city_label_from_path(path: str) -> str:
    """
    从路径中提取城市标签
    路径格式: .../Gen_dataset/29.558731_106.522964/00_xxx/crop_xxx.tif
    城市标签: 29.558731_106.522964
    """
    parts = path.split(os.sep)
    for i, part in enumerate(parts):
        if part == "Gen_dataset" and i + 1 < len(parts):
            return parts[i + 1]
    # 备用：尝试找坐标格式的目录名
    for part in parts:
        if "_" in part and part.replace(".", "").replace("_", "").replace("-", "").isdigit():
            if len(part.split("_")) == 2:
                return part
    return "unknown"


def cluster_accuracy(y_true, y_pred):
    """
    计算聚类准确率（使用匈牙利算法找最优匹配）
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 建立标签到索引的映射
    unique_true = np.unique(y_true)
    unique_pred = np.unique(y_pred)
    
    n_clusters = max(len(unique_true), len(unique_pred))
    
    # 构建代价矩阵
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for i, t_label in enumerate(unique_true):
        for j, p_label in enumerate(unique_pred):
            cost_matrix[i, j] = -np.sum((y_true == t_label) & (y_pred == p_label))
    
    # 匈牙利算法
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 创建预测到真实的映射
    pred_to_true = {}
    for i, j in zip(row_ind, col_ind):
        if j < len(unique_pred):
            pred_to_true[unique_pred[j]] = unique_true[i] if i < len(unique_true) else -1
    
    # 计算准确率
    y_pred_mapped = np.array([pred_to_true.get(p, -1) for p in y_pred])
    accuracy = np.mean(y_pred_mapped == y_true)
    
    return accuracy


def main():
    print("=" * 60)
    print("SatDINO 聚类验证实验")
    print("=" * 60)

    parser = argparse.ArgumentParser(description="SatDINO clustering validation")
    parser.add_argument(
        "--model",
        type=str,
        default="satdino-vit_small-16",
        choices=["satdino-vit_small-16", "satdino-vit_small-8"],
        help="Which SatDINO pretrained checkpoint to use (auto-download supported).",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help=(
            "Dataset root directory that contains tif files. "
            "If not set, will auto-detect under project_root/MMDataset/."
        ),
    )
    args = parser.parse_args()

    model_cfgs = {
        "satdino-vit_small-16": {
            "repo_id": "strakajk/satdino-vit_small-16",
            "filename": "satdino-vit_small-16.pth",
            "patch_size": 16,
        },
        "satdino-vit_small-8": {
            "repo_id": "strakajk/satdino-vit_small-8",
            "filename": "satdino-vit_small-8.pth",
            "patch_size": 8,
        },
    }
    cfg = model_cfgs[args.model]
    
    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    
    # 加载模型 - 优先从HuggingFace下载/加载
    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_checkpoint_path = os.path.join(script_dir, "checkpoints", cfg["filename"])
    
    checkpoint_path = None
    
    # 方法1: 尝试从本地checkpoints目录加载（最快）
    if os.path.exists(local_checkpoint_path):
        checkpoint_path = local_checkpoint_path
        print(f"[INFO] Using local checkpoint: {checkpoint_path}")
    else:
        # 方法2: 尝试从HuggingFace下载/加载（如果不存在会自动下载）
        hf_available = False
        try:
            from huggingface_hub import hf_hub_download
            hf_available = True
        except ImportError:
            print("[WARN] huggingface_hub not installed. Install with: pip install huggingface_hub")
        
        if hf_available:
            try:
                print("[INFO] Attempting to load model from HuggingFace (will auto-download if not cached)...")
                print("[INFO] Tip: If download fails, set mirror: export HF_ENDPOINT=https://hf-mirror.com")
                checkpoint_path = hf_hub_download(
                    repo_id=cfg["repo_id"],
                    filename=cfg["filename"],
                )
                print(f"[INFO] Checkpoint loaded from HuggingFace: {checkpoint_path}")
            except Exception as e:
                print(f"[WARN] Failed to load from HuggingFace: {e}")
                checkpoint_path = None
        
        # 方法3: 如果HuggingFace失败，尝试直接下载
        if checkpoint_path is None:
            print(f"[INFO] Attempting to download model directly...")
            try:
                import urllib.request
                os.makedirs(os.path.dirname(local_checkpoint_path), exist_ok=True)
                
                # 尝试使用镜像
                download_urls = [
                    f"https://hf-mirror.com/{cfg['repo_id']}/resolve/main/{cfg['filename']}",
                    f"https://huggingface.co/{cfg['repo_id']}/resolve/main/{cfg['filename']}",
                ]
                
                downloaded = False
                for url in download_urls:
                    try:
                        print(f"[INFO] Trying to download from: {url}")
                        urllib.request.urlretrieve(url, local_checkpoint_path)
                        print(f"[INFO] Model downloaded successfully to: {local_checkpoint_path}")
                        checkpoint_path = local_checkpoint_path
                        downloaded = True
                        break
                    except Exception as e:
                        print(f"[WARN] Failed to download from {url}: {e}")
                        continue
                
                if not downloaded:
                    raise FileNotFoundError("Direct download failed")
            except Exception as e:
                print(f"[WARN] Direct download failed: {e}")
                raise FileNotFoundError(
                    f"Model checkpoint not found. Tried:\n"
                    f"  1. Local path: {local_checkpoint_path}\n"
                    f"  2. HuggingFace download ({cfg['repo_id']})\n"
                    f"  3. Direct download from HuggingFace\n"
                    f"\n解决方案:\n"
                    f"  - 安装huggingface_hub: pip install huggingface_hub\n"
                    f"  - 或手动下载到: {local_checkpoint_path}\n"
                    f"    下载链接: https://huggingface.co/{cfg['repo_id']}/resolve/main/{cfg['filename']}\n"
                    f"    或镜像: https://hf-mirror.com/{cfg['repo_id']}/resolve/main/{cfg['filename']}"
                )
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    
    model = vit_small(patch_size=cfg["patch_size"])
    model.load_state_dict(checkpoint["teacher"], strict=True)
    model.to(device).eval()
    print(f"[INFO] Model loaded successfully from {checkpoint_path}")
    
    # 数据集路径
    project_root = os.path.dirname(os.path.dirname(script_dir))
    if args.dataset_root is not None:
        dataset_root = args.dataset_root
    else:
        # 兼容不同的数据集目录结构（优先使用存在且非空的）
        candidate_roots = [
            os.path.join(project_root, "MMDataset", "Gen_dataset"),
            os.path.join(project_root, "MMDataset", "Gen_dataset_V2", "Gen_dataset"),
        ]
        dataset_root = None
        for cand in candidate_roots:
            if os.path.exists(cand):
                tif_paths_preview = collect_tif_paths(cand)
                if len(tif_paths_preview) > 0:
                    dataset_root = cand
                    break
        if dataset_root is None:
            # fallback: still pick the first candidate for clearer error messaging
            dataset_root = candidate_roots[0]
    
    # 收集 tif 路径
    tif_paths = collect_tif_paths(dataset_root)
    print(f"[INFO] Dataset root: {dataset_root}")
    print(f"[INFO] Found {len(tif_paths)} tif files")
    if len(tif_paths) == 0:
        raise FileNotFoundError(
            "No tif files found under dataset_root.\n"
            f"dataset_root={dataset_root}\n"
            "解决方案:\n"
            "  - 使用参数显式指定: --dataset-root /path/to/Gen_dataset\n"
            "  - 或检查你的数据是否在 MMDataset/Gen_dataset 或 MMDataset/Gen_dataset_V2/Gen_dataset 下\n"
        )
    
    # 提取城市标签
    city_labels = [get_city_label_from_path(p) for p in tif_paths]
    unique_cities = sorted(set(city_labels))
    city_to_idx = {c: i for i, c in enumerate(unique_cities)}
    y_true = np.array([city_to_idx[c] for c in city_labels])
    
    print(f"[INFO] Number of cities: {len(unique_cities)}")
    for city in unique_cities:
        count = city_labels.count(city)
        print(f"  - {city}: {count} images")
    
    # ========== 计算数据集指纹，检查缓存 ==========
    dataset_fingerprint = compute_dataset_fingerprint(tif_paths)
    stats_cache_path = os.path.join(script_dir, "dataset_stats_cache.json")
    
    print(f"\n[INFO] Dataset fingerprint: {dataset_fingerprint[:8]}... ({len(tif_paths)} files)")
    
    # 尝试从缓存加载 mean/std
    cached_stats = load_cached_stats(stats_cache_path, dataset_fingerprint)
    
    if cached_stats is not None:
        mean, std = cached_stats
        print(f"[INFO] Using cached mean={mean}, std={std}")
    else:
        # 构建数据集（用于估计 mean/std）
        stats_transform = transforms.Compose([
            transforms.Resize(256, antialias=True),
            transforms.CenterCrop(224),
        ])
        ds_for_stats = TifFolderDataset(tif_paths, transform=stats_transform)
        
        print("[INFO] Estimating mean/std (this may take a while)...")
        mean, std = estimate_mean_std(
            ds_for_stats,
            batch_size=32,
            num_workers=4,
            max_samples=2000,
            device=device
        )
        print(f"[INFO] Estimated mean={mean}, std={std}")
        
        # 保存到缓存
        save_stats_cache(stats_cache_path, dataset_fingerprint, mean, std)
    
    # 正式 transform
    tfm = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=mean, std=std),
    ])
    
    # 构建数据集和 DataLoader
    ds = TifFolderDataset(tif_paths, transform=tfm)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    
    # 提取特征
    print("\n[INFO] Extracting features...")
    all_feats = []
    all_paths = []
    
    with torch.no_grad():
        for batch_idx, (bx, bpath) in enumerate(dl):
            bx = bx.to(device, non_blocking=True)
            bf = extract_features(model, bx).cpu()
            all_feats.append(bf)
            all_paths.extend(list(bpath))
            print(f"  Batch {batch_idx + 1}/{len(dl)}: {len(bpath)} images processed")
    
    all_feats = torch.cat(all_feats, dim=0).numpy()  # [N, D]
    print(f"[INFO] Feature matrix shape: {all_feats.shape}")
    
    n_clusters = len(unique_cities)
    
    # ========== 存储所有实验结果 ==========
    results = {}
    
    # ========== 1. 原始 KMeans (Euclidean) ==========
    print(f"\n[INFO] Method 1: Standard K-Means (Euclidean) with k={n_clusters}...")
    kmeans_raw = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    y_pred_raw = kmeans_raw.fit_predict(all_feats)
    
    results['KMeans (Raw)'] = {
        'ARI': adjusted_rand_score(y_true, y_pred_raw),
        'NMI': normalized_mutual_info_score(y_true, y_pred_raw),
        'Acc': cluster_accuracy(y_true, y_pred_raw),
        'y_pred': y_pred_raw
    }
    
    # ========== 2. L2 Normalize + KMeans (Spherical K-Means) ==========
    print(f"\n[INFO] Method 2: Spherical K-Means (L2 Normalized, Cosine-like)...")
    feats_l2 = normalize(all_feats, norm='l2', axis=1)
    
    kmeans_l2 = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    y_pred_l2 = kmeans_l2.fit_predict(feats_l2)
    
    results['Spherical KMeans (L2)'] = {
        'ARI': adjusted_rand_score(y_true, y_pred_l2),
        'NMI': normalized_mutual_info_score(y_true, y_pred_l2),
        'Acc': cluster_accuracy(y_true, y_pred_l2),
        'y_pred': y_pred_l2
    }
    
    # ========== 3. PCA + KMeans ==========
    pca_dims = [128, 64, 32]
    for pca_dim in pca_dims:
        if pca_dim >= all_feats.shape[1]:
            continue
        print(f"\n[INFO] Method 3: PCA({pca_dim}) + K-Means...")
        pca = PCA(n_components=pca_dim, random_state=42)
        feats_pca = pca.fit_transform(all_feats)
        explained_var = pca.explained_variance_ratio_.sum()
        print(f"  PCA explained variance: {explained_var:.4f}")
        
        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        y_pred_pca = kmeans_pca.fit_predict(feats_pca)
        
        results[f'PCA({pca_dim}) + KMeans'] = {
            'ARI': adjusted_rand_score(y_true, y_pred_pca),
            'NMI': normalized_mutual_info_score(y_true, y_pred_pca),
            'Acc': cluster_accuracy(y_true, y_pred_pca),
            'y_pred': y_pred_pca,
            'explained_var': explained_var
        }
    
    # ========== 4. L2 + PCA + KMeans (Combined) ==========
    print(f"\n[INFO] Method 4: L2 + PCA(64) + K-Means...")
    pca_combined = PCA(n_components=64, random_state=42)
    feats_l2_pca = pca_combined.fit_transform(feats_l2)
    
    kmeans_l2_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    y_pred_l2_pca = kmeans_l2_pca.fit_predict(feats_l2_pca)
    
    results['L2 + PCA(64) + KMeans'] = {
        'ARI': adjusted_rand_score(y_true, y_pred_l2_pca),
        'NMI': normalized_mutual_info_score(y_true, y_pred_l2_pca),
        'Acc': cluster_accuracy(y_true, y_pred_l2_pca),
        'y_pred': y_pred_l2_pca
    }
    
    # ========== 5. Linear Probe (Logistic Regression) ==========
    print(f"\n[INFO] Method 5: Linear Probe (Logistic Regression) with 5-fold CV...")
    
    # 使用 L2 归一化特征做线性探针（ViT 特征更适合）
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 存储所有线性探针的配置，用于后续选择最佳模型
    probe_configs = {}
    
    # LogReg on raw features
    logreg_raw = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    scores_logreg_raw = cross_val_score(logreg_raw, all_feats, y_true, cv=cv, scoring='accuracy')
    results['Linear Probe (Raw)'] = {
        'Acc_mean': scores_logreg_raw.mean(),
        'Acc_std': scores_logreg_raw.std(),
        'type': 'probe'
    }
    probe_configs['Linear Probe (Raw)'] = {
        'model_class': LogisticRegression,
        'model_params': {'max_iter': 1000, 'random_state': 42, 'n_jobs': -1},
        'features': all_feats,
        'acc': scores_logreg_raw.mean()
    }
    print(f"  LogReg (Raw): {scores_logreg_raw.mean():.4f} ± {scores_logreg_raw.std():.4f}")
    
    # LogReg on L2 normalized features
    logreg_l2 = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    scores_logreg_l2 = cross_val_score(logreg_l2, feats_l2, y_true, cv=cv, scoring='accuracy')
    results['Linear Probe (L2)'] = {
        'Acc_mean': scores_logreg_l2.mean(),
        'Acc_std': scores_logreg_l2.std(),
        'type': 'probe'
    }
    probe_configs['Linear Probe (L2)'] = {
        'model_class': LogisticRegression,
        'model_params': {'max_iter': 1000, 'random_state': 42, 'n_jobs': -1},
        'features': feats_l2,
        'acc': scores_logreg_l2.mean()
    }
    print(f"  LogReg (L2):  {scores_logreg_l2.mean():.4f} ± {scores_logreg_l2.std():.4f}")
    
    # ========== 6. Linear SVM ==========
    print(f"\n[INFO] Method 6: Linear SVM with 5-fold CV...")
    svm_l2 = LinearSVC(max_iter=2000, random_state=42, dual='auto')
    scores_svm_l2 = cross_val_score(svm_l2, feats_l2, y_true, cv=cv, scoring='accuracy')
    results['Linear SVM (L2)'] = {
        'Acc_mean': scores_svm_l2.mean(),
        'Acc_std': scores_svm_l2.std(),
        'type': 'probe'
    }
    probe_configs['Linear SVM (L2)'] = {
        'model_class': LinearSVC,
        'model_params': {'max_iter': 2000, 'random_state': 42, 'dual': 'auto'},
        'features': feats_l2,
        'acc': scores_svm_l2.mean()
    }
    print(f"  LinearSVM (L2): {scores_svm_l2.mean():.4f} ± {scores_svm_l2.std():.4f}")
    
    # ========== 7. 训练最佳分类模型并生成预测 ==========
    print(f"\n[INFO] Training best classifier on full dataset...")
    
    # 找到最佳线性探针
    best_probe_name = max(probe_configs.keys(), key=lambda k: probe_configs[k]['acc'])
    best_config = probe_configs[best_probe_name]
    
    print(f"  Best probe: {best_probe_name} (CV Acc: {best_config['acc']:.4f})")
    
    # 在全数据上训练最佳模型
    best_classifier = best_config['model_class'](**best_config['model_params'])
    best_classifier.fit(best_config['features'], y_true)
    
    # 生成分类预测
    y_pred_classifier = best_classifier.predict(best_config['features'])
    classifier_acc = accuracy_score(y_true, y_pred_classifier)
    
    print(f"  Full dataset training accuracy: {classifier_acc:.4f}")
    
    # 生成分类报告
    print("\n" + "=" * 80)
    print(f"Best Classifier: {best_probe_name}")
    print("=" * 80)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_classifier, target_names=unique_cities))
    
    # 保存分类预测结果到 results
    results['Best Classifier'] = {
        'name': best_probe_name,
        'y_pred': y_pred_classifier,
        'accuracy': classifier_acc,
        'type': 'classifier'
    }
    
    # ========== 打印对比结果表格 ==========
    print("\n" + "=" * 80)
    print("聚类与分类评估结果对比")
    print("=" * 80)
    
    print("\n【聚类方法对比】")
    print("-" * 60)
    print(f"{'Method':<30} {'ARI':>10} {'NMI':>10} {'Acc':>10}")
    print("-" * 60)
    
    for name, res in results.items():
        if res.get('type') not in ('probe', 'classifier'):
            print(f"{name:<30} {res['ARI']:>10.4f} {res['NMI']:>10.4f} {res['Acc']:>10.4f}")
    
    print("\n【线性探针对比 (5-fold CV)】")
    print("-" * 60)
    print(f"{'Method':<30} {'Accuracy':>20}")
    print("-" * 60)
    
    for name, res in results.items():
        if res.get('type') == 'probe':
            print(f"{name:<30} {res['Acc_mean']:>10.4f} ± {res['Acc_std']:.4f}")
    
    # ========== 解读 ==========
    print("\n" + "=" * 80)
    print("结果解读")
    print("=" * 80)
    
    # 找出最佳聚类方法（排除 probe 和 classifier）
    best_cluster = max([(k, v) for k, v in results.items() if v.get('type') not in ('probe', 'classifier')], 
                       key=lambda x: x[1]['Acc'])
    best_probe = max([(k, v) for k, v in results.items() if v.get('type') == 'probe'], 
                     key=lambda x: x[1]['Acc_mean'])
    
    print(f"\n最佳聚类方法: {best_cluster[0]}")
    print(f"  ARI={best_cluster[1]['ARI']:.4f}, NMI={best_cluster[1]['NMI']:.4f}, Acc={best_cluster[1]['Acc']:.4f}")
    
    print(f"\n最佳线性探针: {best_probe[0]}")
    print(f"  Accuracy={best_probe[1]['Acc_mean']:.4f} ± {best_probe[1]['Acc_std']:.4f}")
    
    # 诊断
    probe_acc = best_probe[1]['Acc_mean']
    cluster_acc = best_cluster[1]['Acc']
    
    print("\n【诊断分析】")
    if probe_acc > 0.85:
        print("✓ 线性探针准确率 > 85%，说明特征本身线性可分性很强！")
        if cluster_acc < probe_acc - 0.1:
            print("  → 聚类效果较差可能是因为 K-Means 的欧氏距离假设不适合，而非特征问题")
            print("  → 建议：使用监督/半监督方法，或尝试其他聚类算法（如 Spectral Clustering）")
    elif probe_acc > 0.70:
        print("△ 线性探针准确率在 70-85%，特征有一定区分能力，但还有提升空间")
        print("  → 建议：尝试微调模型，或增加数据增强")
    else:
        print("✗ 线性探针准确率 < 70%，说明当前特征对城市的区分能力有限")
        print("  → 建议：考虑微调 SatDINO，或使用其他预训练模型")
    
    # 选择最佳聚类结果用于可视化
    y_pred = best_cluster[1]['y_pred']
    ari = best_cluster[1]['ARI']
    nmi = best_cluster[1]['NMI']
    acc = best_cluster[1]['Acc']
    best_method_name = best_cluster[0]
    
    # 获取分类器预测结果
    y_pred_clf = results['Best Classifier']['y_pred']
    clf_acc = results['Best Classifier']['accuracy']
    best_clf_name = results['Best Classifier']['name']
    
    # t-SNE 可视化 (使用 L2 归一化特征，对 ViT 特征更友好)
    print("\n[INFO] Running t-SNE for visualization (on L2 normalized features)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_feats) - 1))
    feats_2d = tsne.fit_transform(feats_l2)
    
    # ========== 图1：聚类对比图 ==========
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # 左图：按真实城市标签着色
    ax1 = axes[0]
    scatter1 = ax1.scatter(feats_2d[:, 0], feats_2d[:, 1], c=y_true, cmap='tab10', alpha=0.7, s=50)
    ax1.set_title("t-SNE: Ground Truth City Labels", fontsize=14)
    ax1.set_xlabel("t-SNE Dimension 1")
    ax1.set_ylabel("t-SNE Dimension 2")
    
    # 添加图例 - 直接使用城市名作为标签
    handles1, _ = scatter1.legend_elements()
    ax1.legend(handles1, unique_cities, title="City", loc="best", fontsize=8)
    
    # 右图：按最佳聚类结果着色
    ax2 = axes[1]
    scatter2 = ax2.scatter(feats_2d[:, 0], feats_2d[:, 1], c=y_pred, cmap='tab10', alpha=0.7, s=50)
    ax2.set_title(f"t-SNE: Best Clustering ({best_method_name})", fontsize=14)
    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    
    # 添加评估指标文本
    textstr = f"ARI: {ari:.3f}\nNMI: {nmi:.3f}\nAcc: {acc:.3f}"
    ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # 保存图片
    output_path = os.path.join(script_dir, "clustering_validation.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[INFO] Visualization saved to: {output_path}")
    plt.close()
    
    # ========== 图1b：分类结果对比图 ==========
    fig_clf, axes_clf = plt.subplots(1, 3, figsize=(20, 6))
    
    # 左图：真实标签
    ax_clf1 = axes_clf[0]
    scatter_clf1 = ax_clf1.scatter(feats_2d[:, 0], feats_2d[:, 1], c=y_true, cmap='tab10', alpha=0.7, s=50)
    ax_clf1.set_title("Ground Truth Labels", fontsize=14)
    ax_clf1.set_xlabel("t-SNE Dimension 1")
    ax_clf1.set_ylabel("t-SNE Dimension 2")
    handles_clf1, _ = scatter_clf1.legend_elements()
    ax_clf1.legend(handles_clf1, unique_cities, title="City", loc="best", fontsize=8)
    
    # 中图：分类器预测结果
    ax_clf2 = axes_clf[1]
    scatter_clf2 = ax_clf2.scatter(feats_2d[:, 0], feats_2d[:, 1], c=y_pred_clf, cmap='tab10', alpha=0.7, s=50)
    ax_clf2.set_title(f"Classifier Prediction ({best_clf_name})", fontsize=14)
    ax_clf2.set_xlabel("t-SNE Dimension 1")
    ax_clf2.set_ylabel("t-SNE Dimension 2")
    ax_clf2.text(0.02, 0.98, f"Accuracy: {clf_acc:.3f}", transform=ax_clf2.transAxes, fontsize=11,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # 右图：分类错误标记（正确=绿色，错误=红色）
    ax_clf3 = axes_clf[2]
    correct_mask = (y_true == y_pred_clf)
    colors_correct = ['#2ecc71' if c else '#e74c3c' for c in correct_mask]
    ax_clf3.scatter(feats_2d[:, 0], feats_2d[:, 1], c=colors_correct, alpha=0.7, s=50)
    ax_clf3.set_title("Classification Errors (Green=Correct, Red=Wrong)", fontsize=14)
    ax_clf3.set_xlabel("t-SNE Dimension 1")
    ax_clf3.set_ylabel("t-SNE Dimension 2")
    
    n_correct = sum(correct_mask)
    n_wrong = len(correct_mask) - n_correct
    ax_clf3.text(0.02, 0.98, f"Correct: {n_correct}\nWrong: {n_wrong}", 
                 transform=ax_clf3.transAxes, fontsize=11,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    output_path_clf = os.path.join(script_dir, "classification_results.png")
    plt.savefig(output_path_clf, dpi=150, bbox_inches='tight')
    print(f"[INFO] Classification results saved to: {output_path_clf}")
    plt.close()
    
    # ========== 图1c：混淆矩阵 ==========
    fig_cm, ax_cm = plt.subplots(figsize=(10, 8))
    
    cm = confusion_matrix(y_true, y_pred_clf)
    
    # 绘制混淆矩阵
    im = ax_cm.imshow(cm, interpolation='nearest', cmap='Blues')
    ax_cm.figure.colorbar(im, ax=ax_cm)
    
    # 设置标签
    ax_cm.set(xticks=np.arange(cm.shape[1]),
              yticks=np.arange(cm.shape[0]),
              xticklabels=unique_cities, 
              yticklabels=unique_cities,
              title=f'Confusion Matrix ({best_clf_name})\nAccuracy: {clf_acc:.4f}',
              ylabel='True Label',
              xlabel='Predicted Label')
    
    # 旋转 x 轴标签
    plt.setp(ax_cm.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # 在格子中添加数字
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax_cm.text(j, i, format(cm[i, j], 'd'),
                      ha="center", va="center",
                      color="white" if cm[i, j] > thresh else "black",
                      fontsize=10)
    
    plt.tight_layout()
    
    output_path_cm = os.path.join(script_dir, "confusion_matrix.png")
    plt.savefig(output_path_cm, dpi=150, bbox_inches='tight')
    print(f"[INFO] Confusion matrix saved to: {output_path_cm}")
    plt.close()
    
    # ========== 图2：方法对比柱状图 ==========
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
    
    # 聚类方法对比（排除 probe 和 classifier）
    cluster_methods = [(k, v) for k, v in results.items() if v.get('type') not in ('probe', 'classifier')]
    method_names = [m[0] for m in cluster_methods]
    aris = [m[1]['ARI'] for m in cluster_methods]
    nmis = [m[1]['NMI'] for m in cluster_methods]
    accs = [m[1]['Acc'] for m in cluster_methods]
    
    x = np.arange(len(method_names))
    width = 0.25
    
    ax_bar1 = axes2[0]
    bars1 = ax_bar1.bar(x - width, aris, width, label='ARI', color='#2ecc71')
    bars2 = ax_bar1.bar(x, nmis, width, label='NMI', color='#3498db')
    bars3 = ax_bar1.bar(x + width, accs, width, label='Accuracy', color='#e74c3c')
    
    ax_bar1.set_ylabel('Score')
    ax_bar1.set_title('Clustering Methods Comparison')
    ax_bar1.set_xticks(x)
    ax_bar1.set_xticklabels(method_names, rotation=45, ha='right', fontsize=9)
    ax_bar1.legend()
    ax_bar1.set_ylim(0, 1.0)
    ax_bar1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    
    # 在柱子上添加数值
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax_bar1.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=7)
    
    # 线性探针对比
    probe_methods = [(k, v) for k, v in results.items() if v.get('type') == 'probe']
    probe_names = [m[0] for m in probe_methods]
    probe_accs = [m[1]['Acc_mean'] for m in probe_methods]
    probe_stds = [m[1]['Acc_std'] for m in probe_methods]
    
    ax_bar2 = axes2[1]
    x2 = np.arange(len(probe_names))
    bars_probe = ax_bar2.bar(x2, probe_accs, yerr=probe_stds, capsize=5, 
                             color='#9b59b6', alpha=0.8)
    
    ax_bar2.set_ylabel('Accuracy')
    ax_bar2.set_title('Linear Probe Methods (5-fold CV)')
    ax_bar2.set_xticks(x2)
    ax_bar2.set_xticklabels(probe_names, rotation=45, ha='right', fontsize=9)
    ax_bar2.set_ylim(0, 1.0)
    ax_bar2.axhline(y=0.85, color='green', linestyle='--', alpha=0.5, label='Good threshold (0.85)')
    ax_bar2.axhline(y=0.70, color='orange', linestyle='--', alpha=0.5, label='Fair threshold (0.70)')
    ax_bar2.legend(fontsize=8)
    
    # 在柱子上添加数值
    for i, bar in enumerate(bars_probe):
        height = bar.get_height()
        ax_bar2.annotate(f'{height:.2f}±{probe_stds[i]:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    output_path2 = os.path.join(script_dir, "clustering_comparison.png")
    plt.savefig(output_path2, dpi=150, bbox_inches='tight')
    print(f"[INFO] Comparison chart saved to: {output_path2}")
    plt.close()
    
    # 额外分析：打印每个聚类中各城市的分布（使用最佳方法）
    print("\n" + "=" * 60)
    print(f"聚类详细分布 ({best_method_name})")
    print("=" * 60)
    
    for cluster_id in range(n_clusters):
        cluster_mask = (y_pred == cluster_id)
        cluster_cities = [city_labels[i] for i in range(len(city_labels)) if cluster_mask[i]]
        print(f"\nCluster {cluster_id} (n={sum(cluster_mask)}):")
        city_counts = defaultdict(int)
        for c in cluster_cities:
            city_counts[c] += 1
        for city, count in sorted(city_counts.items(), key=lambda x: -x[1]):
            print(f"  {city}: {count}")
    
    # 保存特征以供后续使用
    np.save(os.path.join(script_dir, "satdino_feats.npy"), all_feats)
    np.save(os.path.join(script_dir, "satdino_labels.npy"), y_true)
    with open(os.path.join(script_dir, "satdino_paths.txt"), "w", encoding="utf-8") as f:
        for p in all_paths:
            f.write(p + "\n")
    print(f"\n[INFO] Features and labels saved to {script_dir}")


if __name__ == "__main__":
    main()
