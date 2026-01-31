"""
离线预计算SatDINO embeddings
遍历所有数据集文件夹，对每个crop_*.tif提取cls_token和空间特征图并保存
同时支持使用PCA对patch tokens进行降维并生成RGB可视化图

用法: 
    cd GIMF-P/MOTSP/POMO
    conda activate satdino
    
    # 方式1: 使用HuggingFace（推荐，自动检测本地缓存或下载模型）
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset --use_hf
    
    # 方式2: 使用HuggingFace本地缓存（离线模式，不联网）
    # 适用于已经下载过模型的情况，缓存位于 ~/.cache/huggingface/hub/models--strakajk--satdino-vit_small-16/
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset --use_hf --local_files_only
    
    # 方式3: 使用本地checkpoint文件
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset --ckpt_path /path/to/satdino-vit_small-16.pth

    # 如果网络问题，可以设置HuggingFace镜像:
    export HF_ENDPOINT=https://hf-mirror.com
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset --use_hf
    
    # 生成PCA可视化图（按照SatDINO原始论文做法）:
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset --use_hf --visualize_pca
    
    # 只生成可视化，不保存embedding:
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset --use_hf --visualize_pca --vis_only

输出:
    在每个包含crop_*.tif的文件夹中生成:
    - satdino_emb_*.npy: cls_token embedding [384] - 用于全局上下文
    - satdino_fmap_*.npy: 空间特征图 [384, 14, 14] - 用于corridor sampling和three-branch fusion
    - satdino_pca_*.png: PCA可视化图 (可选, --visualize_pca)
    
    例如: crop_29.639547_106.430019_3000.0_z16.tif -> 
          satdino_emb_29.639547_106.430019_3000.0_z16.npy (cls_token)
          satdino_fmap_29.639547_106.430019_3000.0_z16.npy (空间特征图)
          satdino_pca_29.639547_106.430019_3000.0_z16.png (PCA可视化)
          
训练时加载:
    - 设置 use_precomputed_satdino=1 启用预计算特征
    - 自动加载 satdino_emb (全局) 和 satdino_fmap (空间) 特征
    - 无需实时运行 SatDINO backbone，大幅减少显存和计算
"""
import os
import glob
import torch
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 添加SatDINO路径
import sys
satdino_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../SatDINO/SatDINO-main"))
sys.path.insert(0, satdino_path)

SATDINO_LOCAL_AVAILABLE = False
SATDINO_HF_AVAILABLE = False

try:
    from satdino.vision_transformer_satdino import vit_small
    SATDINO_LOCAL_AVAILABLE = True
except ImportError:
    pass

try:
    from transformers import AutoModel
    SATDINO_HF_AVAILABLE = True
except ImportError:
    pass

if not SATDINO_LOCAL_AVAILABLE and not SATDINO_HF_AVAILABLE:
    print("Warning: Neither local SatDINO nor HuggingFace transformers available.")
    print("Please install: pip install transformers")


def load_rgb_image(tif_path):
    """加载RGB tif图像，返回[1, 3, H, W] tensor，值域[0,1]"""
    try:
        import rasterio
        with rasterio.open(tif_path) as src:
            img = src.read()  # [C, H, W]
    except ImportError:
        # Fallback to tifffile
        import tifffile
        img = tifffile.imread(tif_path)  # [H, W, C] or [H, W]
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=0)  # [3, H, W]
        elif img.ndim == 3:
            if img.shape[2] <= 4:  # [H, W, C]
                img = img.transpose(2, 0, 1)  # [C, H, W]
    
    # 取前3个波段，归一化到[0,1]
    img = img[:3].astype(np.float32)
    if img.max() > 1:
        img = img / 255.0
    return torch.from_numpy(img).unsqueeze(0)  # [1, 3, H, W]


def extract_cls_token(model, rgb_tensor, mean, std, device):
    """提取cls_token
    
    Args:
        model: SatDINO vit_small模型
        rgb_tensor: [1, 3, H, W] RGB图像tensor
        mean: 归一化均值 [1, 3, 1, 1]
        std: 归一化标准差 [1, 3, 1, 1]
        device: 计算设备
    
    Returns:
        cls_token: [384] numpy array
    """
    rgb_tensor = rgb_tensor.to(device)
    # 归一化
    x = (rgb_tensor - mean) / (std + 1e-6)
    # Resize到224x224（SatDINO标准输入）
    x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    # 提取特征
    with torch.no_grad():
        cls_token = model(x)  # 默认返回cls_token [1, 384]
    return cls_token.cpu().numpy().squeeze()  # [384]


def extract_all_tokens(model, rgb_tensor, mean, std, device):
    """提取cls_token和空间特征图
    
    Args:
        model: SatDINO vit_small模型
        rgb_tensor: [1, 3, H, W] RGB图像tensor
        mean: 归一化均值 [1, 3, 1, 1]
        std: 归一化标准差 [1, 3, 1, 1]
        device: 计算设备
    
    Returns:
        cls_token: [384] numpy array - 全局语义特征
        spatial_fmap: [384, 14, 14] numpy array - 空间特征图 (用于corridor sampling)
        patch_tokens: [196, 384] numpy array - 用于PCA可视化 (可选返回)
    """
    rgb_tensor = rgb_tensor.to(device)
    # 归一化
    x = (rgb_tensor - mean) / (std + 1e-6)
    # Resize到224x224（SatDINO标准输入）
    x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    # 提取特征 (return_all=True 返回所有token)
    with torch.no_grad():
        # 输出形状: [1, num_tokens, 384]
        # token序列: [CLS, patch_0, patch_1, ..., patch_195, gsd_register]
        all_tokens = model(x, return_all=True)  # [1, 198, 384]
    
    all_tokens = all_tokens.cpu().numpy().squeeze()  # [198, 384]
    cls_token = all_tokens[0]  # [384]
    patch_tokens = all_tokens[1:-1]  # [196, 384] (去掉CLS和gsd_register)
    
    # 将 patch_tokens reshape 成空间特征图格式 [384, 14, 14]
    # 用于 corridor sampling 和 three-branch fusion
    num_patches = patch_tokens.shape[0]
    grid_size = int(np.sqrt(num_patches))  # 14 for 196 patches
    spatial_fmap = patch_tokens.T.reshape(384, grid_size, grid_size)  # [384, 14, 14]
    
    return cls_token, spatial_fmap, patch_tokens


def pca_visualization(patch_tokens, output_path, num_components=3):
    """使用PCA对patch tokens进行降维并生成RGB可视化图
    
    按照SatDINO原始论文做法:
    1. 提取图像Patch的嵌入向量 (Patch Embeddings)
    2. 使用主成分分析(PCA)将高维嵌入向量降维到3维
    3. 将降维后的主成分映射到RGB颜色空间
    4. 颜色相似的区域表示它们在特征空间中相似
    
    Args:
        patch_tokens: [num_patches, embed_dim] numpy array (e.g., [196, 384])
        output_path: 输出图像路径
        num_components: PCA降维的维度数 (默认3, 用于RGB)
    
    Returns:
        pca_rgb: [H, W, 3] RGB图像 numpy array (值域0-1)
    """
    num_patches = patch_tokens.shape[0]
    # 计算patch网格大小 (对于224x224输入, patch_size=16, 网格为14x14)
    grid_size = int(np.sqrt(num_patches))
    assert grid_size * grid_size == num_patches, f"Invalid num_patches: {num_patches}"
    
    # PCA降维到3维
    pca = PCA(n_components=num_components)
    pca_features = pca.fit_transform(patch_tokens)  # [196, 3]
    
    # 归一化到[0, 1]范围，用于RGB显示
    # 对每个主成分分别归一化
    pca_min = pca_features.min(axis=0, keepdims=True)
    pca_max = pca_features.max(axis=0, keepdims=True)
    pca_normalized = (pca_features - pca_min) / (pca_max - pca_min + 1e-8)
    
    # reshape到图像格式 [H, W, 3]
    pca_rgb = pca_normalized.reshape(grid_size, grid_size, 3)
    
    # 保存可视化图像
    plt.figure(figsize=(8, 8))
    plt.imshow(pca_rgb)
    plt.axis('off')
    plt.title('SatDINO PCA Feature Visualization')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    
    return pca_rgb


def pca_visualization_with_original(patch_tokens, original_image, output_path, num_components=3, 
                                     interpolation='bilinear'):
    """生成PCA可视化图并与原始图像对比显示
    
    Args:
        patch_tokens: [num_patches, embed_dim] numpy array
        original_image: [H, W, 3] 或 [3, H, W] 原始RGB图像
        output_path: 输出图像路径
        num_components: PCA降维的维度数
        interpolation: 上采样插值方法 ('nearest', 'bilinear', 'bicubic')
    
    Returns:
        pca_rgb: [H, W, 3] RGB图像
    """
    num_patches = patch_tokens.shape[0]
    grid_size = int(np.sqrt(num_patches))
    
    # PCA降维
    pca = PCA(n_components=num_components)
    pca_features = pca.fit_transform(patch_tokens)
    
    # 归一化
    pca_min = pca_features.min(axis=0, keepdims=True)
    pca_max = pca_features.max(axis=0, keepdims=True)
    pca_normalized = (pca_features - pca_min) / (pca_max - pca_min + 1e-8)
    pca_rgb = pca_normalized.reshape(grid_size, grid_size, 3)
    
    # 处理原始图像格式
    if original_image.shape[0] == 3:  # [3, H, W] -> [H, W, 3]
        original_image = original_image.transpose(1, 2, 0)
    if original_image.max() > 1:
        original_image = original_image / 255.0
    
    # 创建对比图 (3列: 原图, PCA平滑, PCA叠加)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 左图: 原始图像
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')
    
    # 中图: PCA可视化 (使用双线性插值平滑)
    from scipy.ndimage import zoom
    # 插值阶数: 0=最近邻, 1=双线性, 3=双三次
    interp_order = {'nearest': 0, 'bilinear': 1, 'bicubic': 3}.get(interpolation, 1)
    scale_h = original_image.shape[0] / grid_size
    scale_w = original_image.shape[1] / grid_size
    pca_rgb_upscaled = zoom(pca_rgb, (scale_h, scale_w, 1), order=interp_order)
    # 确保值在[0,1]范围内
    pca_rgb_upscaled = np.clip(pca_rgb_upscaled, 0, 1)
    
    axes[1].imshow(pca_rgb_upscaled)
    axes[1].set_title(f'PCA Features ({grid_size}x{grid_size} patches)', fontsize=14)
    axes[1].axis('off')
    
    # 右图: 原图与PCA特征叠加
    # 将原图转为灰度作为背景，叠加PCA颜色
    gray_bg = np.mean(original_image, axis=2, keepdims=True)
    alpha = 0.6  # PCA特征的透明度
    overlay = alpha * pca_rgb_upscaled + (1 - alpha) * np.repeat(gray_bg, 3, axis=2)
    overlay = np.clip(overlay, 0, 1)
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay (PCA on grayscale)', fontsize=14)
    axes[2].axis('off')
    
    # 添加说明
    fig.suptitle('SatDINO Feature Visualization: Similar colors = Similar semantic regions', 
                 fontsize=12, style='italic')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return pca_rgb


def find_hf_cache_checkpoint():
    """查找HuggingFace缓存中的checkpoint文件
    
    使用huggingface_hub官方API获取缓存路径，支持自定义HF_HOME等环境变量
    """
    # 方法1: 使用huggingface_hub官方API（推荐，支持自定义缓存路径）
    try:
        from huggingface_hub import try_to_load_from_cache
        cached_path = try_to_load_from_cache(
            repo_id="strakajk/satdino-vit_small-16",
            filename="satdino-vit_small-16.pth"
        )
        if cached_path is not None and not isinstance(cached_path, str):
            # 返回的是_CACHED_NO_EXIST标记，表示文件不存在
            cached_path = None
        if cached_path and os.path.exists(cached_path):
            return cached_path
    except ImportError:
        pass  # huggingface_hub未安装，回退到手动查找
    except Exception:
        pass  # 其他错误，回退到手动查找
    
    # 方法2: 手动查找（回退方案，支持HF_HOME环境变量）
    # 获取HuggingFace缓存根目录
    hf_home = os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
    hf_hub_cache = os.environ.get('HUGGINGFACE_HUB_CACHE', os.path.join(hf_home, 'hub'))
    
    cache_base = os.path.join(hf_hub_cache, "models--strakajk--satdino-vit_small-16")
    
    if not os.path.exists(cache_base):
        return None
    
    # 在snapshots目录下查找
    snapshots_dir = os.path.join(cache_base, "snapshots")
    if not os.path.exists(snapshots_dir):
        return None
    
    # 遍历所有快照版本
    for snapshot_hash in os.listdir(snapshots_dir):
        ckpt_path = os.path.join(snapshots_dir, snapshot_hash, "satdino-vit_small-16.pth")
        if os.path.exists(ckpt_path):
            return ckpt_path
    
    return None


def load_model_from_hf(device='cuda', local_files_only=False):
    """从HuggingFace下载checkpoint并加载模型
    
    Args:
        device: 计算设备
        local_files_only: 是否只使用本地缓存（不联网）
    """
    if not SATDINO_LOCAL_AVAILABLE:
        raise ImportError("Local SatDINO module not available. Check SatDINO installation.")
    
    ckpt_path = None
    
    # 首先尝试查找本地缓存
    cached_path = find_hf_cache_checkpoint()
    if cached_path:
        print(f"Found cached checkpoint at: {cached_path}")
        ckpt_path = cached_path
    elif local_files_only:
        raise FileNotFoundError(
            "No cached checkpoint found and local_files_only=True. "
            "Please download the model first or set local_files_only=False."
        )
    else:
        # 本地缓存不存在，尝试下载
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            raise ImportError("huggingface_hub not installed. Run: pip install huggingface_hub")
        
        print("Downloading SatDINO checkpoint from HuggingFace (strakajk/satdino-vit_small-16)...")
        print("Tip: If download fails, set mirror: export HF_ENDPOINT=https://hf-mirror.com")
        
        # 下载checkpoint文件到缓存
        ckpt_path = hf_hub_download(
            repo_id="strakajk/satdino-vit_small-16",
            filename="satdino-vit_small-16.pth"
        )
        print(f"Checkpoint downloaded to: {ckpt_path}")
    
    # 使用本地satdino模块加载
    model = vit_small(patch_size=16)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['teacher'], strict=True)
    model.to(device).eval()
    print(f"Model loaded successfully on {device}")
    return model


def load_model_from_checkpoint(ckpt_path, device='cuda'):
    """从本地checkpoint加载模型"""
    if not SATDINO_LOCAL_AVAILABLE:
        raise ImportError("Local SatDINO module not available. Check SatDINO installation.")
    
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
    
    print(f"Loading SatDINO model from {ckpt_path}...")
    model = vit_small(patch_size=16)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['teacher'], strict=True)
    model.to(device).eval()
    print(f"Model loaded successfully on {device}")
    return model


def main(dataset_root, ckpt_path=None, device='cuda', force=False, use_hf=False, local_files_only=False,
         extract_patches=True, visualize_pca=False, vis_only=False):
    """主函数
    
    Args:
        dataset_root: 数据集根目录
        ckpt_path: SatDINO checkpoint路径 (use_hf=False时使用)
        device: 计算设备
        force: 是否强制重新计算已存在的embedding
        use_hf: 是否使用HuggingFace加载模型（自动检测本地缓存）
        local_files_only: 是否只使用本地缓存（不联网，配合use_hf使用）
        extract_patches: 是否同时提取空间特征图 (默认True，保存satdino_fmap_*.npy)
        visualize_pca: 是否生成PCA可视化图
        vis_only: 只生成可视化，不保存embedding
    
    输出文件:
        - satdino_emb_*.npy: [384] cls_token - 全局语义特征
        - satdino_fmap_*.npy: [384, 14, 14] 空间特征图 - 用于corridor sampling和three-branch fusion
        - satdino_pca_*.png: PCA可视化图 (可选)
    """
    # 加载模型
    try:
        if use_hf:
            model = load_model_from_hf(device, local_files_only=local_files_only)
        else:
            if ckpt_path is None:
                ckpt_path = os.path.join(satdino_path, "checkpoints", "satdino-vit_small-16.pth")
            model = load_model_from_checkpoint(ckpt_path, device)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\n解决方案:")
        print("  1. 使用HuggingFace在线加载: python precompute_satdino_embeddings.py --use_hf")
        print("  2. 使用镜像: export HF_ENDPOINT=https://hf-mirror.com && python precompute_satdino_embeddings.py --use_hf")
        print("  3. 手动下载checkpoint到指定路径后使用: python precompute_satdino_embeddings.py --ckpt_path /your/path/satdino-vit_small-16.pth")
        print("\n下载链接: https://huggingface.co/strakajk/satdino-vit_small-16/resolve/main/satdino-vit_small-16.pth")
        return
    
    # 归一化参数（SatDINO训练时使用的统计值）
    # 这些值来自数据集统计
    mean = torch.tensor([0.4289243221282959, 0.436435729265213, 0.33658021688461304]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.21734955906867981, 0.20312374830245972, 0.1950448453426361]).view(1, 3, 1, 1).to(device)
    
    # 遍历所有RGB图像
    rgb_files = glob.glob(os.path.join(dataset_root, '**/crop_*.tif'), recursive=True)
    print(f"Found {len(rgb_files)} RGB images")
    
    if len(rgb_files) == 0:
        print(f"No crop_*.tif files found in {dataset_root}")
        return
    
    processed = 0
    skipped = 0
    errors = 0
    vis_generated = 0
    
    for rgb_path in tqdm(rgb_files, desc="Extracting embeddings"):
        # 构建输出路径
        dir_path = os.path.dirname(rgb_path)
        filename = os.path.basename(rgb_path)
        base_suffix = filename.replace('crop_', '').replace('.tif', '')
        
        emb_filename = f'satdino_emb_{base_suffix}.npy'      # cls_token [384]
        fmap_filename = f'satdino_fmap_{base_suffix}.npy'    # 空间特征图 [384, 14, 14]
        pca_filename = f'satdino_pca_{base_suffix}.png'
        
        emb_path = os.path.join(dir_path, emb_filename)
        fmap_path = os.path.join(dir_path, fmap_filename)
        pca_path = os.path.join(dir_path, pca_filename)
        
        # 检查是否需要处理
        if not vis_only:
            # 检查embedding是否已存在
            emb_exists = os.path.exists(emb_path)
            fmap_exists = os.path.exists(fmap_path) if extract_patches else True
            
            if emb_exists and fmap_exists and not force:
                # 如果需要生成可视化，检查可视化是否存在
                if visualize_pca and not os.path.exists(pca_path):
                    pass  # 需要生成可视化
                else:
                    skipped += 1
                    continue
        else:
            # vis_only模式：只检查可视化是否存在
            if os.path.exists(pca_path) and not force:
                skipped += 1
                continue
        
        try:
            # 加载图像
            rgb_tensor = load_rgb_image(rgb_path)
            
            if extract_patches or visualize_pca:
                # 提取所有tokens (包括cls_token、空间特征图、patch_tokens)
                cls_token, spatial_fmap, patch_tokens = extract_all_tokens(model, rgb_tensor, mean, std, device)
                
                if not vis_only:
                    # 保存cls_token [384] - 用于全局上下文
                    np.save(emb_path, cls_token)
                    # 保存空间特征图 [384, 14, 14] - 用于corridor sampling
                    np.save(fmap_path, spatial_fmap)
                
                if visualize_pca:
                    # 生成PCA可视化
                    try:
                        # 读取原始图像用于对比
                        original_img = rgb_tensor.squeeze().numpy()  # [3, H, W]
                        pca_visualization_with_original(patch_tokens, original_img, pca_path)
                        vis_generated += 1
                    except Exception as ve:
                        print(f"\nWarning: PCA visualization failed for {rgb_path}: {ve}")
                        # 即使可视化失败，embedding仍然保存成功
            else:
                # 只提取cls_token
                cls_token = extract_cls_token(model, rgb_tensor, mean, std, device)
                np.save(emb_path, cls_token)
            
            processed += 1
        except Exception as e:
            print(f"\nError processing {rgb_path}: {e}")
            errors += 1
    
    print(f"\nDone!")
    print(f"  Processed: {processed}")
    print(f"  Skipped (already exists): {skipped}")
    print(f"  Errors: {errors}")
    if visualize_pca:
        print(f"  PCA visualizations generated: {vis_generated}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Precompute SatDINO embeddings (cls_token + spatial_fmap) for all RGB images')
    parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset_V1/Gen_dataset',
                        help='Root directory of the dataset')
    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='Path to SatDINO checkpoint (optional if using --use_hf)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--force', action='store_true',
                        help='Force recompute even if embedding already exists')
    parser.add_argument('--use_hf', action='store_true',
                        help='Use HuggingFace to load model (auto-detects local cache or downloads)')
    parser.add_argument('--local_files_only', action='store_true',
                        help='Only use local HuggingFace cache, do not attempt to download (use with --use_hf)')
    parser.add_argument('--no_patches', action='store_true',
                        help='Do not extract spatial feature map (only cls_token, saves space but disables corridor sampling)')
    parser.add_argument('--visualize_pca', action='store_true',
                        help='Generate PCA visualization of patch features (RGB mapping)')
    parser.add_argument('--vis_only', action='store_true',
                        help='Only generate PCA visualizations, do not save embeddings (use with --visualize_pca)')
    args = parser.parse_args()
    
    # 如果vis_only，则必须开启visualize_pca
    if args.vis_only:
        args.visualize_pca = True
    
    main(args.dataset_root, args.ckpt_path, args.device, args.force, args.use_hf, args.local_files_only,
         extract_patches=not args.no_patches, visualize_pca=args.visualize_pca, vis_only=args.vis_only)
