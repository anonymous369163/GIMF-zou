"""
离线预计算SatDINO cls_token embeddings
遍历所有数据集文件夹，对每个crop_*.tif提取cls_token并保存

用法: 
    cd GIMF-P/MOTSP/POMO
    conda activate satdino
    
    # 方式1: 使用HuggingFace在线加载（推荐，自动下载模型）
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset --use_hf
    
    # 方式2: 使用本地checkpoint
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset --ckpt_path /path/to/satdino-vit_small-16.pth

    # 如果网络问题，可以设置HuggingFace镜像:
    export HF_ENDPOINT=https://hf-mirror.com
    python precompute_satdino_embeddings.py --dataset_root ../../../MMDataset/Gen_dataset --use_hf

输出:
    在每个包含crop_*.tif的文件夹中生成对应的satdino_emb_*.npy文件
    例如: crop_29.639547_106.430019_3000.0_z16.tif -> satdino_emb_29.639547_106.430019_3000.0_z16.npy
"""
import os
import glob
import torch
import numpy as np
from tqdm import tqdm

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


def load_model_from_hf(device='cuda'):
    """从HuggingFace下载checkpoint并加载模型"""
    if not SATDINO_LOCAL_AVAILABLE:
        raise ImportError("Local SatDINO module not available. Check SatDINO installation.")
    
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


def main(dataset_root, ckpt_path=None, device='cuda', force=False, use_hf=False):
    """主函数
    
    Args:
        dataset_root: 数据集根目录
        ckpt_path: SatDINO checkpoint路径 (use_hf=False时使用)
        device: 计算设备
        force: 是否强制重新计算已存在的embedding
        use_hf: 是否使用HuggingFace在线加载模型
    """
    # 加载模型
    try:
        if use_hf:
            model = load_model_from_hf(device)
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
    
    for rgb_path in tqdm(rgb_files, desc="Extracting embeddings"):
        # 构建输出路径
        dir_path = os.path.dirname(rgb_path)
        filename = os.path.basename(rgb_path)
        emb_filename = filename.replace('crop_', 'satdino_emb_').replace('.tif', '.npy')
        emb_path = os.path.join(dir_path, emb_filename)
        
        # 跳过已存在的（除非force=True）
        if os.path.exists(emb_path) and not force:
            skipped += 1
            continue
        
        try:
            # 提取并保存
            rgb_tensor = load_rgb_image(rgb_path)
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


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Precompute SatDINO cls_token embeddings for all RGB images')
    parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset',
                        help='Root directory of the dataset')
    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='Path to SatDINO checkpoint (optional if using --use_hf)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--force', action='store_true',
                        help='Force recompute even if embedding already exists')
    parser.add_argument('--use_hf', action='store_true',
                        help='Use HuggingFace to load model online (recommended, auto-downloads)')
    args = parser.parse_args()
    
    main(args.dataset_root, args.ckpt_path, args.device, args.force, args.use_hf)
