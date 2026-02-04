import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from satdino.vision_transformer_satdino import vit_small, LinearClassifier

# 你原来还 import 了 AutoModel / PIL / ToTensor，这里改成更适合 tif 的读法
from torchvision import transforms


# =========================
# ### [新增] 1) 读取 .tif 为 float32 RGB Tensor (C,H,W), range [0,1]
# =========================
def read_tif_as_rgb_tensor(path: str) -> torch.Tensor:
    """
    返回: torch.FloatTensor, shape [3, H, W], 值域 [0,1]
    - 优先使用 rasterio 读取 (支持多波段 & 地理 tif)
    - 备用 tifffile
    - 若只有单波段，则复制成 3 通道
    - 若超过 3 波段，则取前 3 个波段（你也可以改成按 RGB 波段索引）
    """
    ext = os.path.splitext(path)[1].lower()
    assert ext in [".tif", ".tiff"], f"Not a tif: {path}"

    img = None  # numpy, shape [C,H,W]

    # try rasterio
    try:
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read()  # (bands, H, W)
            img = arr
    except Exception:
        # fallback tifffile
        try:
            import tifffile
            arr = tifffile.imread(path)
            # tifffile 可能返回 (H,W) 或 (H,W,C) 或 (C,H,W)
            if arr.ndim == 2:
                img = arr[None, ...]  # (1,H,W)
            elif arr.ndim == 3:
                if arr.shape[0] in (1, 3, 4) and arr.shape[0] < arr.shape[-1]:
                    # (C,H,W)
                    img = arr
                else:
                    # (H,W,C) -> (C,H,W)
                    img = np.transpose(arr, (2, 0, 1))
            else:
                raise ValueError(f"Unexpected tif shape: {arr.shape}")
        except Exception as e:
            raise RuntimeError(
                "Failed to read tif. Please install rasterio or tifffile.\n"
                f"Path: {path}\nError: {e}"
            )

    # 规范通道数
    if img.shape[0] == 1:
        img = np.repeat(img, 3, axis=0)
    elif img.shape[0] >= 3:
        img = img[:3, ...]
    else:
        raise ValueError(f"Invalid channel count: {img.shape[0]} for {path}")

    # 显式缩放到 [0,1]
    img = img.astype(np.float32)
    # 常见遥感 tif 是 uint16 / uint8 / float32
    # - 若是整型：除以 dtype max
    # - 若是浮点：若值域已经在 [0,1] 就不动，否则做一个稳健缩放（按 99% 分位）
    # 注意：这里是通用策略，你也可以改成更严格的 radiometric 处理
    if np.issubdtype(img.dtype, np.integer):
        maxv = float(np.iinfo(img.dtype).max)
        img = img / maxv
    else:
        # 浮点
        mn, mx = float(np.nanmin(img)), float(np.nanmax(img))
        if mx <= 1.0 and mn >= 0.0:
            pass
        else:
            # 稳健缩放：用 1%~99% 分位裁剪后线性归一化
            lo = np.nanpercentile(img, 1)
            hi = np.nanpercentile(img, 99)
            img = np.clip(img, lo, hi)
            img = (img - lo) / (hi - lo + 1e-6)

    img = np.clip(img, 0.0, 1.0)
    return torch.from_numpy(img)  # [3,H,W] float32


# =========================
# ### [修改] 2) 数据集：递归收集 tif (仅包含 crop_ 开头的文件)
# =========================
def collect_tif_paths(root_dir: str):
    paths = []
    for r, _, files in os.walk(root_dir):
        for f in files:
            # 1. 先检查是否是 tif 后缀
            if f.lower().endswith((".tif", ".tiff")):
                # 2. [新增] 检查文件名是否以 "crop_" 开头
                if f.startswith("crop_"):
                    paths.append(os.path.join(r, f))
    paths.sort()
    return paths


class TifFolderDataset(Dataset):
    def __init__(self, tif_paths, transform=None):
        self.tif_paths = tif_paths
        self.transform = transform

    def __len__(self):
        return len(self.tif_paths)

    def __getitem__(self, idx):
        path = self.tif_paths[idx]
        x = read_tif_as_rgb_tensor(path)  # [3,H,W] in [0,1]
        if self.transform is not None:
            x = self.transform(x)
        return x, path


# =========================
# ### [新增] 3) 估计数据集 mean/std（在 Resize+Crop 之后统计，更贴近模型输入分布）
# =========================
@torch.no_grad()
def estimate_mean_std(dataset: Dataset, batch_size=32, num_workers=4, max_samples=2000, device="cpu"):
    """
    估计 mean/std（按通道）
    - max_samples: 为了速度可只采样一部分
    - 统计在 transform(Resize+Crop) 后、Normalize 前的张量
    """
    n = len(dataset)
    if n == 0:
        raise ValueError("Dataset is empty.")

    # 采样索引
    idxs = list(range(n))
    if max_samples is not None and n > max_samples:
        random.shuffle(idxs)
        idxs = idxs[:max_samples]

    # 用子集包装（简单写法：临时 dataset）
    class _Sub(Dataset):
        def __init__(self, base, idxs):
            self.base = base
            self.idxs = idxs
        def __len__(self): return len(self.idxs)
        def __getitem__(self, i): return self.base[self.idxs[i]]

    sub = _Sub(dataset, idxs)

    loader = DataLoader(sub, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    # 累计 sum / sumsq
    ch_sum = torch.zeros(3, device=device)
    ch_sumsq = torch.zeros(3, device=device)
    pixel_count = 0

    for x, _ in loader:
        x = x.to(device, non_blocking=True)  # [B,3,H,W], float
        b, c, h, w = x.shape
        pixels = b * h * w
        ch_sum += x.sum(dim=(0, 2, 3))
        ch_sumsq += (x ** 2).sum(dim=(0, 2, 3))
        pixel_count += pixels

    mean = ch_sum / pixel_count
    var = ch_sumsq / pixel_count - mean ** 2
    std = torch.sqrt(torch.clamp(var, min=1e-12))
    return mean.cpu().tolist(), std.cpu().tolist()


# =========================
# ### [新增] 4) 提取单张 / 批量特征
# =========================
@torch.no_grad()
def extract_features(model, x: torch.Tensor) -> torch.Tensor:
    """
    输入: x [B,3,224,224]
    输出: feat [B,D] (L2 normalized)
    """
    out = model(x)
    # 你的 satdino vit_small 通常直接返回 tensor，但这里仍做健壮兼容
    if isinstance(out, (tuple, list)):
        feat = out[0]
    elif hasattr(out, "pooler_output"):
        feat = out.pooler_output
    elif hasattr(out, "last_hidden_state"):
        feat = out.last_hidden_state[:, 0]
    else:
        feat = out
    feat = torch.nn.functional.normalize(feat, dim=1)
    return feat


@torch.no_grad()
def extract_features_raw(model, x):
    out = model(x)
    if isinstance(out, (tuple, list)):
        feat = out[0]
    elif hasattr(out, "last_hidden_state"):
        feat = out.last_hidden_state[:, 0]
    else:
        feat = out
    return feat

@torch.no_grad()
def cosine(a, b):
    a = torch.nn.functional.normalize(a, dim=1)
    b = torch.nn.functional.normalize(b, dim=1)
    return (a * b).sum(dim=1)

def augmentation_invariance_test(model, x0_tensor_3hw, mean, std, device, n_views=8):
    aug = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.Normalize(mean=mean, std=std),
    ])

    feats = []
    for _ in range(n_views):
        x = aug(x0_tensor_3hw.clone()).unsqueeze(0).to(device)
        f = extract_features_raw(model, x)
        feats.append(f)
    feats = torch.cat(feats, dim=0)  # [n,D]
    feats_n = torch.nn.functional.normalize(feats, dim=1)
    sim = feats_n @ feats_n.t()
    # 取非对角平均
    mask = ~torch.eye(n_views, dtype=torch.bool, device=sim.device)
    mean_sim = sim[mask].mean().item()
    min_sim = sim[mask].min().item()
    return mean_sim, min_sim



# =========================
# main
# =========================
def main():
    # =========================
    # ### [修改] A) 你的 ckpt 加载保持不变，但把 model/head 放到 device
    # =========================
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(script_dir, "checkpoints", "satdino-vit_small-16.pth")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = vit_small(patch_size=16)
    model.load_state_dict(checkpoint["teacher"], strict=True)
    model.to(device).eval()

    # 可选：fMoW 63类线性头（如果你只是提表征/KNN可不需要）
    head = LinearClassifier(model.embed_dim, 63)
    head.load_state_dict(checkpoint["linear_head"], strict=True)
    head.to(device).eval()

    # =========================
    # ### [新增] B) 构建你的数据集（递归找 tif）
    # =========================
    # MMDataset 在项目根目录，不在 SatDINO/SatDINO-main 下
    # 从 script_dir (SatDINO/SatDINO-main/) 向上两级到项目根目录
    project_root = os.path.dirname(os.path.dirname(script_dir))
    dataset_root = os.path.join(project_root, "MMDataset", "Gen_dataset")

    tif_paths = collect_tif_paths(dataset_root)
    if len(tif_paths) == 0:
        raise FileNotFoundError(f"No tif found under: {dataset_root}")

    print(f"[INFO] Found {len(tif_paths)} tif files under: {dataset_root}")

    # =========================
    # ### [新增] C) 先定义“统计用 transform”：Resize+Crop（不做 Normalize）
    #     注意：这里输入已经是 Tensor [3,H,W]，所以不需要 ToTensor
    # =========================
    stats_transform = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(224),
    ])

    ds_for_stats = TifFolderDataset(tif_paths, transform=stats_transform)

    # =========================
    # ### [新增] D) 估计你数据集的 mean/std（建议用 GPU 更快）
    # =========================
    mean, std = estimate_mean_std(
        ds_for_stats,
        batch_size=32,
        num_workers=4,
        max_samples=2000,   # 你可以改大；数据很多时建议先用 2k~10k 近似
        device=device if device == "cuda" else "cpu"
    )
    print(f"[INFO] Estimated mean: {mean}")
    print(f"[INFO] Estimated std : {std}")

    # =========================
    # ### [修改] E) 用你数据集的 mean/std 构建“正式 transform”
    # =========================
    tfm = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=mean, std=std),
    ])

    # =========================
    # ### [新增] F) 读取你指定的那张 tif，提取表征
    # =========================
    target_path = os.path.join(
        project_root,
        "MMDataset", "Gen_dataset",
        "29.558731_106.522964",
        "00_29.639547_106.430019_3000.0",
        "crop_29.639547_106.430019_3000.0_z16.tif"
    )
    if not os.path.exists(target_path):
        # 备用：如果上面的路径不存在，尝试相对当前工作目录的路径
        target_path = "MMDataset/Gen_dataset/29.558731_106.522964/00_29.639547_106.430019_3000.0/crop_29.639547_106.430019_3000.0_z16.tif"
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Target tif not found: {target_path}")

    x = read_tif_as_rgb_tensor(target_path)     # [3,H,W] in [0,1]

    mean_sim, min_sim = augmentation_invariance_test(model, x, mean, std, device)
    print(f"[SANITY] Aug-invariance cosine mean={mean_sim:.4f}, min={min_sim:.4f}")

    
    x = tfm(x).unsqueeze(0).to(device)          # [1,3,224,224]
    feat = extract_features(model, x)           # [1,D]
    print(f"[INFO] Feature shape: {feat.shape}")

    # 可选：用线性头跑一下 logits（这 63 类是 fMoW 的类别，不一定对应你的数据集）
    logits = head(feat)  # [1,63]
    print(f"[INFO] Logits shape: {logits.shape}")

    # =========================
    # ### [新增] G) （可选）批量提取整个数据集的特征并保存
    # =========================
    # ds = TifFolderDataset(tif_paths, transform=tfm)
    # dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    # all_feats = []
    # all_paths = []
    # for bx, bpath in dl:
    #     bx = bx.to(device, non_blocking=True)
    #     bf = extract_features(model, bx).cpu()
    #     all_feats.append(bf)
    #     all_paths.extend(list(bpath))
    # all_feats = torch.cat(all_feats, dim=0).numpy()
    # np.save("satdino_feats.npy", all_feats)
    # with open("satdino_paths.txt", "w", encoding="utf-8") as f:
    #     for p in all_paths:
    #         f.write(p + "\n")
    # print("[INFO] Saved features to satdino_feats.npy and paths to satdino_paths.txt")





if __name__ == "__main__":
    main()
