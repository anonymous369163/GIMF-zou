"""
测试 basemap 采样功能和 ROI patch 覆盖程度

参数说明：
- smooth_kernel: 对整个basemap图像的预处理参数（对每个像素周围做平均池化）
- roi_k: 每个节点采样时选择的ROI区域大小（例如：roi_k=43 表示43×43像素区域）

使用方法：
    python test_basemap_sampling.py [--synthetic] [--region hangzhou]
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
import glob

# 设置matplotlib后端（避免GUI问题）
import matplotlib
try:
    # 尝试使用非交互式后端（适合服务器环境）
    matplotlib.use('Agg')
except Exception:
    # 如果失败，使用默认后端
    pass

import matplotlib.pyplot as plt
from matplotlib import patches

# 使用非交互式环境最常用的 DejaVu Sans
plt.rcParams['font.sans-serif'] = ['DejaVu Sans'] 
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题 

# 导入BasemapManager用于加载真实basemap
from BasemapManager import BasemapManager
# 从MOTSPModel导入sample_basemap_roi函数，避免重复代码
from MOTSPModel import sample_basemap_roi

def get_bilinear_interpolation_pixels(h, w, H, W):
    """计算双线性插值涉及的像素位置和权重"""
    # 将归一化坐标转换为像素坐标
    # align_corners=True: [0,1] -> [0, H-1] 和 [0, W-1]
    h_pixel = h * (H - 1)
    w_pixel = w * (W - 1)
    
    # 找到四个相邻像素
    h0 = int(np.floor(h_pixel))
    h1 = min(int(np.ceil(h_pixel)), H - 1)
    w0 = int(np.floor(w_pixel))
    w1 = min(int(np.ceil(w_pixel)), W - 1)
    
    # 计算插值权重
    dh = h_pixel - h0
    dw = w_pixel - w0
    
    pixels = [
        (h0, w0, (1 - dh) * (1 - dw)),  # 左上
        (h0, w1, (1 - dh) * dw),         # 右上
        (h1, w0, dh * (1 - dw)),         # 左下
        (h1, w1, dh * dw),               # 右下
    ]
    
    return pixels, (h_pixel, w_pixel)


def visualize_sampling(basemap_original, basemap_smoothed, coords01, 
                       smooth_kernel, roi_k=None, save_path='test_basemap_sampling.png'):
    """可视化采样过程
    
    Args:
        basemap_original: 原始basemap
        basemap_smoothed: 平滑后的basemap
        coords01: 归一化坐标
        smooth_kernel: 平滑kernel大小
        roi_k: ROI patch大小（如果使用ROI采样，默认11）
        save_path: 保存路径
    """
    B, C, H, W = basemap_original.shape
    N = coords01.shape[1]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    title = f'Basemap采样可视化 (H={H}, W={W}, smooth_kernel={smooth_kernel}'
    if roi_k is not None:
        title += f', ROI_k={roi_k}'
    title += ')'
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # 使用第一个通道进行可视化
    bm_orig = basemap_original[0, 0].cpu().numpy()
    bm_smooth = basemap_smoothed[0, 0].cpu().numpy()
    
    # 1. 原始basemap + 采样位置 + ROI patch（如果提供roi_k）或感受野
    ax1 = axes[0, 0]
    im1 = ax1.imshow(bm_orig, cmap='viridis', origin='upper')
    if roi_k is not None:
        ax1.set_title(f'原始Basemap + 采样位置 + ROI Patch ({roi_k}×{roi_k})', fontsize=14, fontweight='bold')
    else:
        ax1.set_title('原始Basemap + 采样位置 + 感受野', fontsize=14, fontweight='bold')
    
    # 用于图例标记
    legend_added_bilinear = False
    legend_added_roi = False
    legend_added_receptive = False
    
    # 为了清晰显示20个节点，减小标记大小
    marker_size = 6 if N > 10 else 10
    
    for i in range(N):
        h, w = coords01[0, i, 0].item(), coords01[0, i, 1].item()
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        
        # 绘制采样点
        ax1.plot(w_pix, h_pix, 'ro', markersize=marker_size, label='采样点' if i == 0 else '')
        
        # 如果提供了roi_k，绘制ROI patch区域
        if roi_k is not None:
            r = (roi_k - 1) // 2  # ROI半径
            h_center = int(round(h_pix))
            w_center = int(round(w_pix))
            
            # 计算ROI边界
            roi_h_min = max(0, h_center - r)
            roi_h_max = min(H - 1, h_center + r)
            roi_w_min = max(0, w_center - r)
            roi_w_max = min(W - 1, w_center + r)
            
            # 绘制ROI区域（绿色半透明填充）
            roi_rect = patches.Rectangle(
                (roi_w_min - 0.5, roi_h_min - 0.5),
                roi_w_max - roi_w_min + 1,
                roi_h_max - roi_h_min + 1,
                linewidth=3, edgecolor='lime', facecolor='lime', 
                alpha=0.3,
                label=f'ROI Patch ({roi_k}×{roi_k})' if not legend_added_roi else ''
            )
            ax1.add_patch(roi_rect)
            legend_added_roi = True
            
            # 在ROI中心标注大小信息（只在前几个节点显示，避免过于拥挤）
            if i < 3:  # 只显示前3个节点的标注
                center_h = (roi_h_min + roi_h_max) / 2
                center_w = (roi_w_min + roi_w_max) / 2
                roi_size_h = roi_h_max - roi_h_min + 1
                roi_size_w = roi_w_max - roi_w_min + 1
                roi_pct_h = roi_size_h / H * 100
                roi_pct_w = roi_size_w / W * 100
                ax1.text(center_w, center_h, f'ROI\n{roi_size_w}×{roi_size_h}\n({roi_pct_w:.1f}%)',
                        ha='center', va='center', fontsize=7, 
                        color='darkgreen', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='lime'))
        else:
            # 如果没有roi_k，显示感受野（保留原有逻辑）
            # 计算双线性插值涉及的像素
            pixels, (h_float, w_float) = get_bilinear_interpolation_pixels(h, w, H, W)
            bilinear_pixels = [(p[0], p[1]) for p in pixels if p[2] > 0.001]
            
            # 计算完整的感受野范围（包括平滑kernel的影响）
            affected_pixels = set()
            
            if smooth_kernel > 1:
                k_half = smooth_kernel // 2
                # 计算所有受影响的像素（包括平滑kernel的影响）
                for h_idx, w_idx, weight in pixels:
                    if weight > 0.001:
                        # 以每个双线性插值像素为中心，扩展kernel范围
                        for dh in range(-k_half, k_half + 1):
                            for dw in range(-k_half, k_half + 1):
                                nh, nw = h_idx + dh, w_idx + dw
                                if 0 <= nh < H and 0 <= nw < W:
                                    affected_pixels.add((nh, nw))
            else:
                # 没有平滑kernel时，感受野就是双线性插值的2x2区域
                for h_idx, w_idx, weight in pixels:
                    if weight > 0.001:
                        affected_pixels.add((h_idx, w_idx))
            
            # 绘制完整感受野范围（半透明青色背景）
            if affected_pixels:
                receptive_h_min = min(p[0] for p in affected_pixels)
                receptive_h_max = max(p[0] for p in affected_pixels)
                receptive_w_min = min(p[1] for p in affected_pixels)
                receptive_w_max = max(p[1] for p in affected_pixels)
                
                # 绘制感受野矩形（半透明）
                receptive_rect = patches.Rectangle(
                    (receptive_w_min - 0.5, receptive_h_min - 0.5),
                    receptive_w_max - receptive_w_min + 1,
                    receptive_h_max - receptive_h_min + 1,
                    linewidth=2, edgecolor='cyan', facecolor='cyan', 
                    alpha=0.25, linestyle='--',
                    label='感受野范围' if not legend_added_receptive else ''
                )
                ax1.add_patch(receptive_rect)
                legend_added_receptive = True
                
                # 在感受野中心标注大小信息
                center_h = (receptive_h_min + receptive_h_max) / 2
                center_w = (receptive_w_min + receptive_w_max) / 2
                rf_size_h = receptive_h_max - receptive_h_min + 1
                rf_size_w = receptive_w_max - receptive_w_min + 1
                rf_pct_h = rf_size_h / H * 100
                rf_pct_w = rf_size_w / W * 100
                ax1.text(center_w, center_h, f'RF\n{rf_size_w}×{rf_size_h}\n({rf_pct_w:.1f}%)',
                        ha='center', va='center', fontsize=7, 
                        color='cyan', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='cyan'))
            
            # 绘制双线性插值涉及的像素（黄色边框，更明显）
            for h_idx, w_idx, weight in pixels:
                if weight > 0.001:
                    rect = patches.Rectangle(
                        (w_idx - 0.5, h_idx - 0.5), 1, 1,
                        linewidth=2, edgecolor='yellow', facecolor='yellow', alpha=0.4,
                        label='双线性插值区域' if not legend_added_bilinear else ''
                    )
                    ax1.add_patch(rect)
                    legend_added_bilinear = True
                    # 只在第一个节点显示权重文字，避免过于拥挤
                    if i == 0:
                        ax1.text(w_idx, h_idx, f'{weight:.2f}', 
                                ha='center', va='center', fontsize=7, 
                                color='black', fontweight='bold')
    
    ax1.set_xlabel('W (宽度)', fontsize=12)
    ax1.set_ylabel('H (高度)', fontsize=12)
    ax1.legend(loc='upper right', fontsize=9)
    plt.colorbar(im1, ax=ax1)
    
    # 2. 平滑后的basemap + 采样位置
    ax2 = axes[0, 1]
    im2 = ax2.imshow(bm_smooth, cmap='viridis', origin='upper')
    ax2.set_title(f'平滑后Basemap (kernel={smooth_kernel}) + 采样位置', 
                 fontsize=14, fontweight='bold')
    
    for i in range(N):
        h, w = coords01[0, i, 0].item(), coords01[0, i, 1].item()
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        ax2.plot(w_pix, h_pix, 'ro', markersize=marker_size)
    
    ax2.set_xlabel('W (宽度)', fontsize=12)
    ax2.set_ylabel('H (高度)', fontsize=12)
    plt.colorbar(im2, ax=ax2)
    
    # 3. 放大显示第一个采样点周围的区域
    if N > 0:
        ax3 = axes[1, 0]
        h, w = coords01[0, 0, 0].item(), coords01[0, 0, 1].item()
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        
        # 显示周围区域（扩大显示范围，如果使用ROI则显示ROI范围）
        if roi_k is not None:
            margin = max((roi_k - 1) // 2 + 5, smooth_kernel + 2)
        else:
            margin = max(5, smooth_kernel + 2)
        h_min = max(0, int(h_pix) - margin)
        h_max = min(H, int(h_pix) + margin + 1)
        w_min = max(0, int(w_pix) - margin)
        w_max = min(W, int(w_pix) + margin + 1)
        
        crop_orig = bm_orig[h_min:h_max, w_min:w_max]
        im3 = ax3.imshow(crop_orig, cmap='viridis', origin='upper', 
                        extent=[w_min-0.5, w_max-0.5, h_max-0.5, h_min-0.5])
        
        if roi_k is not None:
            ax3.set_title(f'采样点1周围区域 (放大视图) - ROI Patch ({roi_k}×{roi_k})', fontsize=14, fontweight='bold')
        else:
            ax3.set_title(f'采样点1周围区域 (放大视图)', fontsize=14, fontweight='bold')
        
        # 绘制采样点
        ax3.plot(w_pix, h_pix, 'ro', markersize=12, label='采样位置')
        
        # 如果使用ROI，绘制ROI区域
        if roi_k is not None:
            r = (roi_k - 1) // 2
            h_center = int(round(h_pix))
            w_center = int(round(w_pix))
            roi_h_min = max(0, h_center - r)
            roi_h_max = min(H - 1, h_center + r)
            roi_w_min = max(0, w_center - r)
            roi_w_max = min(W - 1, w_center + r)
            
            # 绘制ROI边框（绿色粗边框）
            roi_rect = patches.Rectangle(
                (roi_w_min - 0.5, roi_h_min - 0.5),
                roi_w_max - roi_w_min + 1,
                roi_h_max - roi_h_min + 1,
                linewidth=4, edgecolor='lime', facecolor='none',
                label=f'ROI Patch ({roi_k}×{roi_k})'
            )
            ax3.add_patch(roi_rect)
            
            # 填充ROI区域（半透明）
            for ph in range(roi_h_min, roi_h_max + 1):
                for pw in range(roi_w_min, roi_w_max + 1):
                    if h_min <= ph < h_max and w_min <= pw < w_max:
                        rect = patches.Rectangle(
                            (pw - 0.5, ph - 0.5), 1, 1,
                            linewidth=0, facecolor='lime', alpha=0.2
                        )
                        ax3.add_patch(rect)
        else:
            # 如果没有ROI，绘制双线性插值涉及的像素
            pixels, _ = get_bilinear_interpolation_pixels(h, w, H, W)
            for h_idx, w_idx, weight in pixels:
                if weight > 0.01:
                    rect = patches.Rectangle(
                        (w_idx - 0.5, h_idx - 0.5), 1, 1,
                        linewidth=3, edgecolor='yellow', facecolor='none', alpha=0.8
                    )
                    ax3.add_patch(rect)
                    ax3.text(w_idx, h_idx, f'{weight:.2f}', 
                            ha='center', va='center', fontsize=10, color='yellow', fontweight='bold')
            
            # 绘制平滑kernel的影响范围（如果启用）
            if smooth_kernel > 1:
                for dh in range(-smooth_kernel//2, smooth_kernel//2 + 1):
                    for dw in range(-smooth_kernel//2, smooth_kernel//2 + 1):
                        h_smooth = int(h_pix) + dh
                        w_smooth = int(w_pix) + dw
                        if 0 <= h_smooth < H and 0 <= w_smooth < W:
                            circle = patches.Circle(
                                (w_smooth, h_smooth), 0.3,
                                color='cyan', alpha=0.3, fill=True
                            )
                            ax3.add_patch(circle)
        
        ax3.set_xlabel('W (宽度)', fontsize=12)
        ax3.set_ylabel('H (高度)', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        plt.colorbar(im3, ax=ax3)
    
    # 4. ROI采样值展示（使用roi_k=11作为示例）
    ax4 = axes[1, 1]
    # 使用ROI采样代替单点采样
    roi_feat = sample_basemap_roi(basemap_original, coords01, k=11, pool='mean')
    
    x = np.arange(N)
    ax4.bar(x, roi_feat[0, :, 0].cpu().numpy(), alpha=0.7, color='steelblue')
    ax4.set_xlabel('节点索引', fontsize=12)
    ax4.set_ylabel('采样值', fontsize=12)
    ax4.set_title('ROI采样值 (11×11, mean pooling)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"可视化结果已保存到: {save_path}")
    return fig


def load_real_basemap(resolution=256, dataset_root=None, region='hangzhou'):
    """
    加载真实的basemap数据（mask_prob_*.tif）
    
    Args:
        resolution: 目标分辨率（与训练时一致，默认256）
        dataset_root: 数据集根目录（默认自动检测）
        region: 区域名称（hangzhou, shanghai等）
    
    Returns:
        basemap: torch.Tensor (1, 1, H, W) 处理后的basemap
        basemap_path: 原始文件路径
    """
    # 区域坐标映射
    REGION_MAPPING = {
        'hangzhou': '30.256330_120.159448',
        'shanghai': '31.240186_121.496062',
        'chongqing': '29.558731_106.522964',
        'chengdu': '30.657398_104.065859',
        'lasa': '29.657377_91.117333',
        'xian': '34.269888_108.947180',
        'shenyang': '41.796906_123.410659',
        'hegang': '47.332394_130.278898',
    }
    
    # 自动检测数据集路径（使用相对路径，相对于脚本所在目录）
    if dataset_root is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        possible_roots = [
            os.path.join(script_dir, '../../../MMDataset/Gen_dataset'),  # 相对于POMO目录
        ]
        for root in possible_roots:
            if os.path.exists(root):
                dataset_root = root
                break
    
    if dataset_root is None or not os.path.exists(dataset_root):
        raise FileNotFoundError(f"无法找到数据集目录，请指定 dataset_root 参数")
    
    # 获取区域坐标
    region_coord = REGION_MAPPING.get(region.lower(), region)
    region_path = os.path.join(dataset_root, region_coord)
    
    if not os.path.exists(region_path):
        raise FileNotFoundError(f"区域路径不存在: {region_path}")
    
    # 查找mask_prob文件
    basemap_files = glob.glob(os.path.join(region_path, '*', 'mask_prob_*.tif'))
    
    if not basemap_files:
        raise FileNotFoundError(f"在 {region_path} 中未找到 mask_prob_*.tif 文件")
    
    # 使用第一个找到的文件
    basemap_path = basemap_files[0]
    print(f"加载真实basemap: {basemap_path}")
    
    # 使用BasemapManager加载和缩放
    manager = BasemapManager(cache_dir='data/basemap_cache')
    basemap_tensor = manager.get_basemap(
        basemap_path=basemap_path,
        resolution=resolution,
        downscale_method='AREA'
    )
    
    # 转换为 (1, 1, H, W) 格式
    basemap = basemap_tensor.unsqueeze(0).unsqueeze(0)
    
    print(f"  处理后尺寸: {basemap.shape}")
    print(f"  值范围: [{basemap.min().item():.4f}, {basemap.max().item():.4f}]")
    
    return basemap, basemap_path


def compute_roi_coverage(coords01, H, W, roi_k):
    """计算ROI覆盖程度统计"""
    N = coords01.shape[1]
    covered_pixels = set()
    roi_areas = []
    pixel_coverage_count = {}
    
    for i in range(N):
        h, w = coords01[0, i, 0].item(), coords01[0, i, 1].item()
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        r = (roi_k - 1) // 2
        h_center = int(round(h_pix))
        w_center = int(round(w_pix))
        
        roi_h_min = max(0, h_center - r)
        roi_h_max = min(H - 1, h_center + r)
        roi_w_min = max(0, w_center - r)
        roi_w_max = min(W - 1, w_center + r)
        
        roi_pixels = set()
        for ph in range(roi_h_min, roi_h_max + 1):
            for pw in range(roi_w_min, roi_w_max + 1):
                covered_pixels.add((ph, pw))
                roi_pixels.add((ph, pw))
                pixel_coverage_count[(ph, pw)] = pixel_coverage_count.get((ph, pw), 0) + 1
        
        roi_areas.append(len(roi_pixels))
    
    return covered_pixels, roi_areas, pixel_coverage_count


def load_real_coords_from_npz(dataset_root=None, region='hangzhou', num_nodes=5, random_sample=True):
    """
    从真实的npz数据集中加载节点坐标
    
    Args:
        dataset_root: 数据集根目录
        region: 区域名称
        num_nodes: 要加载的节点数量
        random_sample: 是否随机采样节点（True）或取前N个（False）
    
    Returns:
        coords01: torch.Tensor (1, N, 2) 归一化坐标
    """
    REGION_MAPPING = {
        'hangzhou': '30.256330_120.159448',
        'shanghai': '31.240186_121.496062',
    }
    
    if dataset_root is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        possible_roots = [
            os.path.join(script_dir, '../../../MMDataset/Gen_dataset'),
        ]
        for root in possible_roots:
            if os.path.exists(root):
                dataset_root = root
                break
    
    if dataset_root is None:
        return None
    
    region_coord = REGION_MAPPING.get(region.lower(), region)
    region_path = os.path.join(dataset_root, region_coord)
    
    if not os.path.exists(region_path):
        return None
    
    # 查找npz文件
    npz_files = glob.glob(os.path.join(region_path, '*', 'distance_dataset_train_*.npz'))
    
    if not npz_files:
        return None
    
    # 加载第一个npz文件
    npz_path = npz_files[0]
    print(f"从真实数据集加载坐标: {npz_path}")
    
    data = np.load(npz_path)
    # 假设coordinates存储在 'problems' 或 'coords' 键中
    if 'problems' in data:
        all_coords = data['problems']  # (num_samples, num_nodes, 2)
    elif 'coords' in data:
        all_coords = data['coords']
    else:
        print(f"  NPZ文件中未找到坐标数据，使用随机坐标")
        return None
    
    # 取第一个样本的所有节点
    sample_coords = all_coords[0, :, :2]  # (total_nodes, 2)
    total_available = sample_coords.shape[0]
    
    if random_sample and total_available >= num_nodes:
        # 随机采样N个节点
        indices = np.random.choice(total_available, size=num_nodes, replace=False)
        coords = sample_coords[indices]  # (N, 2)
        print(f"  从 {total_available} 个节点中随机采样了 {num_nodes} 个节点")
    else:
        # 取前N个节点
        coords = sample_coords[:num_nodes, :2]  # (N, 2)
        print(f"  加载了前 {num_nodes} 个节点（共 {total_available} 个可用）")
    
    coords01 = torch.from_numpy(coords).float().unsqueeze(0)  # (1, N, 2)
    
    print(f"  坐标范围: [{coords01.min().item():.4f}, {coords01.max().item():.4f}]")
    
    return coords01


def visualize_multi_resolution(region='hangzhou', resolutions=None, patch_size=16, save_path='test_basemap_multi_resolution.png'):
    """
    可视化不同分辨率下的basemap对比
    
    Args:
        region: 区域名称
        resolutions: 分辨率列表，默认 [512, 256, 128, 64]
        patch_size: patch大小，用于绘制网格（默认16）
        save_path: 保存路径
    """
    import math
    
    if resolutions is None:
        # 根据 patch_size 自动选择合适的分辨率列表
        if patch_size >= 96:
            # 大 patch_size 需要更高分辨率才能有足够的 patches
            resolutions = [576, 384, 288, 192]  # 对应 6×6, 4×4, 3×3, 2×2 patches
        elif patch_size >= 48:
            resolutions = [288, 192, 144, 96]  # 对应 6×6, 4×4, 3×3, 2×2 patches
        else:
            resolutions = [512, 256, 128, 64]  # 对应 32×32, 16×16, 8×8, 4×4 patches (patch_size=16)
    
    # 计算子图布局
    n_res = len(resolutions)
    n_cols = min(4, n_res)
    n_rows = (n_res + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle(f'Basemap Multi-Resolution Comparison ({region})', fontsize=16, fontweight='bold')
    
    # 加载不同分辨率的basemap
    manager = BasemapManager(cache_dir='data/basemap_cache')
    
    # 找到basemap文件
    REGION_MAPPING = {
        'hangzhou': '30.256330_120.159448',
        'shanghai': '31.240186_121.496062',
        'chongqing': '29.558731_106.522964',
        'chengdu': '30.657398_104.065859',
        'lasa': '29.657377_91.117333',
        'xian': '34.269888_108.947180',
        'shenyang': '41.796906_123.410659',
        'hegang': '47.332394_130.278898',
    }
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_root = None
    possible_roots = [
        os.path.join(script_dir, '../../../MMDataset/Gen_dataset'),
    ]
    for root in possible_roots:
        if os.path.exists(root):
            dataset_root = root
            break
    
    if dataset_root is None:
        print("无法找到数据集目录")
        return
    
    region_coord = REGION_MAPPING.get(region.lower(), region)
    region_path = os.path.join(dataset_root, region_coord)
    basemap_files = glob.glob(os.path.join(region_path, '*', 'mask_prob_*.tif'))
    
    if not basemap_files:
        print(f"在 {region_path} 中未找到 mask_prob_*.tif 文件")
        return
    
    basemap_path = basemap_files[0]
    print(f"加载basemap: {basemap_path}")
    
    # 生成随机节点坐标（用于展示）
    np.random.seed(42)
    N = 20
    coords = np.array([[np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)] for _ in range(N)])
    
    for idx, res in enumerate(resolutions):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        # 加载指定分辨率的basemap
        basemap_tensor = manager.get_basemap(
            basemap_path=basemap_path,
            resolution=res,
            downscale_method='AREA'
        )
        basemap_np = basemap_tensor.numpy()
        
        # 显示basemap
        im = ax.imshow(basemap_np, cmap='viridis', origin='upper')
        
        # 绘制节点位置
        for i in range(N):
            h_pix = coords[i, 0] * (res - 1)
            w_pix = coords[i, 1] * (res - 1)
            ax.plot(w_pix, h_pix, 'ro', markersize=max(3, 8 - res // 50))
        
        # 计算对应的patch数量
        n_patches = res // patch_size
        
        # 添加patch网格（根据分辨率调整线宽）
        line_width = 0.5 if res <= 256 else 0.3
        for i in range(1, n_patches):
            ax.axhline(y=i * patch_size - 0.5, color='white', linestyle='--', alpha=0.5, linewidth=line_width)
            ax.axvline(x=i * patch_size - 0.5, color='white', linestyle='--', alpha=0.5, linewidth=line_width)
        
        ax.set_title(f'Resolution: {res}×{res}\n'
                    f'Patches: {n_patches}×{n_patches}={n_patches**2} (patch_size={patch_size})\n'
                    f'Value range: [{basemap_np.min():.3f}, {basemap_np.max():.3f}]',
                    fontsize=10)
        ax.set_xlabel(f'Width ({res} pixels)')
        ax.set_ylabel(f'Height ({res} pixels)')
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    # 隐藏多余的子图
    for idx in range(n_res, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n多分辨率对比图已保存到: {save_path}")
    
    # 打印分辨率对应的配置建议
    print("\n" + "="*80)
    print(f"分辨率与参数对应关系（problem_size=20, patch_size={patch_size}）：")
    print("="*80)
    print(f"{'Resolution':<12} {'pixel_density':<15} {'patch_size':<12} {'Patches':<12} {'Image Tokens':<15}")
    print("-"*80)
    
    for res in resolutions:
        # 反推 pixel_density
        # img_size = ceil(sqrt(20) * pixel_density / patch_size) * patch_size
        pd_approx = res / (20 ** 0.5)
        n_patches = res // patch_size
        img_tokens = n_patches ** 2
        print(f"{res:<12} ~{pd_approx:<14.0f} {patch_size:<12} {n_patches}×{n_patches}={n_patches**2:<6} {img_tokens:<15}")
    
    return fig


def main(use_real_data=True, region='hangzhou', resolution=None, patch_size=16, compare_resolutions=False):
    """主测试函数
    
    Args:
        use_real_data: 是否使用真实数据（True）或合成数据（False）
        region: 使用真实数据时的区域（hangzhou, shanghai等）
        resolution: 指定分辨率（默认256，可设为144/96/48等）
        patch_size: patch大小（默认16）
        compare_resolutions: 是否生成多分辨率对比图
    """
    # 如果要对比多分辨率
    if compare_resolutions:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, 'output')
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'test_basemap_multi_resolution_patch{patch_size}.png')
        visualize_multi_resolution(region=region, patch_size=patch_size, save_path=save_path)
        return
    
    # 设置参数（与训练脚本一致）
    H = W = resolution if resolution else 256  # 可指定分辨率
    N = 20  # 测试节点数量（随机采样20个节点）
    smooth_kernel = 3  # 与训练脚本一致
    
    # ROI大小根据分辨率自适应调整（保持相对覆盖比例）
    # 原始：256分辨率下 roi_k=43，约占 16.8%
    roi_k = max(5, int(43 * H / 256))  # 按比例缩放，最小5
    if roi_k % 2 == 0:
        roi_k += 1  # 确保是奇数
    
    print("="*80)
    print("Basemap采样测试程序")
    print("="*80)
    print(f"数据模式: {'真实数据' if use_real_data else '合成数据'}")
    print(f"Basemap尺寸: {H} x {W}")
    print(f"平滑kernel: {smooth_kernel} x {smooth_kernel}")
    print(f"ROI patch大小: {roi_k} x {roi_k}")
    print(f"测试节点数: {N}")
    
    basemap_path = None
    
    if use_real_data:
        # 加载真实basemap（mask_prob_*.tif -> 指定分辨率）
        try:
            basemap, basemap_path = load_real_basemap(
                resolution=H,  # 使用指定的分辨率
                region=region
            )
            print(f"\n成功加载真实basemap!")
            
            # 尝试加载真实坐标（随机采样）
            real_coords = load_real_coords_from_npz(region=region, num_nodes=N, random_sample=True)
            if real_coords is not None:
                coords01 = real_coords
                print(f"使用真实节点坐标（随机采样）")
            else:
                # 使用随机生成的测试坐标
                np.random.seed(42)  # 设置随机种子以便复现
                coords01 = torch.tensor([[
                    [np.random.uniform(0.05, 0.95), np.random.uniform(0.05, 0.95)]
                    for _ in range(N)
                ]], dtype=torch.float32)
                print(f"使用随机生成的测试坐标")
                
        except Exception as e:
            print(f"\n加载真实数据失败: {e}")
            print("回退到合成数据模式...")
            use_real_data = False
    
    if not use_real_data:
        # 创建合成测试basemap
        basemap = torch.zeros(1, 1, H, W)
        
        # 添加一些特征模式
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        basemap[0, 0] = (torch.sin(x / 20) * torch.cos(y / 20) + 1) / 2
        basemap[0, 0] += 0.3 * (torch.rand(H, W) - 0.5)  # 添加噪声
        
        # 创建随机测试节点坐标（归一化到[0,1]）
        np.random.seed(42)  # 设置随机种子以便复现
        coords01 = torch.tensor([[
            [np.random.uniform(0.05, 0.95), np.random.uniform(0.05, 0.95)]
            for _ in range(N)
        ]], dtype=torch.float32)
    
    # 执行ROI采样（不再使用单点采样）
    sampled = sample_basemap_roi(basemap, coords01, k=roi_k, pool='mean')
    
    # 如果需要平滑basemap用于可视化，可以单独处理
    if smooth_kernel > 1:
        k = int(smooth_kernel)
        basemap_smoothed = F.avg_pool2d(basemap, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
    else:
        basemap_smoothed = basemap
    
    # 生成可视化图像（保存到脚本所在目录的 output 子目录）
    print("\n生成可视化图像...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    if use_real_data:
        save_path = os.path.join(output_dir, f'test_basemap_sampling_real_{H}x{W}.png')
    else:
        save_path = os.path.join(output_dir, f'test_basemap_sampling_{H}x{W}.png')
    visualize_sampling(basemap, basemap_smoothed, coords01, smooth_kernel, roi_k=roi_k, save_path=save_path)
    
    # 计算ROI patch覆盖程度统计
    print("\n" + "="*80)
    print(f"ROI Patch覆盖程度分析（{N}个节点，ROI大小={roi_k}×{roi_k}）")
    print("="*80)
    
    covered_pixels, roi_areas, pixel_coverage_count = compute_roi_coverage(coords01, H, W, roi_k)
    
    total_pixels = H * W
    covered_count = len(covered_pixels)
    coverage_ratio = covered_count / total_pixels * 100
    
    print(f"\n覆盖统计:")
    print(f"  - 总像素数: {total_pixels} ({H}×{W})")
    print(f"  - 被覆盖的像素数: {covered_count}")
    print(f"  - 覆盖率: {coverage_ratio:.2f}%")
    print(f"  - 未覆盖的像素数: {total_pixels - covered_count} ({(100-coverage_ratio):.2f}%)")
    
    print(f"\n每个节点的ROI面积:")
    print(f"  - 理论ROI面积: {roi_k}×{roi_k} = {roi_k**2} 像素")
    print(f"  - 实际ROI面积范围: [{min(roi_areas)}, {max(roi_areas)}] 像素")
    if min(roi_areas) < roi_k**2:
        print(f"  - 注意: 边界节点的ROI会被裁剪，导致面积小于理论值")
    
    # 计算重叠情况
    overlap_count = 0
    for i in range(N):
        h, w = coords01[0, i, 0].item(), coords01[0, i, 1].item()
        h_pix, w_pix = h * (H - 1), w * (W - 1)
        r = (roi_k - 1) // 2
        h_center, w_center = int(round(h_pix)), int(round(w_pix))
        roi_h_min = max(0, h_center - r)
        roi_h_max = min(H - 1, h_center + r)
        roi_w_min = max(0, w_center - r)
        roi_w_max = min(W - 1, w_center + r)
        
        for j in range(i + 1, N):
            h2, w2 = coords01[0, j, 0].item(), coords01[0, j, 1].item()
            h_pix2, w_pix2 = h2 * (H - 1), w2 * (W - 1)
            h_center2, w_center2 = int(round(h_pix2)), int(round(w_pix2))
            roi_h_min2 = max(0, h_center2 - r)
            roi_h_max2 = min(H - 1, h_center2 + r)
            roi_w_min2 = max(0, w_center2 - r)
            roi_w_max2 = min(W - 1, w_center2 + r)
            
            if not (roi_h_max < roi_h_min2 or roi_h_min > roi_h_max2 or 
                    roi_w_max < roi_w_min2 or roi_w_min > roi_w_max2):
                overlap_count += 1
    
    print(f"\n节点ROI重叠情况:")
    print(f"  - 有重叠的节点对数量: {overlap_count} / {N*(N-1)//2}")
    if overlap_count > 0:
        overlap_ratio = overlap_count / (N*(N-1)//2) * 100
        print(f"  - 重叠率: {overlap_ratio:.2f}%")
    
    if pixel_coverage_count:
        max_coverage = max(pixel_coverage_count.values())
        avg_coverage = sum(pixel_coverage_count.values()) / len(pixel_coverage_count)
        print(f"\n像素覆盖深度:")
        print(f"  - 平均每个被覆盖像素被 {avg_coverage:.2f} 个ROI覆盖")
        print(f"  - 最大覆盖深度: {max_coverage} 个ROI")
        
        coverage_dist = {}
        for count in pixel_coverage_count.values():
            coverage_dist[count] = coverage_dist.get(count, 0) + 1
        
        print(f"  - 覆盖深度分布:")
        for depth in sorted(coverage_dist.keys()):
            count = coverage_dist[depth]
            pct = count / len(pixel_coverage_count) * 100
            print(f"    * 被 {depth} 个ROI覆盖: {count} 像素 ({pct:.1f}%)")
    
    if basemap_path:
        print(f"\n使用的basemap文件: {basemap_path}")
    
    print("\n测试完成！")


def visualize_patch_coverage(
    img_size=256, 
    patch_size=48, 
    num_nodes=20,
    region='hangzhou',
    save_path='test_patch_coverage_48x48.png'
):
    """
    可视化指定patch大小和节点数量下的覆盖情况
    
    Args:
        img_size: 图像大小（默认256）
        patch_size: 每个节点的patch/ROI大小（默认48）
        num_nodes: 节点数量（默认20）
        region: 区域名称
        save_path: 保存路径
    """
    import math
    
    H = W = img_size
    N = num_nodes
    roi_k = patch_size
    if roi_k % 2 == 0:
        roi_k -= 1  # 确保是奇数用于对称的patch
    
    print("="*80)
    print(f"Patch覆盖度可视化 (patch_size={patch_size}, img_size={img_size}, nodes={N})")
    print("="*80)
    
    # 加载真实basemap
    try:
        basemap, basemap_path = load_real_basemap(resolution=img_size, region=region)
        print(f"成功加载真实basemap: {basemap_path}")
        bm_np = basemap[0, 0].cpu().numpy()
    except Exception as e:
        print(f"加载真实basemap失败: {e}，使用合成数据")
        # 创建合成basemap
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        bm_np = (np.sin(x / 20) * np.cos(y / 20) + 1) / 2
        bm_np += 0.1 * (np.random.random((H, W)) - 0.5)
    
    # 生成随机节点坐标
    np.random.seed(42)  # 固定随机种子以便复现
    coords = np.array([[np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)] 
                       for _ in range(N)])
    
    # 创建图形 - 2x2布局
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle(f'Patch Coverage Analysis\n'
                 f'Image: {img_size}×{img_size}, Patch: {patch_size}×{patch_size}, Nodes: {N}',
                 fontsize=16, fontweight='bold')
    
    # === 子图1: Basemap + 所有节点的patch覆盖区域 ===
    ax1 = axes[0, 0]
    im1 = ax1.imshow(bm_np, cmap='viridis', origin='upper')
    ax1.set_title(f'All Node Patches ({patch_size}×{patch_size})\n{N} nodes on {img_size}×{img_size} image',
                  fontsize=12, fontweight='bold')
    
    # 创建覆盖热力图
    coverage_map = np.zeros((H, W))
    
    # 绘制每个节点的patch
    colors = plt.cm.tab20(np.linspace(0, 1, N))
    r = (roi_k - 1) // 2
    
    for i in range(N):
        h, w = coords[i, 0], coords[i, 1]
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        h_center = int(round(h_pix))
        w_center = int(round(w_pix))
        
        # 计算patch边界
        roi_h_min = max(0, h_center - r)
        roi_h_max = min(H - 1, h_center + r)
        roi_w_min = max(0, w_center - r)
        roi_w_max = min(W - 1, w_center + r)
        
        # 更新覆盖热力图
        coverage_map[roi_h_min:roi_h_max+1, roi_w_min:roi_w_max+1] += 1
        
        # 绘制patch边框
        rect = patches.Rectangle(
            (roi_w_min - 0.5, roi_h_min - 0.5),
            roi_w_max - roi_w_min + 1,
            roi_h_max - roi_h_min + 1,
            linewidth=2, edgecolor=colors[i], facecolor=colors[i], alpha=0.3
        )
        ax1.add_patch(rect)
        
        # 绘制节点中心
        ax1.plot(w_pix, h_pix, 'o', color='red', markersize=6)
        ax1.text(w_pix + 2, h_pix - 2, f'{i+1}', fontsize=7, color='white', 
                fontweight='bold', ha='left', va='bottom')
    
    ax1.set_xlabel('W (Width)', fontsize=11)
    ax1.set_ylabel('H (Height)', fontsize=11)
    plt.colorbar(im1, ax=ax1, shrink=0.8)
    
    # === 子图2: 覆盖热力图 ===
    ax2 = axes[0, 1]
    im2 = ax2.imshow(coverage_map, cmap='hot', origin='upper')
    ax2.set_title('Coverage Heatmap\n(Pixel coverage depth)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('W (Width)', fontsize=11)
    ax2.set_ylabel('H (Height)', fontsize=11)
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Number of patches covering this pixel')
    
    # 在热力图上标注节点位置
    for i in range(N):
        h, w = coords[i, 0], coords[i, 1]
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        ax2.plot(w_pix, h_pix, 'o', color='cyan', markersize=4, markeredgecolor='white')
    
    # === 子图3: 覆盖分析图 - 显示ViT patch网格 ===
    ax3 = axes[1, 0]
    im3 = ax3.imshow(bm_np, cmap='viridis', origin='upper')
    ax3.set_title(f'ViT Patch Grid ({img_size}÷{patch_size}=?)\n'
                  f'{img_size}×{img_size} image with {patch_size}×{patch_size} ViT patches',
                  fontsize=12, fontweight='bold')
    
    # 计算ViT patch网格
    n_patches = img_size // patch_size
    remainder = img_size % patch_size
    
    # 绘制ViT patch网格
    for i in range(n_patches + 1):
        y_pos = i * patch_size - 0.5
        if y_pos <= img_size:
            ax3.axhline(y=y_pos, color='white', linestyle='--', alpha=0.7, linewidth=1)
            ax3.axvline(x=y_pos, color='white', linestyle='--', alpha=0.7, linewidth=1)
    
    # 标注patch编号
    for i in range(n_patches):
        for j in range(n_patches):
            center_y = i * patch_size + patch_size // 2
            center_x = j * patch_size + patch_size // 2
            if center_y < img_size and center_x < img_size:
                patch_idx = i * n_patches + j + 1
                ax3.text(center_x, center_y, f'{patch_idx}', fontsize=8, color='white',
                        ha='center', va='center', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))
    
    # 绘制节点位置
    for i in range(N):
        h, w = coords[i, 0], coords[i, 1]
        h_pix = h * (H - 1)
        w_pix = w * (W - 1)
        ax3.plot(w_pix, h_pix, 'ro', markersize=6)
    
    ax3.set_xlabel('W (Width)', fontsize=11)
    ax3.set_ylabel('H (Height)', fontsize=11)
    
    # 添加说明文本
    grid_info = f'ViT Patches: {n_patches}×{n_patches}={n_patches**2}'
    if remainder > 0:
        grid_info += f'\nRemainder: {remainder} pixels (truncated)'
    ax3.text(0.02, 0.98, grid_info, transform=ax3.transAxes, fontsize=10,
             verticalalignment='top', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.colorbar(im3, ax=ax3, shrink=0.8)
    
    # === 子图4: 统计信息 ===
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # 计算覆盖统计
    total_pixels = H * W
    covered_pixels = np.sum(coverage_map > 0)
    coverage_ratio = covered_pixels / total_pixels * 100
    uncovered_pixels = total_pixels - covered_pixels
    
    # 每个节点的理论patch面积
    theoretical_patch_area = roi_k ** 2
    theoretical_total_area = N * theoretical_patch_area
    overlap_ratio = (theoretical_total_area - covered_pixels) / theoretical_total_area * 100 if theoretical_total_area > 0 else 0
    
    # 覆盖深度统计
    max_depth = int(coverage_map.max())
    depth_counts = [np.sum(coverage_map == d) for d in range(1, max_depth + 1)]
    
    # 创建统计文本
    stats_text = f"""
=== Coverage Statistics ===

Image Configuration:
  • Image Size: {img_size}×{img_size} = {total_pixels:,} pixels
  • Patch Size: {patch_size}×{patch_size} = {theoretical_patch_area:,} pixels/patch
  • Number of Nodes: {N}

ViT Patch Grid:
  • Grid Size: {n_patches}×{n_patches} = {n_patches**2} patches
  • Each ViT patch: {patch_size}×{patch_size} pixels
  • Remainder: {remainder} pixels ({"truncated" if remainder > 0 else "none"})
  • Used area: {n_patches*patch_size}×{n_patches*patch_size} = {(n_patches*patch_size)**2:,} pixels

Node ROI Coverage:
  • Theoretical total area: {N} × {theoretical_patch_area:,} = {theoretical_total_area:,} pixels
  • Actual covered pixels: {covered_pixels:,} pixels
  • Coverage Ratio: {coverage_ratio:.2f}%
  • Uncovered pixels: {uncovered_pixels:,} ({100-coverage_ratio:.2f}%)
  • Overlap Ratio: {overlap_ratio:.2f}%

Coverage Depth Distribution:
"""
    
    for d in range(1, min(max_depth + 1, 6)):  # 最多显示5层
        count = depth_counts[d-1] if d <= len(depth_counts) else 0
        pct = count / covered_pixels * 100 if covered_pixels > 0 else 0
        stats_text += f"  • Depth {d}: {count:,} pixels ({pct:.1f}%)\n"
    
    if max_depth > 5:
        remaining = sum(depth_counts[4:])
        pct = remaining / covered_pixels * 100 if covered_pixels > 0 else 0
        stats_text += f"  • Depth 6+: {remaining:,} pixels ({pct:.1f}%)\n"
    
    stats_text += f"""
Key Insight:
  With {N} nodes and {patch_size}×{patch_size} ROI patches on a 
  {img_size}×{img_size} image, the coverage is {coverage_ratio:.1f}%.
"""
    
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n可视化结果已保存到: {save_path}")
    
    # 打印详细统计
    print("\n" + "="*80)
    print("详细统计信息")
    print("="*80)
    print(f"图像大小: {img_size}×{img_size} = {total_pixels:,} 像素")
    print(f"Patch大小: {patch_size}×{patch_size} = {theoretical_patch_area:,} 像素/patch")
    print(f"节点数量: {N}")
    print(f"\nViT Patch网格:")
    print(f"  - 网格: {n_patches}×{n_patches} = {n_patches**2} patches")
    print(f"  - 剩余像素: {remainder} ({'被截断' if remainder > 0 else '无'})")
    print(f"\n节点ROI覆盖:")
    print(f"  - 理论总面积: {N} × {theoretical_patch_area:,} = {theoretical_total_area:,} 像素")
    print(f"  - 实际覆盖像素: {covered_pixels:,} 像素")
    print(f"  - 覆盖率: {coverage_ratio:.2f}%")
    print(f"  - 重叠率: {overlap_ratio:.2f}%")
    
    return fig


def analyze_connectivity_coverage(
    img_size=256,
    num_nodes=20,
    patch_sizes=None,
    region='hangzhou',
    save_path='test_connectivity_coverage_256x256.png'
):
    """
    分析不同patch大小下节点间连通性覆盖情况
    
    核心问题：patch需要多大才能有效覆盖节点之间的区域，让模型看到解之间的连通性？
    
    Args:
        img_size: 图像大小（默认256）
        num_nodes: 节点数量（默认20）
        patch_sizes: 要测试的patch大小列表
        region: 区域名称
        save_path: 保存路径
    """
    import math
    from scipy.spatial import distance_matrix
    
    if patch_sizes is None:
        # 测试不同的patch大小
        patch_sizes = [16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]
    
    H = W = img_size
    N = num_nodes
    
    print("="*80)
    print(f"Connectivity Coverage Analysis for {img_size}×{img_size} Basemap")
    print(f"Testing patch sizes: {patch_sizes}")
    print("="*80)
    
    # 加载真实basemap
    try:
        basemap, basemap_path = load_real_basemap(resolution=img_size, region=region)
        print(f"Loaded basemap: {basemap_path}")
        bm_np = basemap[0, 0].cpu().numpy()
    except Exception as e:
        print(f"Loading real basemap failed: {e}, using synthetic data")
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        bm_np = (np.sin(x / 20) * np.cos(y / 20) + 1) / 2
        bm_np += 0.1 * (np.random.random((H, W)) - 0.5)
    
    # 生成随机节点坐标
    np.random.seed(42)
    coords = np.array([[np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)] 
                       for _ in range(N)])
    
    # 转换为像素坐标
    coords_pixel = coords * (img_size - 1)
    
    # 计算节点间距离
    dist_matrix = distance_matrix(coords_pixel, coords_pixel)
    
    # 获取最近邻距离（排除自己）
    np.fill_diagonal(dist_matrix, np.inf)
    nearest_neighbor_dists = np.min(dist_matrix, axis=1)
    avg_nn_dist = np.mean(nearest_neighbor_dists)
    min_nn_dist = np.min(nearest_neighbor_dists)
    max_nn_dist = np.max(nearest_neighbor_dists)
    
    # 获取所有边的距离（用于分析连通性）
    all_dists = dist_matrix[np.triu_indices(N, k=1)]
    median_dist = np.median(all_dists)
    
    print(f"\nNode Distribution Statistics (pixels):")
    print(f"  - Nearest neighbor distance: min={min_nn_dist:.1f}, avg={avg_nn_dist:.1f}, max={max_nn_dist:.1f}")
    print(f"  - Median pairwise distance: {median_dist:.1f}")
    print(f"  - Average node spacing: ~{np.sqrt(img_size**2 / N):.1f} (if uniform grid)")
    
    # 分析每个patch大小的覆盖情况
    results = []
    
    for patch_size in patch_sizes:
        roi_k = patch_size if patch_size % 2 == 1 else patch_size - 1
        r = (roi_k - 1) // 2
        
        # 计算覆盖情况
        coverage_map = np.zeros((H, W))
        
        for i in range(N):
            h_pix, w_pix = coords_pixel[i, 0], coords_pixel[i, 1]
            h_center = int(round(h_pix))
            w_center = int(round(w_pix))
            
            roi_h_min = max(0, h_center - r)
            roi_h_max = min(H - 1, h_center + r)
            roi_w_min = max(0, w_center - r)
            roi_w_max = min(W - 1, w_center + r)
            
            coverage_map[roi_h_min:roi_h_max+1, roi_w_min:roi_w_max+1] += 1
        
        # 统计
        total_pixels = H * W
        covered_pixels = np.sum(coverage_map > 0)
        coverage_ratio = covered_pixels / total_pixels * 100
        
        # 分析节点对之间的连通性
        # 连通性定义：两个节点的patch是否重叠或相邻
        connected_pairs = 0
        total_pairs = N * (N - 1) // 2
        
        for i in range(N):
            for j in range(i + 1, N):
                h1, w1 = coords_pixel[i, 0], coords_pixel[i, 1]
                h2, w2 = coords_pixel[j, 0], coords_pixel[j, 1]
                
                # 计算两个patch中心的距离
                center_dist = np.sqrt((h1 - h2)**2 + (w1 - w2)**2)
                
                # 如果两个patch会重叠或相邻（距离小于2*r），则认为连通
                if center_dist <= 2 * r:
                    connected_pairs += 1
        
        connectivity_ratio = connected_pairs / total_pairs * 100 if total_pairs > 0 else 0
        
        # 分析最近邻连通性（更重要的指标）
        nn_connected = 0
        for i in range(N):
            nn_idx = np.argmin(dist_matrix[i])
            h1, w1 = coords_pixel[i, 0], coords_pixel[i, 1]
            h2, w2 = coords_pixel[nn_idx, 0], coords_pixel[nn_idx, 1]
            center_dist = np.sqrt((h1 - h2)**2 + (w1 - w2)**2)
            if center_dist <= 2 * r:
                nn_connected += 1
        nn_connectivity = nn_connected / N * 100
        
        # 计算patch覆盖节点路径的能力（模拟TSP路径）
        # 简化：检查按顺序连接的节点对之间是否有patch重叠
        
        results.append({
            'patch_size': patch_size,
            'roi_k': roi_k,
            'coverage_ratio': coverage_ratio,
            'connectivity_ratio': connectivity_ratio,
            'nn_connectivity': nn_connectivity,
            'connected_pairs': connected_pairs,
            'total_pairs': total_pairs,
            'coverage_map': coverage_map,
        })
    
    # 打印分析结果
    print("\n" + "="*100)
    print(f"Coverage & Connectivity Analysis (img_size={img_size}, nodes={N})")
    print("="*100)
    print(f"{'Patch Size':<12} {'ROI Size':<12} {'Coverage%':<12} {'All Pairs%':<12} {'NN Connect%':<15} {'Connected/Total':<18}")
    print("-"*100)
    
    for r in results:
        print(f"{r['patch_size']:<12} {r['roi_k']:<12} {r['coverage_ratio']:<12.1f} "
              f"{r['connectivity_ratio']:<12.1f} {r['nn_connectivity']:<15.1f} "
              f"{r['connected_pairs']}/{r['total_pairs']}")
    
    # 找到推荐的patch大小
    print("\n" + "="*80)
    print("Recommendations:")
    print("="*80)
    
    # 推荐1：保证所有最近邻连通（NN Connectivity >= 100%）
    nn_full_connect = [r for r in results if r['nn_connectivity'] >= 100]
    if nn_full_connect:
        min_patch = min(nn_full_connect, key=lambda x: x['patch_size'])
        print(f"\n1. Min patch for 100% nearest-neighbor connectivity: {min_patch['patch_size']}×{min_patch['patch_size']}")
        print(f"   Coverage: {min_patch['coverage_ratio']:.1f}%, All pairs connectivity: {min_patch['connectivity_ratio']:.1f}%")
    else:
        print(f"\n1. No patch size achieves 100% nearest-neighbor connectivity in tested range")
        max_nn = max(results, key=lambda x: x['nn_connectivity'])
        print(f"   Best: {max_nn['patch_size']}×{max_nn['patch_size']} with {max_nn['nn_connectivity']:.1f}% NN connectivity")
    
    # 推荐2：至少50%的节点对连通
    half_connect = [r for r in results if r['connectivity_ratio'] >= 50]
    if half_connect:
        min_patch = min(half_connect, key=lambda x: x['patch_size'])
        print(f"\n2. Min patch for >=50% all-pairs connectivity: {min_patch['patch_size']}×{min_patch['patch_size']}")
        print(f"   Coverage: {min_patch['coverage_ratio']:.1f}%, Connectivity: {min_patch['connectivity_ratio']:.1f}%")
    
    # 推荐3：基于平均节点间距的理论分析
    theoretical_patch = int(avg_nn_dist)
    if theoretical_patch % 2 == 0:
        theoretical_patch += 1
    print(f"\n3. Theoretical min patch based on avg NN distance ({avg_nn_dist:.1f}px): ~{theoretical_patch}×{theoretical_patch}")
    print(f"   To ensure overlap: patch_size >= 2 * center_distance, so ~{int(avg_nn_dist * 2)}×{int(avg_nn_dist * 2)}")
    
    # 创建可视化
    n_patches_to_show = min(6, len(patch_sizes))
    selected_indices = np.linspace(0, len(patch_sizes) - 1, n_patches_to_show, dtype=int)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Connectivity Coverage Analysis\n'
                 f'{img_size}×{img_size} basemap, {N} nodes, avg NN dist={avg_nn_dist:.1f}px',
                 fontsize=14, fontweight='bold')
    
    for idx, ax_idx in enumerate(selected_indices):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        
        r = results[ax_idx]
        patch_size = r['patch_size']
        coverage_map = r['coverage_map']
        
        # 显示覆盖热力图
        im = ax.imshow(coverage_map, cmap='hot', origin='upper', vmin=0, vmax=max(3, coverage_map.max()))
        
        # 绘制节点位置
        for i in range(N):
            h_pix, w_pix = coords_pixel[i, 0], coords_pixel[i, 1]
            ax.plot(w_pix, h_pix, 'o', color='cyan', markersize=5, markeredgecolor='white', markeredgewidth=0.5)
        
        # 绘制最近邻连接线
        for i in range(N):
            nn_idx = np.argmin(dist_matrix[i])
            h1, w1 = coords_pixel[i, 0], coords_pixel[i, 1]
            h2, w2 = coords_pixel[nn_idx, 0], coords_pixel[nn_idx, 1]
            ax.plot([w1, w2], [h1, h2], 'c-', alpha=0.3, linewidth=0.5)
        
        ax.set_title(f'Patch: {patch_size}×{patch_size}\n'
                     f'Coverage: {r["coverage_ratio"]:.1f}%, NN Connect: {r["nn_connectivity"]:.0f}%',
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('Width (pixels)')
        ax.set_ylabel('Height (pixels)')
        plt.colorbar(im, ax=ax, shrink=0.8, label='Overlap count')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {save_path}")
    
    # 生成汇总图
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    fig2.suptitle(f'Patch Size vs Coverage/Connectivity ({img_size}×{img_size}, {N} nodes)',
                  fontsize=14, fontweight='bold')
    
    # 图1：覆盖率和连通性曲线
    ax1 = axes2[0]
    patch_sizes_arr = [r['patch_size'] for r in results]
    coverage_arr = [r['coverage_ratio'] for r in results]
    connectivity_arr = [r['connectivity_ratio'] for r in results]
    nn_connectivity_arr = [r['nn_connectivity'] for r in results]
    
    ax1.plot(patch_sizes_arr, coverage_arr, 'b-o', label='Coverage %', linewidth=2)
    ax1.plot(patch_sizes_arr, connectivity_arr, 'r-s', label='All-pairs Connectivity %', linewidth=2)
    ax1.plot(patch_sizes_arr, nn_connectivity_arr, 'g-^', label='NN Connectivity %', linewidth=2)
    
    ax1.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    ax1.axhline(y=50, color='gray', linestyle=':', alpha=0.5)
    ax1.axvline(x=avg_nn_dist, color='orange', linestyle='--', alpha=0.7, label=f'Avg NN dist ({avg_nn_dist:.0f}px)')
    ax1.axvline(x=avg_nn_dist * 2, color='orange', linestyle=':', alpha=0.7, label=f'2× Avg NN dist ({avg_nn_dist*2:.0f}px)')
    
    ax1.set_xlabel('Patch Size (pixels)', fontsize=12)
    ax1.set_ylabel('Percentage (%)', fontsize=12)
    ax1.set_title('Coverage and Connectivity vs Patch Size', fontsize=12)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(min(patch_sizes_arr) - 5, max(patch_sizes_arr) + 5)
    ax1.set_ylim(0, 105)
    
    # 图2：推荐区域
    ax2 = axes2[1]
    ax2.axis('off')
    
    summary_text = f"""
=== Patch Size Recommendations for {img_size}×{img_size} Basemap ===

Node Statistics:
  • Number of nodes: {N}
  • Average nearest neighbor distance: {avg_nn_dist:.1f} pixels
  • Minimum NN distance: {min_nn_dist:.1f} pixels  
  • Maximum NN distance: {max_nn_dist:.1f} pixels
  • Median pairwise distance: {median_dist:.1f} pixels

Key Insight:
  For patches to "overlap" and show connectivity between nodes,
  patch_size should be >= distance between node centers.
  
  For 100% NN connectivity: patch_size >= {int(max_nn_dist)} pixels
  For high all-pairs connectivity: patch_size >= ~{int(median_dist)} pixels

Recommended Patch Sizes:
"""
    
    # 添加推荐
    if nn_full_connect:
        min_p = min(nn_full_connect, key=lambda x: x['patch_size'])
        summary_text += f"\n  ✓ Minimum for 100% NN connectivity: {min_p['patch_size']}×{min_p['patch_size']}"
    
    good_balance = [r for r in results if r['nn_connectivity'] >= 80 and r['coverage_ratio'] <= 80]
    if good_balance:
        best = min(good_balance, key=lambda x: x['patch_size'])
        summary_text += f"\n  ✓ Good balance (80% NN, <80% coverage): {best['patch_size']}×{best['patch_size']}"
    
    summary_text += f"""

For ViT with patch_size=14:
  - 256 // 14 = 18 patches per side → 324 image tokens
  - Effective ROI for each node: depends on pixel_density
  
For ViT with patch_size=16:
  - 256 // 16 = 16 patches per side → 256 image tokens
"""
    
    ax2.text(0.05, 0.95, summary_text, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    plt.tight_layout()
    summary_path = save_path.replace('.png', '_summary.png')
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    print(f"Summary saved to: {summary_path}")
    
    return results


def analyze_border_padding_issue(
    original_size=252,
    downscale_factor=4,
    roi_k=43,
    num_nodes=20,
    region='hangzhou',
    save_path='test_border_padding_issue.png'
):
    """
    分析小尺寸basemap上使用大ROI时的边界填充问题
    
    问题场景：
    - 原始basemap: 252×252
    - scale=4 下采样后: 63×63
    - ROI k=43: 每个节点需要采样43×43的区域
    - 在63×63的图上采样43×43会导致大量边界填充
    
    Args:
        original_size: 原始basemap大小
        downscale_factor: 下采样因子
        roi_k: ROI采样大小
        num_nodes: 节点数量
        region: 区域名称
        save_path: 保存路径
    """
    
    # 计算下采样后的尺寸
    downscaled_size = original_size // downscale_factor
    H = W = downscaled_size
    N = num_nodes
    r = (roi_k - 1) // 2  # ROI半径
    
    print("="*80)
    print(f"Border Padding Issue Analysis")
    print("="*80)
    print(f"Original basemap: {original_size}×{original_size}")
    print(f"Downscale factor: {downscale_factor}")
    print(f"Downscaled basemap: {downscaled_size}×{downscaled_size}")
    print(f"ROI size: {roi_k}×{roi_k} (radius={r})")
    print(f"Number of nodes: {N}")
    
    # 加载真实basemap并下采样
    try:
        basemap_full, basemap_path = load_real_basemap(resolution=original_size, region=region)
        print(f"Loaded basemap: {basemap_path}")
        
        # 下采样
        basemap_downscaled = F.interpolate(
            basemap_full, 
            size=(downscaled_size, downscaled_size), 
            mode='area'
        )
        bm_np = basemap_downscaled[0, 0].cpu().numpy()
        bm_full_np = basemap_full[0, 0].cpu().numpy()
    except Exception as e:
        print(f"Loading real basemap failed: {e}, using synthetic data")
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        bm_np = (np.sin(x / 5) * np.cos(y / 5) + 1) / 2
        bm_np += 0.1 * (np.random.random((H, W)) - 0.5)
        bm_full_np = None
    
    # 生成随机节点坐标（归一化到[0,1]）
    np.random.seed(42)
    coords = np.array([[np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)] 
                       for _ in range(N)])
    
    # 转换为下采样后的像素坐标
    coords_pixel = coords * (downscaled_size - 1)
    
    # 分析每个节点的边界填充情况
    padding_stats = []
    
    for i in range(N):
        h_pix, w_pix = coords_pixel[i, 0], coords_pixel[i, 1]
        h_center = int(round(h_pix))
        w_center = int(round(w_pix))
        
        # 计算理想的ROI边界
        ideal_h_min = h_center - r
        ideal_h_max = h_center + r
        ideal_w_min = w_center - r
        ideal_w_max = w_center + r
        
        # 计算实际可用的边界
        actual_h_min = max(0, ideal_h_min)
        actual_h_max = min(H - 1, ideal_h_max)
        actual_w_min = max(0, ideal_w_min)
        actual_w_max = min(W - 1, ideal_w_max)
        
        # 计算填充量
        pad_top = max(0, -ideal_h_min)
        pad_bottom = max(0, ideal_h_max - (H - 1))
        pad_left = max(0, -ideal_w_min)
        pad_right = max(0, ideal_w_max - (W - 1))
        
        total_pad_pixels = (pad_top + pad_bottom) * roi_k + (pad_left + pad_right) * (roi_k - pad_top - pad_bottom)
        pad_ratio = total_pad_pixels / (roi_k * roi_k) * 100
        
        # 更精确的计算：计算实际需要padding的像素数
        actual_roi_h = actual_h_max - actual_h_min + 1
        actual_roi_w = actual_w_max - actual_w_min + 1
        actual_pixels = actual_roi_h * actual_roi_w
        padded_pixels = roi_k * roi_k - actual_pixels
        accurate_pad_ratio = padded_pixels / (roi_k * roi_k) * 100
        
        padding_stats.append({
            'node_id': i,
            'h_center': h_center,
            'w_center': w_center,
            'pad_top': pad_top,
            'pad_bottom': pad_bottom,
            'pad_left': pad_left,
            'pad_right': pad_right,
            'total_padding': padded_pixels,
            'pad_ratio': accurate_pad_ratio,
            'needs_padding': padded_pixels > 0
        })
    
    # 统计需要填充的节点
    nodes_needing_padding = [s for s in padding_stats if s['needs_padding']]
    
    print(f"\n--- Padding Statistics ---")
    print(f"Nodes needing border padding: {len(nodes_needing_padding)}/{N} ({len(nodes_needing_padding)/N*100:.1f}%)")
    
    if nodes_needing_padding:
        avg_pad = np.mean([s['pad_ratio'] for s in nodes_needing_padding])
        max_pad = max([s['pad_ratio'] for s in nodes_needing_padding])
        print(f"Average padding ratio (for padded nodes): {avg_pad:.1f}%")
        print(f"Maximum padding ratio: {max_pad:.1f}%")
    
    # 计算安全区域（不需要padding的区域）
    safe_margin = r  # 距离边界至少r像素才不需要padding
    safe_area = max(0, (H - 2*safe_margin) * (W - 2*safe_margin))
    total_area = H * W
    safe_ratio = safe_area / total_area * 100
    
    print(f"\nSafe zone (no padding needed):")
    print(f"  - Safe margin from border: {safe_margin} pixels")
    print(f"  - Safe area: {safe_margin} to {H-safe_margin-1} in both dimensions")
    print(f"  - Safe area size: {max(0, H-2*safe_margin)}×{max(0, W-2*safe_margin)} = {safe_area} pixels")
    print(f"  - Safe area ratio: {safe_ratio:.1f}%")
    
    if H - 2*safe_margin <= 0:
        print(f"  ⚠️ WARNING: ROI size ({roi_k}) is larger than basemap ({H})! No safe zone exists!")
    
    # 创建可视化
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle(f'Border Padding Issue Analysis\n'
                 f'Basemap: {original_size}→{downscaled_size} (scale={downscale_factor}), '
                 f'ROI: {roi_k}×{roi_k}, Nodes: {N}',
                 fontsize=14, fontweight='bold')
    
    # === 子图1: 下采样后的basemap + ROI区域 ===
    ax1 = axes[0, 0]
    im1 = ax1.imshow(bm_np, cmap='viridis', origin='upper', extent=[-0.5, W-0.5, H-0.5, -0.5])
    ax1.set_title(f'Downscaled Basemap ({downscaled_size}×{downscaled_size}) + ROI Regions\n'
                  f'Red border = needs padding, Green = no padding',
                  fontsize=11, fontweight='bold')
    
    # 绘制安全区域边界
    if H - 2*safe_margin > 0:
        safe_rect = patches.Rectangle(
            (safe_margin - 0.5, safe_margin - 0.5),
            W - 2*safe_margin, H - 2*safe_margin,
            linewidth=3, edgecolor='cyan', facecolor='none',
            linestyle='--', label='Safe zone (no padding)'
        )
        ax1.add_patch(safe_rect)
    
    # 绘制每个节点的ROI
    for i, stat in enumerate(padding_stats):
        h_center, w_center = stat['h_center'], stat['w_center']
        
        # 理想ROI边界
        ideal_h_min = h_center - r
        ideal_w_min = w_center - r
        
        # 根据是否需要填充选择颜色
        if stat['needs_padding']:
            edge_color = 'red'
            face_alpha = 0.3
            face_color = 'red'
        else:
            edge_color = 'lime'
            face_alpha = 0.2
            face_color = 'lime'
        
        # 绘制理想ROI边界（可能超出图像）
        roi_rect = patches.Rectangle(
            (ideal_w_min - 0.5, ideal_h_min - 0.5),
            roi_k, roi_k,
            linewidth=2, edgecolor=edge_color, facecolor=face_color,
            alpha=face_alpha
        )
        ax1.add_patch(roi_rect)
        
        # 绘制节点中心
        ax1.plot(w_center, h_center, 'ko', markersize=6)
        ax1.text(w_center + 1, h_center - 1, f'{i+1}', fontsize=7, color='white',
                fontweight='bold', ha='left', va='bottom')
    
    ax1.set_xlim(-roi_k//2, W + roi_k//2)
    ax1.set_ylim(H + roi_k//2, -roi_k//2)
    ax1.set_xlabel('Width (pixels)')
    ax1.set_ylabel('Height (pixels)')
    ax1.axhline(y=-0.5, color='white', linestyle='-', linewidth=2)
    ax1.axhline(y=H-0.5, color='white', linestyle='-', linewidth=2)
    ax1.axvline(x=-0.5, color='white', linestyle='-', linewidth=2)
    ax1.axvline(x=W-0.5, color='white', linestyle='-', linewidth=2)
    plt.colorbar(im1, ax=ax1, shrink=0.8)
    
    # === 子图2: 填充比例热力图 ===
    ax2 = axes[0, 1]
    
    # 创建填充比例地图
    pad_ratio_map = np.zeros((H, W))
    for h in range(H):
        for w in range(W):
            # 计算如果节点在此位置，需要多少padding
            ideal_h_min = h - r
            ideal_h_max = h + r
            ideal_w_min = w - r
            ideal_w_max = w + r
            
            actual_h_min = max(0, ideal_h_min)
            actual_h_max = min(H - 1, ideal_h_max)
            actual_w_min = max(0, ideal_w_min)
            actual_w_max = min(W - 1, ideal_w_max)
            
            actual_roi_h = actual_h_max - actual_h_min + 1
            actual_roi_w = actual_w_max - actual_w_min + 1
            actual_pixels = actual_roi_h * actual_roi_w
            padded_pixels = roi_k * roi_k - actual_pixels
            pad_ratio_map[h, w] = padded_pixels / (roi_k * roi_k) * 100
    
    im2 = ax2.imshow(pad_ratio_map, cmap='RdYlGn_r', origin='upper', vmin=0, vmax=100)
    ax2.set_title(f'Padding Ratio Map\n'
                  f'If a node is at position (h,w), how much padding needed?',
                  fontsize=11, fontweight='bold')
    
    # 标注节点位置
    for i, stat in enumerate(padding_stats):
        color = 'red' if stat['needs_padding'] else 'cyan'
        ax2.plot(stat['w_center'], stat['h_center'], 'o', color=color, 
                markersize=6, markeredgecolor='white', markeredgewidth=0.5)
    
    ax2.set_xlabel('Width (pixels)')
    ax2.set_ylabel('Height (pixels)')
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Padding Ratio (%)')
    
    # === 子图3: 单个节点的详细padding可视化 ===
    ax3 = axes[1, 0]
    
    # 选择一个需要大量padding的节点进行详细展示
    worst_node = max(padding_stats, key=lambda x: x['pad_ratio'])
    
    # 创建扩展的画布以显示padding区域
    canvas_size = roi_k + 10
    canvas = np.zeros((canvas_size, canvas_size))
    
    h_center, w_center = worst_node['h_center'], worst_node['w_center']
    
    # 计算ROI边界
    ideal_h_min = h_center - r
    ideal_w_min = w_center - r
    
    # 在画布上绘制
    offset_h = 5  # 画布偏移
    offset_w = 5
    
    # 绘制basemap区域（在画布坐标系中）
    for bh in range(H):
        for bw in range(W):
            # 将basemap坐标转换为ROI坐标
            roi_h = bh - ideal_h_min + offset_h
            roi_w = bw - ideal_w_min + offset_w
            if 0 <= roi_h < canvas_size and 0 <= roi_w < canvas_size:
                canvas[roi_h, roi_w] = bm_np[bh, bw]
    
    # 标记不同区域
    # 1. 有效数据区域 (绿色边框)
    # 2. padding区域 (红色边框)
    
    ax3.imshow(canvas, cmap='viridis', origin='upper')
    ax3.set_title(f'Worst Case: Node {worst_node["node_id"]+1} at ({h_center}, {w_center})\n'
                  f'Padding: {worst_node["total_padding"]}/{roi_k*roi_k} pixels '
                  f'({worst_node["pad_ratio"]:.1f}%)',
                  fontsize=11, fontweight='bold')
    
    # 绘制ROI边界
    roi_rect = patches.Rectangle(
        (offset_w - 0.5, offset_h - 0.5),
        roi_k, roi_k,
        linewidth=3, edgecolor='yellow', facecolor='none',
        label=f'ROI ({roi_k}×{roi_k})'
    )
    ax3.add_patch(roi_rect)
    
    # 绘制有效数据区域
    actual_h_min = max(0, ideal_h_min)
    actual_h_max = min(H - 1, h_center + r)
    actual_w_min = max(0, ideal_w_min)
    actual_w_max = min(W - 1, w_center + r)
    
    valid_h_start = actual_h_min - ideal_h_min + offset_h
    valid_w_start = actual_w_min - ideal_w_min + offset_w
    valid_h_size = actual_h_max - actual_h_min + 1
    valid_w_size = actual_w_max - actual_w_min + 1
    
    valid_rect = patches.Rectangle(
        (valid_w_start - 0.5, valid_h_start - 0.5),
        valid_w_size, valid_h_size,
        linewidth=2, edgecolor='lime', facecolor='none',
        linestyle='--', label='Valid data'
    )
    ax3.add_patch(valid_rect)
    
    # 标记节点中心在画布上的位置
    node_canvas_h = h_center - ideal_h_min + offset_h
    node_canvas_w = w_center - ideal_w_min + offset_w
    ax3.plot(node_canvas_w, node_canvas_h, 'ro', markersize=10, label='Node center')
    
    ax3.legend(loc='upper right', fontsize=9)
    ax3.set_xlabel('Canvas Width')
    ax3.set_ylabel('Canvas Height')
    
    # 添加padding区域标注
    if worst_node['pad_top'] > 0:
        ax3.text(offset_w + roi_k//2, offset_h - 2, f'pad_top={worst_node["pad_top"]}',
                ha='center', va='bottom', fontsize=9, color='red', fontweight='bold')
    if worst_node['pad_bottom'] > 0:
        ax3.text(offset_w + roi_k//2, offset_h + roi_k + 1, f'pad_bottom={worst_node["pad_bottom"]}',
                ha='center', va='top', fontsize=9, color='red', fontweight='bold')
    if worst_node['pad_left'] > 0:
        ax3.text(offset_w - 2, offset_h + roi_k//2, f'pad_left={worst_node["pad_left"]}',
                ha='right', va='center', fontsize=9, color='red', fontweight='bold', rotation=90)
    if worst_node['pad_right'] > 0:
        ax3.text(offset_w + roi_k + 1, offset_h + roi_k//2, f'pad_right={worst_node["pad_right"]}',
                ha='left', va='center', fontsize=9, color='red', fontweight='bold', rotation=90)
    
    # === 子图4: 统计信息和建议 ===
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # 计算建议的ROI大小
    # 要确保至少80%的节点不需要padding，safe_margin应该足够小
    # 节点坐标范围是 [0.1, 0.9]，对应像素 [0.1*H, 0.9*H]
    min_coord = 0.1 * (H - 1)
    max_coord = 0.9 * (H - 1)
    
    # 建议的ROI大小：确保坐标范围内的节点不需要过多padding
    suggested_roi_k = int(min(min_coord, H - 1 - max_coord) * 2) + 1
    if suggested_roi_k % 2 == 0:
        suggested_roi_k -= 1
    suggested_roi_k = max(3, suggested_roi_k)  # 至少3
    
    stats_text = f"""
=== Border Padding Issue Analysis ===

Configuration:
  • Original basemap: {original_size}×{original_size}
  • Downscale factor: {downscale_factor}
  • Downscaled basemap: {downscaled_size}×{downscaled_size}
  • ROI size: {roi_k}×{roi_k} = {roi_k*roi_k} pixels
  • ROI radius: {r} pixels
  • Number of nodes: {N}

Problem Analysis:
  • ROI/Basemap ratio: {roi_k/downscaled_size*100:.1f}%
  • Safe zone: {max(0, H-2*safe_margin)}×{max(0, W-2*safe_margin)} pixels
  • Safe zone ratio: {safe_ratio:.1f}% of basemap

Padding Statistics:
  • Nodes needing padding: {len(nodes_needing_padding)}/{N} ({len(nodes_needing_padding)/N*100:.1f}%)
"""
    
    if nodes_needing_padding:
        avg_pad = np.mean([s['pad_ratio'] for s in nodes_needing_padding])
        max_pad = max([s['pad_ratio'] for s in nodes_needing_padding])
        stats_text += f"""  • Average padding (padded nodes): {avg_pad:.1f}%
  • Maximum padding: {max_pad:.1f}%
"""
    
    stats_text += f"""
⚠️ Issue Severity: {'CRITICAL' if len(nodes_needing_padding)/N > 0.5 else 'MODERATE' if len(nodes_needing_padding)/N > 0.2 else 'LOW'}

Recommendations:
  1. Reduce ROI size:
     - Current: {roi_k}×{roi_k}
     - Suggested: {suggested_roi_k}×{suggested_roi_k} (for this basemap size)
     - Or: {max(3, int(downscaled_size * 0.3))}×{max(3, int(downscaled_size * 0.3))} (~30% of basemap)

  2. Reduce downscale factor:
     - Current: scale={downscale_factor} → {downscaled_size}×{downscaled_size}
     - Suggested: scale=2 → {original_size//2}×{original_size//2}
     - Or: scale=1 → {original_size}×{original_size} (no downscaling)

  3. Keep ROI proportional to basemap:
     - Rule: roi_k <= basemap_size * 0.5
     - For {downscaled_size}×{downscaled_size}: roi_k <= {downscaled_size//2}
"""
    
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {save_path}")
    
    # 打印每个节点的详细统计
    print("\n--- Per-Node Padding Details ---")
    print(f"{'Node':<6} {'Center':<12} {'Padding':<10} {'Ratio':<8} {'Status':<10}")
    print("-" * 50)
    for stat in padding_stats:
        status = "⚠️ PADDED" if stat['needs_padding'] else "✓ OK"
        print(f"{stat['node_id']+1:<6} ({stat['h_center']:3d},{stat['w_center']:3d})   "
              f"{stat['total_padding']:<10} {stat['pad_ratio']:<8.1f} {status}")
    
    return padding_stats


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='测试basemap采样功能')
    parser.add_argument('--synthetic', action='store_true', 
                        help='使用合成数据而非真实数据')
    parser.add_argument('--region', type=str, default='hangzhou',
                        choices=['hangzhou', 'shanghai', 'chongqing', 'chengdu', 
                                 'lasa', 'xian', 'shenyang', 'hegang'],
                        help='使用真实数据时的区域（默认: hangzhou）')
    parser.add_argument('--resolution', type=int, default=None,
                        help='指定basemap分辨率（默认256，可设为512/256/128/64等）')
    parser.add_argument('--patch_size', type=int, default=48,
                        help='patch大小（默认48）')
    parser.add_argument('--compare', action='store_true',
                        help='生成多分辨率对比图')
    parser.add_argument('--coverage', action='store_true',
                        help='可视化patch覆盖度')
    parser.add_argument('--connectivity', action='store_true',
                        help='分析连通性覆盖度（推荐patch大小）')
    parser.add_argument('--border_padding', action='store_true',
                        help='分析边界填充问题')
    parser.add_argument('--img_size', type=int, default=256,
                        help='图像大小（默认256）')
    parser.add_argument('--num_nodes', type=int, default=20,
                        help='节点数量（默认20）')
    parser.add_argument('--original_size', type=int, default=252,
                        help='原始basemap大小（用于边界填充分析，默认252）')
    parser.add_argument('--downscale', type=int, default=4,
                        help='下采样因子（用于边界填充分析，默认4）')
    parser.add_argument('--roi_k', type=int, default=43,
                        help='ROI大小（用于边界填充分析，默认43）')
    args = parser.parse_args()
    
    if args.border_padding:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, 'output')
        os.makedirs(output_dir, exist_ok=True)
        downscaled_size = args.original_size // args.downscale
        save_path = os.path.join(output_dir, f'test_border_padding_{downscaled_size}x{downscaled_size}_roi{args.roi_k}.png')
        analyze_border_padding_issue(
            original_size=args.original_size,
            downscale_factor=args.downscale,
            roi_k=args.roi_k,
            num_nodes=args.num_nodes,
            region=args.region,
            save_path=save_path
        )
    elif args.connectivity:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, 'output')
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'test_connectivity_coverage_{args.img_size}x{args.img_size}_n{args.num_nodes}.png')
        analyze_connectivity_coverage(
            img_size=args.img_size,
            num_nodes=args.num_nodes,
            region=args.region,
            save_path=save_path
        )
    elif args.coverage:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, 'output')
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'test_patch_coverage_{args.img_size}x{args.img_size}_patch{args.patch_size}.png')
        visualize_patch_coverage(
            img_size=args.img_size,
            patch_size=args.patch_size,
            num_nodes=args.num_nodes,
            region=args.region,
            save_path=save_path
        )
    else:
        main(use_real_data=not args.synthetic, region=args.region, 
             resolution=args.resolution, compare_resolutions=args.compare)
