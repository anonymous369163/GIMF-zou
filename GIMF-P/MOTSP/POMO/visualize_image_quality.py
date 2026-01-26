#!/usr/bin/env python
"""
Visualize Image Quality: Local ROI & Global Token Clarity Analysis

This script visualizes:
1. Local ROI at different scales (Scale 2, Scale 4) - what the model actually "sees"
2. Global tokens - the downsampled global context
3. Smoothing effect - before/after avg_pool2d smoothing
4. ROI coverage analysis - can each node see its neighbors?

Based on current default parameters:
- img_size: 252×252
- basemap_scales: (2, 4)
- roi_k: 43 (ROI window size)
- global_pool_hw: (144, 144)
- global_grid: (3, 3)
- smooth_kernel: 3

Usage:
    conda activate satdino && python visualize_image_quality.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, Circle
from matplotlib.gridspec import GridSpec
import math
import torch
import torch.nn.functional as F
from PIL import Image


def load_real_basemap(basemap_path, target_size):
    """Load real basemap from tif file and resize to target size."""
    if not os.path.exists(basemap_path):
        raise FileNotFoundError(f"Basemap not found: {basemap_path}")
    
    img = Image.open(basemap_path)
    basemap_array = np.array(img, dtype=np.float32)
    
    print(f"  Original basemap size: {basemap_array.shape}")
    print(f"  Value range: [{basemap_array.min():.4f}, {basemap_array.max():.4f}]")
    
    # Resize to target size using AREA interpolation (good for downscaling)
    img_resized = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
    basemap_resized = np.array(img_resized, dtype=np.float32)
    
    # Normalize to [0, 1] if needed
    if basemap_resized.max() > 1.0:
        basemap_resized = basemap_resized / 255.0
    
    return basemap_resized


def compute_img_size(problem_size=20, pixel_density=56, target_patches=6):
    """Compute img_size based on adaptive patch size logic."""
    theoretical_size = problem_size ** 0.5 * pixel_density
    adaptive_patch_size = math.ceil(theoretical_size / target_patches)
    img_size = adaptive_patch_size * target_patches
    return img_size, adaptive_patch_size


def generate_sample_nodes(num_nodes=20, seed=42):
    """Generate sample node coordinates in [0, 1]."""
    np.random.seed(seed)
    return np.random.rand(num_nodes, 2).astype(np.float32)


def create_realistic_basemap(img_size, num_roads=25, road_width=4, seed=42):
    """Create a more realistic basemap with road-like patterns."""
    np.random.seed(seed)
    basemap = np.zeros((img_size, img_size), dtype=np.float32)
    
    # Add main roads (thicker)
    for _ in range(num_roads // 3):
        y1, x1 = np.random.randint(0, img_size, 2)
        y2, x2 = np.random.randint(0, img_size, 2)
        
        num_pts = max(abs(y2 - y1), abs(x2 - x1)) + 1
        if num_pts > 1:
            ys = np.linspace(y1, y2, num_pts).astype(int)
            xs = np.linspace(x1, x2, num_pts).astype(int)
            for y, x in zip(ys, xs):
                w = road_width + 2
                y_min, y_max = max(0, y - w), min(img_size, y + w + 1)
                x_min, x_max = max(0, x - w), min(img_size, x + w + 1)
                basemap[y_min:y_max, x_min:x_max] = 1.0
    
    # Add secondary roads (thinner)
    for _ in range(num_roads):
        y1, x1 = np.random.randint(0, img_size, 2)
        y2, x2 = np.random.randint(0, img_size, 2)
        
        num_pts = max(abs(y2 - y1), abs(x2 - x1)) + 1
        if num_pts > 1:
            ys = np.linspace(y1, y2, num_pts).astype(int)
            xs = np.linspace(x1, x2, num_pts).astype(int)
            for y, x in zip(ys, xs):
                y_min, y_max = max(0, y - road_width), min(img_size, y + road_width + 1)
                x_min, x_max = max(0, x - road_width), min(img_size, x + road_width + 1)
                basemap[y_min:y_max, x_min:x_max] = 1.0
    
    # Add some noise for realism
    noise = np.random.rand(img_size, img_size) * 0.1
    basemap = np.clip(basemap + noise, 0, 1)
    
    return basemap


def create_point_channel(img_size, coords, dilation=3):
    """Create point channel with node positions."""
    point_img = np.zeros((img_size, img_size), dtype=np.float32)
    
    for coord in coords:
        y = int(coord[0] * (img_size - 1))
        x = int(coord[1] * (img_size - 1))
        
        for dy in range(-dilation, dilation + 1):
            for dx in range(-dilation, dilation + 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < img_size and 0 <= xx < img_size:
                    point_img[yy, xx] = 1.0
    
    return point_img


def apply_smoothing(img, kernel_size=3):
    """Apply average pooling smoothing (same as MOTSPModel)."""
    if kernel_size <= 1:
        return img
    
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    smoothed = F.avg_pool2d(
        img_tensor, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=kernel_size // 2, 
        count_include_pad=False
    )
    return smoothed[0, 0].numpy()


def downsample_image(img, scale):
    """Downsample image by scale factor (same as MOTSPModel)."""
    if scale == 1:
        return img
    
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    downsampled = F.avg_pool2d(img_tensor, kernel_size=scale, stride=scale)
    return downsampled[0, 0].numpy()


def sample_roi(img, center_y, center_x, roi_k, boundary_aware=False):
    """Sample ROI centered at (center_y, center_x) using PyTorch grid_sample.
    
    Args:
        img: Input image (H, W)
        center_y, center_x: Node position (ROI center)
        roi_k: ROI size
        boundary_aware: If True, adjust center to avoid out-of-bounds regions
        
    Returns:
        sampled: ROI array (roi_k, roi_k)
        (adj_center_y, adj_center_x): Adjusted center (only if boundary_aware=True)
        (offset_y, offset_x): Node offset from ROI center (only if boundary_aware=True)
    """
    H, W = img.shape
    half = roi_k // 2
    
    # Boundary-aware: adjust center to keep ROI within image
    if boundary_aware:
        adj_center_y = max(half, min(H - 1 - half, center_y))
        adj_center_x = max(half, min(W - 1 - half, center_x))
        offset_y = center_y - adj_center_y  # Node offset from ROI center
        offset_x = center_x - adj_center_x
        sample_center_y = adj_center_y
        sample_center_x = adj_center_x
    else:
        adj_center_y, adj_center_x = center_y, center_x
        offset_y, offset_x = 0.0, 0.0
        sample_center_y = center_y
        sample_center_x = center_x
    
    # Use PyTorch grid_sample for correct boundary handling
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
    
    # Build grid for ROI sampling
    dy = torch.linspace(-half, half, steps=roi_k)
    dx = torch.linspace(-half, half, steps=roi_k)
    oy, ox = torch.meshgrid(dy, dx, indexing='ij')
    
    # Convert center to grid_sample coordinates [-1, 1]
    gx_center = sample_center_x / (W - 1) * 2.0 - 1.0 if W > 1 else 0.0
    gy_center = sample_center_y / (H - 1) * 2.0 - 1.0 if H > 1 else 0.0
    
    # Build full grid
    gx = gx_center + ox / (W - 1) * 2.0
    gy = gy_center + oy / (H - 1) * 2.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, roi_k, roi_k, 2)
    
    # Sample with zeros padding
    sampled = F.grid_sample(img_tensor, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    
    if boundary_aware:
        return sampled[0, 0].numpy(), (adj_center_y, adj_center_x), (offset_y, offset_x)
    else:
        return sampled[0, 0].numpy()


def compute_sparse_idx(coords, k=10):
    """Compute top-k Euclidean nearest neighbors."""
    N = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    dist[np.arange(N), np.arange(N)] = 1e6
    sparse_idx = np.argsort(dist, axis=-1)[:, :k]
    return sparse_idx, dist


def visualize_image_quality(save_path=None):
    """Main visualization function."""
    
    # =========================================================================
    # Parameters from train_n20_single_obj.sh
    # =========================================================================
    problem_size = 20
    pixel_density = 56
    target_patches = 6
    
    # Local ROI parameters - unified roi_k for all scales
    roi_k = 63  # Unified ROI size for all scales
    basemap_scales = (1, 2)  # Scale 1 = full resolution (like global), Scale 2 = larger coverage
    smooth_kernel = 1  # Disabled smoothing (1 = no smoothing)
    
    # Global token parameters - low-frequency global via pooling (matches your new setting)
    # This controls the effective resolution of the global basemap BEFORE grid split.
    global_pool_hw = (128, 128)
    global_grid = (4, 4)  # 4x4 patches
    # NOTE:
    # - In MOTSPModel, GLOBAL_SMOOTH_KERNEL only smooths basemap_raw for global tokens.
    # - It does NOT affect local ROI (which uses basemap_smooth_kernel).
    # Here we visualize a side-by-side comparison (kernel=1 vs kernel=5).
    global_smooth_kernels = (1, 5)
    
    sparse_k = 10
    
    # Compute img_size
    img_size, _ = compute_img_size(problem_size, pixel_density, target_patches)
    
    # Real basemap path
    real_basemap_path = "/home/yuepeng/codes/MMDM/GIMF-S/MMDataset/Gen_dataset/41.796906_123.410659/09_41.769951_123.374510_3000.0/mask_prob_41.769951_123.374510_3000.0_z16.tif"
    
    print("=" * 70)
    print("Image Quality Visualization (Using REAL Basemap)")
    print("=" * 70)
    print(f"\n【Configuration】")
    print(f"  img_size: {img_size}×{img_size} px")
    print(f"  basemap_scales: {basemap_scales}")
    print(f"  roi_k: {roi_k}×{roi_k} px (unified for all scales)")
    for s in basemap_scales:
        print(f"    Scale {s}: covers {roi_k*s}×{roi_k*s} original px")
    print(f"  smooth_kernel: {smooth_kernel}")
    print(f"  global_pool_hw: {global_pool_hw}")
    print(f"  global_grid: {global_grid}")
    print(f"  global_smooth_kernels: {global_smooth_kernels} (compare)")
    print(f"  basemap_path: {os.path.basename(real_basemap_path)}")
    
    # Generate data
    coords = generate_sample_nodes(problem_size, seed=42)
    
    # Load REAL basemap instead of synthetic one
    print(f"\n【Loading Real Basemap】")
    basemap = load_real_basemap(real_basemap_path, img_size)
    print(f"  Resized to: {basemap.shape}")
    
    point_channel = create_point_channel(img_size, coords, dilation=3)
    sparse_idx, dist_matrix = compute_sparse_idx(coords, k=sparse_k)
    
    # Convert coords to pixel
    node_y = coords[:, 0] * (img_size - 1)
    node_x = coords[:, 1] * (img_size - 1)
    
    # Apply smoothing
    basemap_smooth = apply_smoothing(basemap, smooth_kernel)
    
    # Select a sample node to visualize ROI (find edge node for better demo)
    # Find node closest to any corner to demonstrate boundary-aware effect
    corners = [(0, 0), (0, img_size-1), (img_size-1, 0), (img_size-1, img_size-1)]
    min_corner_dist = float('inf')
    sample_node = 0
    for i in range(problem_size):
        for cy, cx in corners:
            dist = np.sqrt((node_y[i] - cy)**2 + (node_x[i] - cx)**2)
            if dist < min_corner_dist:
                min_corner_dist = dist
                sample_node = i
    sample_y, sample_x = node_y[sample_node], node_x[sample_node]
    print(f"\n【Sample Node (Edge Node for Boundary-Aware Demo)】")
    print(f"  Node {sample_node} at ({sample_y:.1f}, {sample_x:.1f})")
    
    # =========================================================================
    # Create figure with subplots
    # =========================================================================
    fig = plt.figure(figsize=(20, 24))
    gs = GridSpec(6, 4, figure=fig, height_ratios=[1, 1, 1, 1, 1, 0.8])
    
    # =========================================================================
    # Row 1: Original images (basemap + point channel)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    ax1.set_title(f'Real Road Probability Map\n(Resized to {img_size}×{img_size} px)', fontsize=10)
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(point_channel, cmap='hot', vmin=0, vmax=1)
    ax2.scatter(node_x, node_y, c='cyan', s=20, marker='x', linewidths=1)
    ax2.set_title(f'Point Channel (Node Positions)\n{img_size}×{img_size} px', fontsize=10)
    ax2.axis('off')
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(basemap_smooth, cmap='gray', vmin=0, vmax=1)
    smooth_label = "No Smoothing" if smooth_kernel <= 1 else f"kernel={smooth_kernel}"
    ax3.set_title(f'Basemap Processing\n({smooth_label})', fontsize=10)
    ax3.axis('off')
    
    ax4 = fig.add_subplot(gs[0, 3])
    # Combined: basemap + point overlay
    combined = np.stack([basemap_smooth, basemap_smooth, basemap_smooth], axis=-1)
    combined[:, :, 0] = np.clip(combined[:, :, 0] + point_channel * 0.5, 0, 1)
    ax4.imshow(combined)
    ax4.scatter(node_x, node_y, c='red', s=30, edgecolors='white', linewidths=0.5)
    ax4.set_title(f'Combined View\n(Red = nodes)', fontsize=10)
    ax4.axis('off')
    
    # =========================================================================
    # Row 2: Local ROI Scale 1 Analysis (Boundary-Aware)
    # =========================================================================
    scale = 1
    downsampled_size = img_size // scale  # No downsampling
    basemap_s1 = downsample_image(basemap_smooth, scale)
    point_s1 = downsample_image(point_channel, scale)
    
    # Sample ROI with boundary-aware adjustment
    center_y_s1 = sample_y / scale
    center_x_s1 = sample_x / scale
    roi_s1, (adj_y_s1, adj_x_s1), (off_y_s1, off_x_s1) = sample_roi(
        basemap_s1, center_y_s1, center_x_s1, roi_k, boundary_aware=True)
    roi_s1_point, _, _ = sample_roi(point_s1, center_y_s1, center_x_s1, roi_k, boundary_aware=True)
    
    valid_s1 = (roi_s1 > 0).sum() / roi_s1.size * 100
    
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow(basemap_s1, cmap='gray', vmin=0, vmax=1)
    # Draw node position (red star)
    ax5.scatter([center_x_s1], [center_y_s1], c='red', s=100, marker='*', 
                edgecolors='white', linewidths=1, zorder=10)
    # Draw adjusted ROI center (blue dot) if different
    if abs(off_y_s1) > 0.1 or abs(off_x_s1) > 0.1:
        ax5.scatter([adj_x_s1], [adj_y_s1], c='blue', s=60, marker='o',
                    edgecolors='white', linewidths=0.5, zorder=9)
        ax5.annotate('', xy=(adj_x_s1, adj_y_s1), xytext=(center_x_s1, center_y_s1),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))
    # Draw ROI box (at adjusted position)
    half = roi_k // 2
    rect = Rectangle((adj_x_s1 - half, adj_y_s1 - half), roi_k, roi_k,
                     fill=False, edgecolor='green', linewidth=2)
    ax5.add_patch(rect)
    ax5.set_title(f'Scale 1: Boundary-Aware ROI\n{downsampled_size}×{downsampled_size} px\n(Green box = adjusted ROI)', fontsize=10)
    ax5.axis('off')
    
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.imshow(roi_s1, cmap='gray', vmin=0, vmax=1)
    # Mark node position in ROI
    node_in_roi_y_s1 = roi_k // 2 + off_y_s1
    node_in_roi_x_s1 = roi_k // 2 + off_x_s1
    ax6.scatter([node_in_roi_x_s1], [node_in_roi_y_s1], c='red', s=80, marker='*', edgecolors='white', linewidths=1)
    ax6.scatter([roi_k//2], [roi_k//2], c='blue', s=30, marker='o', edgecolors='white', linewidths=0.5, alpha=0.7)
    ax6.set_title(f'Scale 1: ROI Result\n{roi_k}×{roi_k} px, {valid_s1:.1f}% valid\n(covers {roi_k*scale}×{roi_k*scale} original px)', fontsize=10)
    ax6.axis('off')
    
    ax7 = fig.add_subplot(gs[1, 2])
    ax7.imshow(roi_s1_point, cmap='hot', vmin=0, vmax=1)
    ax7.scatter([node_in_roi_x_s1], [node_in_roi_y_s1], c='cyan', s=80, marker='*', edgecolors='white', linewidths=1)
    ax7.set_title(f'Scale 1: Point Channel in ROI\n(High resolution, small coverage)', fontsize=10)
    ax7.axis('off')
    
    # Combined ROI
    ax8 = fig.add_subplot(gs[1, 3])
    roi_s1_combined = np.stack([roi_s1, roi_s1, roi_s1], axis=-1)
    roi_s1_combined[:, :, 0] = np.clip(roi_s1_combined[:, :, 0] + roi_s1_point * 0.5, 0, 1)
    ax8.imshow(roi_s1_combined)
    ax8.scatter([node_in_roi_x_s1], [node_in_roi_y_s1], c='red', s=80, marker='*', edgecolors='white', linewidths=1)
    ax8.set_title(f'Scale 1: Combined ROI\n(Red★=node, offset=({off_y_s1:.1f},{off_x_s1:.1f}))', fontsize=10)
    ax8.axis('off')
    
    # =========================================================================
    # Row 3: Local ROI Scale 2 Analysis (Boundary-Aware, Larger Coverage)
    # =========================================================================
    scale = 2
    downsampled_size = img_size // scale
    basemap_s2 = downsample_image(basemap_smooth, scale)
    point_s2 = downsample_image(point_channel, scale)
    
    center_y_s2 = sample_y / scale
    center_x_s2 = sample_x / scale
    roi_s2, (adj_y_s2, adj_x_s2), (off_y_s2, off_x_s2) = sample_roi(
        basemap_s2, center_y_s2, center_x_s2, roi_k, boundary_aware=True)
    roi_s2_point, _, _ = sample_roi(point_s2, center_y_s2, center_x_s2, roi_k, boundary_aware=True)
    
    valid_s2 = (roi_s2 > 0).sum() / roi_s2.size * 100
    
    ax9 = fig.add_subplot(gs[2, 0])
    ax9.imshow(basemap_s2, cmap='gray', vmin=0, vmax=1)
    ax9.scatter([center_x_s2], [center_y_s2], c='red', s=100, marker='*',
                edgecolors='white', linewidths=1, zorder=10)
    if abs(off_y_s2) > 0.1 or abs(off_x_s2) > 0.1:
        ax9.scatter([adj_x_s2], [adj_y_s2], c='blue', s=60, marker='o',
                    edgecolors='white', linewidths=0.5, zorder=9)
        ax9.annotate('', xy=(adj_x_s2, adj_y_s2), xytext=(center_x_s2, center_y_s2),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))
    half = roi_k // 2
    rect = Rectangle((adj_x_s2 - half, adj_y_s2 - half), roi_k, roi_k,
                     fill=False, edgecolor='green', linewidth=2)
    ax9.add_patch(rect)
    ax9.set_title(f'Scale 2: Boundary-Aware ROI\n{downsampled_size}×{downsampled_size} px (1/2 resolution)', fontsize=10)
    ax9.axis('off')
    
    ax10 = fig.add_subplot(gs[2, 1])
    ax10.imshow(roi_s2, cmap='gray', vmin=0, vmax=1)
    node_in_roi_y_s2 = roi_k // 2 + off_y_s2
    node_in_roi_x_s2 = roi_k // 2 + off_x_s2
    ax10.scatter([node_in_roi_x_s2], [node_in_roi_y_s2], c='red', s=80, marker='*', edgecolors='white', linewidths=1)
    ax10.scatter([roi_k//2], [roi_k//2], c='blue', s=30, marker='o', edgecolors='white', linewidths=0.5, alpha=0.7)
    ax10.set_title(f'Scale 2: ROI Result\n{roi_k}×{roi_k} px, {valid_s2:.1f}% valid\n(covers {roi_k*scale}×{roi_k*scale} original px)', fontsize=10)
    ax10.axis('off')
    
    ax11 = fig.add_subplot(gs[2, 2])
    ax11.imshow(roi_s2_point, cmap='hot', vmin=0, vmax=1)
    ax11.scatter([node_in_roi_x_s2], [node_in_roi_y_s2], c='cyan', s=80, marker='*', edgecolors='white', linewidths=1)
    ax11.set_title(f'Scale 2: Point Channel in ROI\n(More neighbors visible!)', fontsize=10)
    ax11.axis('off')
    
    ax12 = fig.add_subplot(gs[2, 3])
    roi_s2_combined = np.stack([roi_s2, roi_s2, roi_s2], axis=-1)
    roi_s2_combined[:, :, 0] = np.clip(roi_s2_combined[:, :, 0] + roi_s2_point * 0.5, 0, 1)
    ax12.imshow(roi_s2_combined)
    ax12.scatter([node_in_roi_x_s2], [node_in_roi_y_s2], c='red', s=80, marker='*', edgecolors='white', linewidths=1)
    ax12.set_title(f'Scale 2: Combined ROI\n(Red★=node, offset=({off_y_s2:.1f},{off_x_s2:.1f}))', fontsize=10)
    ax12.axis('off')
    
    print(f"\n【Boundary-Aware ROI Results】")
    print(f"  Scale 1: {valid_s1:.1f}% valid pixels, offset=({off_y_s1:.1f}, {off_x_s1:.1f})")
    print(f"  Scale 2: {valid_s2:.1f}% valid pixels, offset=({off_y_s2:.1f}, {off_x_s2:.1f})")
    
    # =========================================================================
    # Row 4: Global Token Analysis
    # =========================================================================
    global_h, global_w = global_pool_hw
    grid_h, grid_w = global_grid
    
    # Pool point channel once (global point channel is NOT smoothed in MOTSPModel)
    point_tensor = torch.from_numpy(point_channel).unsqueeze(0).unsqueeze(0).float()
    global_point = F.adaptive_avg_pool2d(point_tensor, output_size=global_pool_hw)[0, 0].numpy()

    # Smooth (basemap only) then pool to global size, for multiple kernels
    global_basemaps = {}  # k -> pooled global basemap (H,W)
    for k in global_smooth_kernels:
        basemap_for_global = apply_smoothing(basemap, k)
        basemap_tensor = torch.from_numpy(basemap_for_global).unsqueeze(0).unsqueeze(0).float()
        global_basemap = F.adaptive_avg_pool2d(basemap_tensor, output_size=global_pool_hw)[0, 0].numpy()
        global_basemaps[int(k)] = global_basemap

    # Select baseline and target kernels for display
    k0 = int(global_smooth_kernels[0])
    k1 = int(global_smooth_kernels[-1])
    global_basemap_k0 = global_basemaps[k0]
    global_basemap_k1 = global_basemaps[k1]

    ax13 = fig.add_subplot(gs[3, 0])
    ax13.imshow(global_basemap_k0, cmap='gray', vmin=0, vmax=1)
    global_res_pct = global_h/img_size*100
    global_label = "Full Resolution" if global_res_pct >= 100 else f"{global_res_pct:.0f}% resolution"
    ax13.set_title(f'Global Basemap (kernel={k0})\n{global_h}×{global_w} px ({global_label})', fontsize=10)
    ax13.axis('off')
    
    ax14 = fig.add_subplot(gs[3, 1])
    ax14.imshow(global_basemap_k1, cmap='gray', vmin=0, vmax=1)
    ax14.set_title(f'Global Basemap (kernel={k1})\n(Expected to be blurrier)', fontsize=10)
    ax14.axis('off')
    
    # Show grid division on the blurrier global basemap
    ax15 = fig.add_subplot(gs[3, 2])
    ax15.imshow(global_basemap_k1, cmap='gray', vmin=0, vmax=1)
    patch_h = global_h // grid_h
    patch_w = global_w // grid_w
    for i in range(grid_h + 1):
        ax15.axhline(y=i * patch_h, color='red', linewidth=1)
    for j in range(grid_w + 1):
        ax15.axvline(x=j * patch_w, color='red', linewidth=1)
    # Number the patches
    for i in range(grid_h):
        for j in range(grid_w):
            ax15.text(j * patch_w + patch_w/2, i * patch_h + patch_h/2, 
                     f'{i*grid_w + j}', ha='center', va='center', 
                     fontsize=12, color='red', fontweight='bold')
    ax15.set_title(f'Global (kernel={k1}): {grid_h}×{grid_w}={grid_h*grid_w} Patches\nEach {patch_h}×{patch_w} px', fontsize=10)
    ax15.axis('off')
    
    # Show difference heatmap: |kernel=k1 - kernel=k0|
    ax16 = fig.add_subplot(gs[3, 3])
    diff = np.abs(global_basemap_k1 - global_basemap_k0)
    ax16.imshow(diff, cmap='magma')
    ax16.set_title(f'|Global(k={k1}) - Global(k={k0})|\n(Higher = larger change)', fontsize=10)
    ax16.axis('off')

    # Add an extra small overlay for point channel in Row 4 by reusing ax14's space is not possible
    # in current GridSpec. We keep point channel view in Row 1/combined views already.
    
    # =========================================================================
    # Row 5: ROI Coverage Analysis - Can we see neighbors?
    # =========================================================================
    ax17 = fig.add_subplot(gs[4, :2])
    ax17.imshow(basemap, cmap='gray', alpha=0.6)
    
    # Draw sample node and its ROIs
    sample_neighbors = sparse_idx[sample_node, :5]  # Top-5 neighbors
    
    colors = plt.cm.Set1(np.linspace(0, 1, 6))
    
    # Draw ROI boxes for each scale (unified roi_k)
    for scale_idx, scale in enumerate(basemap_scales):
        eff_roi = roi_k * scale
        half_eff = eff_roi // 2
        alpha = 0.2 if scale == 1 else 0.3
        linestyle = '--' if scale == 1 else '-'
        rect = Rectangle((sample_x - half_eff, sample_y - half_eff), eff_roi, eff_roi,
                         fill=True, facecolor=colors[0], edgecolor='red', 
                         alpha=alpha, linewidth=2, linestyle=linestyle)
        ax17.add_patch(rect)
    
    # Draw sample node
    ax17.scatter([sample_x], [sample_y], c='red', s=200, marker='*',
                edgecolors='black', linewidths=1, zorder=10, label=f'Node {sample_node}')
    
    # Draw neighbors and check visibility
    visibility_results = []
    for k_idx, neighbor in enumerate(sample_neighbors):
        ny, nx = node_y[neighbor], node_x[neighbor]
        dist = np.sqrt((sample_x - nx)**2 + (sample_y - ny)**2)
        
        # Check visibility at each scale (unified roi_k)
        vis_info = {}
        for scale in basemap_scales:
            eff_roi = roi_k * scale
            half_eff = eff_roi // 2
            in_roi = (sample_x - half_eff <= nx <= sample_x + half_eff) and \
                    (sample_y - half_eff <= ny <= sample_y + half_eff)
            vis_info[scale] = in_roi
        
        visibility_results.append((neighbor, dist, vis_info))
        
        # Draw neighbor
        color = 'green' if any(vis_info.values()) else 'gray'
        ax17.scatter([nx], [ny], c=color, s=100, marker='o',
                    edgecolors='black', linewidths=1, zorder=5)
        ax17.annotate(f'{neighbor}', (nx + 5, ny + 5), fontsize=9)
    
    # Draw other nodes (smaller)
    other_nodes = [i for i in range(problem_size) if i != sample_node and i not in sample_neighbors]
    ax17.scatter(node_x[other_nodes], node_y[other_nodes], c='lightgray', s=30, alpha=0.5)
    
    # Legend for ROI scales
    legend_patches = [
        mpatches.Patch(facecolor=colors[0], alpha=0.2, linestyle='--', edgecolor='red',
                      label=f'Scale 1: {roi_k*1}×{roi_k*1} px'),
        mpatches.Patch(facecolor=colors[0], alpha=0.3, linestyle='-', edgecolor='red',
                      label=f'Scale 2: {roi_k*2}×{roi_k*2} px'),
    ]
    ax17.legend(handles=legend_patches, loc='upper right')
    ax17.set_title(f'ROI Coverage Analysis for Node {sample_node}\n'
                   f'Green = visible in at least one scale, Gray = not visible', fontsize=11)
    ax17.set_xlim(-10, img_size + 10)
    ax17.set_ylim(img_size + 10, -10)
    
    # Visibility statistics table
    ax18 = fig.add_subplot(gs[4, 2:])
    ax18.axis('off')
    
    # Create table data
    table_data = [['Neighbor', 'Distance', 'Scale 1', 'Scale 2', 'Status']]
    for neighbor, dist, vis_info in visibility_results:
        s1_vis = '✓' if vis_info[1] else '✗'
        s2_vis = '✓' if vis_info[2] else '✗'
        status = 'VISIBLE' if any(vis_info.values()) else 'NOT visible'
        table_data.append([f'Node {neighbor}', f'{dist:.1f} px', s1_vis, s2_vis, status])
    
    table = ax18.table(cellText=table_data, loc='center', cellLoc='center',
                       colWidths=[0.15, 0.15, 0.12, 0.12, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.5, 1.8)
    
    num_cols = len(table_data[0])
    
    # Color the header
    for j in range(num_cols):
        table[(0, j)].set_facecolor('#4472C4')
        table[(0, j)].set_text_props(color='white', fontweight='bold')
    
    # Color status cells
    for i in range(1, len(table_data)):
        # Use actual column index (not -1)
        status_col = num_cols - 1
        if 'VISIBLE' in table_data[i][status_col]:
            table[(i, status_col)].set_facecolor('#C6EFCE')
        else:
            table[(i, status_col)].set_facecolor('#FFC7CE')
    
    ax18.set_title(f'Neighbor Visibility Analysis for Node {sample_node}', fontsize=11, pad=20)
    
    # =========================================================================
    # Row 6: Statistics Summary
    # =========================================================================
    ax19 = fig.add_subplot(gs[5, :])
    ax19.axis('off')
    
    # Compute overall statistics
    total_visible_s1 = 0
    total_visible_s2 = 0
    total_edges = 0
    
    for i in range(problem_size):
        for k_idx in range(sparse_k):
            j = sparse_idx[i, k_idx]
            xi, yi = node_x[i], node_y[i]
            xj, yj = node_x[j], node_y[j]
            
            total_edges += 1
            
            # Scale 1 (full resolution)
            eff_roi_1 = roi_k * 1
            half_1 = eff_roi_1 // 2
            if (xi - half_1 <= xj <= xi + half_1) and (yi - half_1 <= yj <= yi + half_1):
                total_visible_s1 += 1
            
            # Scale 2 
            eff_roi_2 = roi_k * 2
            half_2 = eff_roi_2 // 2
            if (xi - half_2 <= xj <= xi + half_2) and (yi - half_2 <= yj <= yi + half_2):
                total_visible_s2 += 1
    
    pct_s1 = total_visible_s1 / total_edges * 100
    pct_s2 = total_visible_s2 / total_edges * 100
    
    summary_text = f"""
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║                              IMAGE QUALITY & COVERAGE SUMMARY                             ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║  ORIGINAL IMAGE                                                                           ║
║    • Size: {img_size}×{img_size} = {img_size*img_size:,} pixels                                                    ║
║    • Channels: [Point Channel, Basemap Channel]                                           ║
║                                                                                           ║
║  LOCAL ROI (per node)                                                                     ║
║    • Scale 1: {img_size}×{img_size} → sample {roi_k}×{roi_k} → covers {roi_k*1}×{roi_k*1} px ({roi_k*1/img_size*100:.1f}% image)     Clarity: 100%   ║
║    • Scale 2: {img_size//2}×{img_size//2} → sample {roi_k}×{roi_k} → covers {roi_k*2}×{roi_k*2} px ({roi_k*2/img_size*100:.1f}% image)     Clarity: 50%    ║
║    • Smoothing: {"None" if smooth_kernel <= 1 else f"avg_pool2d(kernel={smooth_kernel})"}                                                            ║
║                                                                                           ║
║  GLOBAL TOKENS ({grid_h*grid_w} patches)                                                                ║
║    • Pooled size: {global_h}×{global_w} px (Clarity: {global_h/img_size*100:.1f}%)                                           ║
║    • Grid: {grid_h}×{grid_w} = {grid_h*grid_w} patches, each {global_h//grid_h}×{global_w//grid_w} px                                           ║
║    • Covers: 100% of image (coarse global context)                                        ║
║                                                                                           ║
║  NEIGHBOR VISIBILITY (top-{sparse_k} neighbors per node)                                            ║
║    • Scale 1 ({roi_k*1}×{roi_k*1} px): {pct_s1:.1f}% of neighbors visible                                        ║
║    • Scale 2 ({roi_k*2}×{roi_k*2} px): {pct_s2:.1f}% of neighbors visible                                       ║
║                                                                                           ║
║  CONCLUSION                                                                               ║
║    • Scale 1 ROI: same resolution as Global, small coverage ({pct_s1:.0f}% neighbor visibility)      ║
║    • Scale 2 ROI: larger coverage ({pct_s2:.0f}% neighbor visibility)                                  ║
║    • Global tokens provide coarse 100% coverage for overall context                       ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
"""
    
    ax19.text(0.5, 0.5, summary_text, transform=ax19.transAxes,
              fontsize=9, fontfamily='monospace',
              verticalalignment='center', horizontalalignment='center',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved figure to {save_path}")
    
    plt.show()
    
    return pct_s1, pct_s2


if __name__ == '__main__':
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'image_quality_visualization_pool128.png')
    
    pct_s1, pct_s2 = visualize_image_quality(save_path)
    
    print(f"\n【Overall Statistics】")
    print(f"  Scale 1 visibility: {pct_s1:.1f}%")
    print(f"  Scale 2 visibility: {pct_s2:.1f}%")
