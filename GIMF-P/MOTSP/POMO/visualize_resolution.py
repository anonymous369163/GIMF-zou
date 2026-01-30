#!/usr/bin/env python3
"""
Visualize the current resolution settings:
- Full image (128x128)
- ROI patches (43x43 per node)
- Global grid (96x96 pooled, 4x4 grid)
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

# Add parent paths
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")
sys.path.insert(0, "../..")


def load_basemap(basemap_path, resolution):
    """Load and resize basemap to target resolution."""
    img = Image.open(basemap_path)
    img_resized = img.resize((resolution, resolution), Image.Resampling.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32)
    # Normalize to [0, 1] if needed
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def sample_roi(basemap, coord, roi_k, boundary_aware=True):
    """
    Sample ROI around a coordinate.
    
    Args:
        basemap: (H, W) numpy array
        coord: (2,) coordinate in [0, 1] range, (row, col) format
        roi_k: ROI window size (odd number)
        boundary_aware: if True, shift ROI to stay within image bounds (no padding)
    
    Returns:
        roi: (roi_k, roi_k) numpy array
    """
    H, W = basemap.shape
    r = (roi_k - 1) // 2
    
    # Convert [0, 1] to pixel coordinates
    row = coord[0] * (H - 1)
    col = coord[1] * (W - 1)
    
    if boundary_aware:
        # Adjust ROI center to keep ROI within image bounds
        # This matches the actual implementation in MOTSPModel.py
        row = np.clip(row, r, H - 1 - r)
        col = np.clip(col, r, W - 1 - r)
    
    row = int(round(row))
    col = int(round(col))
    
    # Calculate ROI bounds
    row_start = max(0, row - r)
    row_end = min(H, row + r + 1)
    col_start = max(0, col - r)
    col_end = min(W, col + r + 1)
    
    # Extract ROI (may be smaller at boundaries if boundary_aware=False)
    roi = basemap[row_start:row_end, col_start:col_end]
    
    # Pad if necessary to get exact roi_k x roi_k (only when boundary_aware=False)
    if roi.shape[0] < roi_k or roi.shape[1] < roi_k:
        padded = np.zeros((roi_k, roi_k), dtype=roi.dtype)
        h, w = roi.shape
        pad_row = (roi_k - h) // 2
        pad_col = (roi_k - w) // 2
        padded[pad_row:pad_row+h, pad_col:pad_col+w] = roi
        roi = padded
    
    return roi


def create_global_grid(basemap, pool_hw, grid_shape):
    """
    Create global grid patches.
    
    Args:
        basemap: (H, W) numpy array
        pool_hw: (pool_h, pool_w) target pooling size
        grid_shape: (gh, gw) grid dimensions
    
    Returns:
        patches: list of (patch_h, patch_w) arrays
        pooled: (pool_h, pool_w) pooled array
    """
    # Convert to tensor for pooling
    bm_tensor = torch.from_numpy(basemap).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    
    # Pool to target size
    pooled = F.adaptive_avg_pool2d(bm_tensor, output_size=pool_hw)
    pooled_np = pooled.squeeze().numpy()
    
    # Split into grid
    gh, gw = grid_shape
    patch_h = pool_hw[0] // gh
    patch_w = pool_hw[1] // gw
    
    patches = []
    for i in range(gh):
        for j in range(gw):
            patch = pooled_np[i*patch_h:(i+1)*patch_h, j*patch_w:(j+1)*patch_w]
            patches.append(patch)
    
    return patches, pooled_np


def visualize_all(basemap_path, img_size=128, roi_k=43, pool_hw=(96, 96), grid_shape=(4, 4), 
                  num_nodes=20, seed=42):
    """
    Create comprehensive visualization.
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)  # (N, 2) in [0, 1]
    
    # Sample ROIs for each node
    rois = [sample_roi(basemap, coord, roi_k) for coord in coords]
    
    # Create global grid
    global_patches, pooled = create_global_grid(basemap, pool_hw, grid_shape)
    
    # Create figure
    fig = plt.figure(figsize=(20, 16))
    
    # ============================================
    # Row 1: Full image with nodes marked
    # ============================================
    ax1 = fig.add_subplot(3, 4, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    # Plot node positions
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=50, marker='o', 
                edgecolors='white', linewidths=1, label='Nodes')
    
    # Draw ROI boxes for first 3 nodes
    for i in range(min(3, num_nodes)):
        row, col = int(pixel_coords[i, 0]), int(pixel_coords[i, 1])
        r = (roi_k - 1) // 2
        rect = plt.Rectangle((col - r, row - r), roi_k, roi_k, 
                             fill=False, edgecolor=['cyan', 'yellow', 'lime'][i], 
                             linewidth=2, linestyle='--')
        ax1.add_patch(rect)
    
    ax1.set_title(f'Full Image ({img_size}x{img_size})\nwith {num_nodes} nodes', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Width (pixels)')
    ax1.set_ylabel('Height (pixels)')
    ax1.legend(loc='upper right')
    
    # ============================================
    # Row 1: Pooled global image
    # ============================================
    ax2 = fig.add_subplot(3, 4, 2)
    ax2.imshow(pooled, cmap='gray', vmin=0, vmax=1)
    
    # Draw grid lines
    gh, gw = grid_shape
    patch_h = pool_hw[0] // gh
    patch_w = pool_hw[1] // gw
    for i in range(1, gh):
        ax2.axhline(y=i * patch_h, color='red', linewidth=1, linestyle='--')
    for j in range(1, gw):
        ax2.axvline(x=j * patch_w, color='red', linewidth=1, linestyle='--')
    
    ax2.set_title(f'Global Pooled ({pool_hw[0]}x{pool_hw[1]})\nwith {gh}x{gw} grid', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Width (pixels)')
    ax2.set_ylabel('Height (pixels)')
    
    # ============================================
    # Row 1: Size comparison
    # ============================================
    ax3 = fig.add_subplot(3, 4, 3)
    ax3.axis('off')
    
    # Create size comparison visualization
    sizes = [
        (img_size, img_size, 'Full Image', 'blue'),
        (pool_hw[0], pool_hw[1], 'Global Pool', 'green'),
        (roi_k, roi_k, 'ROI Window', 'red'),
        (patch_h, patch_w, 'Global Patch', 'orange'),
    ]
    
    max_size = img_size
    for i, (h, w, label, color) in enumerate(sizes):
        scale = h / max_size
        rect = plt.Rectangle((0.1, 0.8 - i * 0.22), scale * 0.8, 0.15,
                             fill=True, facecolor=color, alpha=0.3,
                             edgecolor=color, linewidth=2)
        ax3.add_patch(rect)
        ax3.text(0.1 + scale * 0.8 + 0.02, 0.8 - i * 0.22 + 0.075,
                f'{label}\n{h}x{w} px', fontsize=10, va='center')
    
    ax3.set_xlim(0, 1.2)
    ax3.set_ylim(0, 1)
    ax3.set_title('Size Comparison', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Statistics
    # ============================================
    ax4 = fig.add_subplot(3, 4, 4)
    ax4.axis('off')
    
    stats_text = f"""Resolution Settings Summary
    
Full Image Size:     {img_size} x {img_size} = {img_size**2:,} pixels
Global Pool Size:    {pool_hw[0]} x {pool_hw[1]} = {pool_hw[0]*pool_hw[1]:,} pixels
Global Grid:         {gh} x {gw} = {gh*gw} patches
Global Patch Size:   {patch_h} x {patch_w} = {patch_h*patch_w:,} pixels
ROI Window Size:     {roi_k} x {roi_k} = {roi_k**2:,} pixels

Coverage Analysis:
- ROI covers {100*roi_k**2/img_size**2:.1f}% of full image
- Global patch covers {100*patch_h*patch_w/img_size**2:.1f}% of full image
- Total ROIs ({num_nodes}): {num_nodes*roi_k**2:,} pixels

Basemap Statistics:
- Min: {basemap.min():.3f}
- Max: {basemap.max():.3f}
- Mean: {basemap.mean():.3f}
- Std: {basemap.std():.3f}
"""
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.set_title('Statistics', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 2: First 4 ROI patches
    # ============================================
    for i in range(4):
        ax = fig.add_subplot(3, 4, 5 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1)
            coord = coords[i]
            ax.set_title(f'ROI Node {i}\ncoord=({coord[0]:.2f}, {coord[1]:.2f})\n{roi_k}x{roi_k} px',
                        fontsize=10)
            
            # Mark center
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=30, marker='+', linewidths=2)
        ax.axis('off')
    
    # ============================================
    # Row 3: Global grid patches (first 4)
    # ============================================
    for i in range(4):
        ax = fig.add_subplot(3, 4, 9 + i)
        if i < len(global_patches):
            ax.imshow(global_patches[i], cmap='gray', vmin=0, vmax=1)
            row_idx = i // gw
            col_idx = i % gw
            ax.set_title(f'Global Patch [{row_idx},{col_idx}]\n{patch_h}x{patch_w} px',
                        fontsize=10)
        ax.axis('off')
    
    plt.suptitle(f'Resolution Visualization: img_size={img_size}, roi_k={roi_k}, global={pool_hw}',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'resolution_visualization.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to: {save_path}")
    
    plt.close()
    
    return save_path


def visualize_comparison(basemap_path, img_size=128, roi_k=43, num_nodes=20, seed=42):
    """
    Compare two settings:
    1. With global pool (96x96, 4x4 grid) 
    2. Without global pool (128x128, 4x4 grid)
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Sample ROIs for each node
    rois = [sample_roi(basemap, coord, roi_k) for coord in coords]
    
    # Setting 1: With pool (96x96)
    pool_hw_1 = (96, 96)
    grid_shape = (4, 4)
    patches_1, pooled_1 = create_global_grid(basemap, pool_hw_1, grid_shape)
    
    # Setting 2: No pool (128x128)
    pool_hw_2 = (128, 128)
    patches_2, pooled_2 = create_global_grid(basemap, pool_hw_2, grid_shape)
    
    # Create figure
    fig = plt.figure(figsize=(24, 18))
    
    # ============================================
    # Row 1: Full image and comparison
    # ============================================
    ax1 = fig.add_subplot(4, 5, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=50, marker='o', 
                edgecolors='white', linewidths=1)
    ax1.set_title(f'Full Image\n{img_size}x{img_size}', fontsize=11, fontweight='bold')
    ax1.axis('off')
    
    # Setting 1: Pooled to 96x96
    ax2 = fig.add_subplot(4, 5, 2)
    ax2.imshow(pooled_1, cmap='gray', vmin=0, vmax=1)
    gh, gw = grid_shape
    patch_h_1 = pool_hw_1[0] // gh
    patch_w_1 = pool_hw_1[1] // gw
    for i in range(1, gh):
        ax2.axhline(y=i * patch_h_1, color='red', linewidth=1, linestyle='--')
    for j in range(1, gw):
        ax2.axvline(x=j * patch_w_1, color='red', linewidth=1, linestyle='--')
    ax2.set_title(f'With Pool: 96x96\nPatch: {patch_h_1}x{patch_w_1}', fontsize=11, fontweight='bold', color='blue')
    ax2.axis('off')
    
    # Setting 2: No pool (128x128)
    ax3 = fig.add_subplot(4, 5, 3)
    ax3.imshow(pooled_2, cmap='gray', vmin=0, vmax=1)
    patch_h_2 = pool_hw_2[0] // gh
    patch_w_2 = pool_hw_2[1] // gw
    for i in range(1, gh):
        ax3.axhline(y=i * patch_h_2, color='lime', linewidth=1, linestyle='--')
    for j in range(1, gw):
        ax3.axvline(x=j * patch_w_2, color='lime', linewidth=1, linestyle='--')
    ax3.set_title(f'No Pool: 128x128\nPatch: {patch_h_2}x{patch_w_2}', fontsize=11, fontweight='bold', color='green')
    ax3.axis('off')
    
    # Size comparison
    ax4 = fig.add_subplot(4, 5, 4)
    ax4.axis('off')
    sizes = [
        (img_size, 'Full Image', 'gray'),
        (roi_k, 'ROI Window', 'red'),
        (patch_h_1, 'Global Patch\n(with pool)', 'blue'),
        (patch_h_2, 'Global Patch\n(no pool)', 'green'),
    ]
    max_size = img_size
    y_pos = 0.85
    for sz, label, color in sizes:
        scale = sz / max_size
        rect = plt.Rectangle((0.05, y_pos - 0.12), scale * 0.5, 0.1,
                             fill=True, facecolor=color, alpha=0.3,
                             edgecolor=color, linewidth=2)
        ax4.add_patch(rect)
        ax4.text(0.05 + scale * 0.5 + 0.02, y_pos - 0.07,
                f'{label}\n{sz}x{sz}', fontsize=9, va='center')
        y_pos -= 0.22
    ax4.set_xlim(0, 1.1)
    ax4.set_ylim(0, 1)
    ax4.set_title('Size Comparison', fontsize=11, fontweight='bold')
    
    # Statistics
    ax5 = fig.add_subplot(4, 5, 5)
    ax5.axis('off')
    stats_text = f"""Comparison Summary

Setting 1 (With Pool):
  Global: 96x96 -> 4x4 grid
  Patch size: {patch_h_1}x{patch_w_1} = {patch_h_1*patch_w_1} px
  Coverage: {100*patch_h_1*patch_w_1/img_size**2:.1f}% of full

Setting 2 (No Pool):
  Global: 128x128 -> 4x4 grid
  Patch size: {patch_h_2}x{patch_w_2} = {patch_h_2*patch_w_2} px
  Coverage: {100*patch_h_2*patch_w_2/img_size**2:.1f}% of full

ROI Window: {roi_k}x{roi_k} = {roi_k**2} px
  Coverage: {100*roi_k**2/img_size**2:.1f}% of full

Key Insight:
  No-pool patch ({patch_h_2}x{patch_w_2}) is
  similar to ROI ({roi_k}x{roi_k})!
"""
    ax5.text(0.05, 0.95, stats_text, transform=ax5.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax5.set_title('Statistics', fontsize=11, fontweight='bold')
    
    # ============================================
    # Row 2: Global patches WITH pool (96x96 -> 24x24 patches)
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(4, 5, 6 + i)
        if i < len(patches_1):
            ax.imshow(patches_1[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            row_idx = i // gw
            col_idx = i % gw
            ax.set_title(f'Pool Patch [{row_idx},{col_idx}]\n{patch_h_1}x{patch_w_1}', fontsize=9, color='blue')
        ax.axis('off')
    
    # ============================================
    # Row 3: Global patches WITHOUT pool (128x128 -> 32x32 patches)
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(4, 5, 11 + i)
        if i < len(patches_2):
            ax.imshow(patches_2[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            row_idx = i // gw
            col_idx = i % gw
            ax.set_title(f'No-Pool Patch [{row_idx},{col_idx}]\n{patch_h_2}x{patch_w_2}', fontsize=9, color='green')
        ax.axis('off')
    
    # ============================================
    # Row 4: ROI patches for comparison
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(4, 5, 16 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(f'ROI Node {i}\n{roi_k}x{roi_k}', fontsize=9, color='red')
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=20, marker='+', linewidths=1)
        ax.axis('off')
    
    plt.suptitle(f'Comparison: Global Pool (96x96) vs No Pool (128x128) | img_size={img_size}, roi_k={roi_k}',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'resolution_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved comparison to: {save_path}")
    
    plt.close()
    return save_path


def apply_soft_binary(arr, threshold='adaptive', sharpness=8.0):
    """Apply soft binary enhancement to improve contrast.
    
    Args:
        arr: Input array with values in [0, 1]
        threshold: 'adaptive' (uses mean + 0.5*std) or a float value
        sharpness: Controls the steepness of the sigmoid transition
    """
    arr = np.clip(arr, 0.0, 1.0)
    
    if threshold == 'adaptive':
        # Use mean + 0.5*std as threshold to separate roads from background
        threshold_val = arr.mean() + 0.5 * arr.std()
    else:
        threshold_val = float(threshold)
    
    return 1.0 / (1.0 + np.exp(-(arr - threshold_val) * sharpness)), threshold_val


def visualize_soft_binary_comparison(basemap_path, img_size=64, roi_k=21, num_nodes=20, seed=42):
    """
    Compare multiple soft binary enhancement strategies at 64x64 resolution.
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap_orig = load_basemap(basemap_path, img_size)
    
    # Strategy 1: Mild enhancement (current: mean + 0.5*std, sharpness=8)
    basemap_mild, thresh_mild = apply_soft_binary(basemap_orig, threshold='adaptive', sharpness=8.0)
    
    # Strategy 2: Strong enhancement (mean only, higher sharpness=15)
    thresh_strong = basemap_orig.mean()
    basemap_strong = 1.0 / (1.0 + np.exp(-(basemap_orig - thresh_strong) * 15.0))
    
    # Strategy 3: Very strong (mean - 0.5*std, sharpness=20) - more roads preserved
    thresh_vstrong = basemap_orig.mean() - 0.5 * basemap_orig.std()
    basemap_vstrong = 1.0 / (1.0 + np.exp(-(basemap_orig - thresh_vstrong) * 20.0))
    
    # Use Strategy 2 (strong) as default for comparison below
    basemap_soft = basemap_strong
    threshold_val = thresh_strong
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Sample ROIs for all versions
    rois_orig = [sample_roi(basemap_orig, coord, roi_k) for coord in coords]
    rois_mild = [sample_roi(basemap_mild, coord, roi_k) for coord in coords]
    rois_strong = [sample_roi(basemap_strong, coord, roi_k) for coord in coords]
    rois_vstrong = [sample_roi(basemap_vstrong, coord, roi_k) for coord in coords]
    
    # Create global grid for all versions
    grid_shape = (4, 4)
    patches_orig, _ = create_global_grid(basemap_orig, (img_size, img_size), grid_shape)
    patches_mild, _ = create_global_grid(basemap_mild, (img_size, img_size), grid_shape)
    patches_strong, _ = create_global_grid(basemap_strong, (img_size, img_size), grid_shape)
    patches_vstrong, _ = create_global_grid(basemap_vstrong, (img_size, img_size), grid_shape)
    
    # Create figure
    fig = plt.figure(figsize=(24, 20))
    
    # ============================================
    # Row 1: Compare 4 strategies
    # ============================================
    pixel_coords = coords * (img_size - 1)
    
    # Original
    ax1 = fig.add_subplot(5, 5, 1)
    ax1.imshow(basemap_orig, cmap='gray', vmin=0, vmax=1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=30, marker='o', 
                edgecolors='white', linewidths=1)
    ax1.set_title(f'Original\nmean={basemap_orig.mean():.3f}', fontsize=10, fontweight='bold', color='blue')
    ax1.axis('off')
    
    # Strategy 1: Mild (mean + 0.5*std, sharpness=8)
    ax2 = fig.add_subplot(5, 5, 2)
    ax2.imshow(basemap_mild, cmap='gray', vmin=0, vmax=1)
    ax2.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=30, marker='o', 
                edgecolors='white', linewidths=1)
    ax2.set_title(f'Mild\nth={thresh_mild:.3f}, s=8', fontsize=10, fontweight='bold', color='green')
    ax2.axis('off')
    
    # Strategy 2: Strong (mean, sharpness=15)
    ax3 = fig.add_subplot(5, 5, 3)
    ax3.imshow(basemap_strong, cmap='gray', vmin=0, vmax=1)
    ax3.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=30, marker='o', 
                edgecolors='white', linewidths=1)
    ax3.set_title(f'Strong\nth={thresh_strong:.3f}, s=15', fontsize=10, fontweight='bold', color='orange')
    ax3.axis('off')
    
    # Strategy 3: Very Strong (mean - 0.5*std, sharpness=20)
    ax4 = fig.add_subplot(5, 5, 4)
    ax4.imshow(basemap_vstrong, cmap='gray', vmin=0, vmax=1)
    ax4.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=30, marker='o', 
                edgecolors='white', linewidths=1)
    ax4.set_title(f'V.Strong\nth={thresh_vstrong:.3f}, s=20', fontsize=10, fontweight='bold', color='red')
    ax4.axis('off')
    
    # Histogram comparison
    ax5 = fig.add_subplot(5, 5, 5)
    ax5.hist(basemap_orig.flatten(), bins=50, alpha=0.4, label='Orig', color='blue')
    ax5.hist(basemap_mild.flatten(), bins=50, alpha=0.4, label='Mild', color='green')
    ax5.hist(basemap_strong.flatten(), bins=50, alpha=0.4, label='Strong', color='orange')
    ax5.hist(basemap_vstrong.flatten(), bins=50, alpha=0.4, label='V.Strong', color='red')
    ax5.set_xlabel('Pixel Value')
    ax5.set_ylabel('Count')
    ax5.set_title('Histogram', fontsize=10, fontweight='bold')
    ax5.legend(fontsize=7)
    
    # Statistics panel (moved to a text box below)
    gh, gw = grid_shape
    patch_size = img_size // gh
    
    # ============================================
    # Row 2: ROI comparison for node 0 (4 strategies)
    # ============================================
    roi_idx = 1  # Pick a node with interesting features
    strategies = [
        (rois_orig[roi_idx], 'Original', 'blue'),
        (rois_mild[roi_idx], 'Mild', 'green'),
        (rois_strong[roi_idx], 'Strong', 'orange'),
        (rois_vstrong[roi_idx], 'V.Strong', 'red'),
    ]
    for i, (roi, name, color) in enumerate(strategies):
        ax = fig.add_subplot(5, 5, 6 + i)
        ax.imshow(roi, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(f'{name} ROI\n{roi_k}x{roi_k}', fontsize=9, color=color)
        center = (roi_k - 1) // 2
        ax.scatter([center], [center], c='red', s=20, marker='+', linewidths=1)
        ax.axis('off')
    
    # Statistics panel
    ax_stats = fig.add_subplot(5, 5, 10)
    ax_stats.axis('off')
    stats_text = f"""Strategy Comparison:

Original:
  mean={basemap_orig.mean():.3f}
  std={basemap_orig.std():.3f}

Mild (th=m+0.5s, s=8):
  mean={basemap_mild.mean():.3f}
  std={basemap_mild.std():.3f}

Strong (th=m, s=15):
  mean={basemap_strong.mean():.3f}
  std={basemap_strong.std():.3f}

V.Strong (th=m-0.5s, s=20):
  mean={basemap_vstrong.mean():.3f}
  std={basemap_vstrong.std():.3f}
"""
    ax_stats.text(0.0, 0.95, stats_text, transform=ax_stats.transAxes, fontsize=8,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # ============================================
    # Row 3: Another ROI comparison
    # ============================================
    roi_idx2 = 3
    for i, (rois, name, color) in enumerate([(rois_orig, 'Orig', 'blue'), 
                                              (rois_mild, 'Mild', 'green'),
                                              (rois_strong, 'Strong', 'orange'),
                                              (rois_vstrong, 'V.Strong', 'red')]):
        ax = fig.add_subplot(5, 5, 11 + i)
        ax.imshow(rois[roi_idx2], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(f'{name} ROI{roi_idx2}', fontsize=9, color=color)
        center = (roi_k - 1) // 2
        ax.scatter([center], [center], c='red', s=20, marker='+', linewidths=1)
        ax.axis('off')
    
    # Recommendation panel
    ax_rec = fig.add_subplot(5, 5, 15)
    ax_rec.axis('off')
    rec_text = """Recommendation:

Strong (s=15) or 
V.Strong (s=20):

- Clearer road/bg
- Better for learning
- Low-res needs high
  contrast

Trade-off:
- May lose thin roads
- OK at 64x64
"""
    ax_rec.text(0.0, 0.95, rec_text, transform=ax_rec.transAxes, fontsize=8,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # ============================================
    # Row 4: Global patches comparison (patch 0)
    # ============================================
    patch_idx = 5  # Pick an interesting patch
    for i, (patches, name, color) in enumerate([(patches_orig, 'Orig', 'blue'),
                                                  (patches_mild, 'Mild', 'green'),
                                                  (patches_strong, 'Strong', 'orange'),
                                                  (patches_vstrong, 'V.Strong', 'red')]):
        ax = fig.add_subplot(5, 5, 16 + i)
        ax.imshow(patches[patch_idx], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        row_idx = patch_idx // gw
        col_idx = patch_idx % gw
        ax.set_title(f'{name} [{row_idx},{col_idx}]', fontsize=9, color=color)
        ax.axis('off')
    
    ax_blank = fig.add_subplot(5, 5, 20)
    ax_blank.axis('off')
    
    # ============================================
    # Row 5: Another global patch comparison
    # ============================================
    patch_idx2 = 10
    for i, (patches, name, color) in enumerate([(patches_orig, 'Orig', 'blue'),
                                                  (patches_mild, 'Mild', 'green'),
                                                  (patches_strong, 'Strong', 'orange'),
                                                  (patches_vstrong, 'V.Strong', 'red')]):
        ax = fig.add_subplot(5, 5, 21 + i)
        ax.imshow(patches[patch_idx2], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        row_idx = patch_idx2 // gw
        col_idx = patch_idx2 % gw
        ax.set_title(f'{name} [{row_idx},{col_idx}]', fontsize=9, color=color)
        ax.axis('off')
    
    ax_blank2 = fig.add_subplot(5, 5, 25)
    ax_blank2.axis('off')
    
    plt.suptitle(f'Soft Binary Enhancement Strategies | 64x64, ROI={roi_k}x{roi_k}, Patch={patch_size}x{patch_size}',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'resolution_64_soft_binary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved to: {save_path}")
    
    plt.close()
    return save_path


def visualize_roi_sizes(basemap_path, img_size=64, num_nodes=20, seed=42):
    """
    Compare different ROI sizes at 64x64 resolution.
    """
    np.random.seed(seed)
    
    # Load basemap and apply strong soft binary
    basemap_orig = load_basemap(basemap_path, img_size)
    thresh = basemap_orig.mean()
    basemap = 1.0 / (1.0 + np.exp(-(basemap_orig - thresh) * 15.0))
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Different ROI sizes to compare (must be odd)
    roi_sizes = [21, 31, 41, 51]  # ~33%, ~48%, ~64%, ~80% coverage
    
    # Create figure
    fig = plt.figure(figsize=(20, 16))
    
    # Row 1: Full image with ROI boxes for different sizes
    ax_full = fig.add_subplot(4, 5, 1)
    ax_full.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    pixel_coords = coords * (img_size - 1)
    ax_full.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=30, marker='o', 
                    edgecolors='white', linewidths=1)
    ax_full.set_title(f'Full Image\n{img_size}x{img_size}', fontsize=11, fontweight='bold')
    ax_full.axis('off')
    
    # Show ROI coverage comparison
    colors = ['blue', 'green', 'orange', 'red']
    for i, (roi_k, color) in enumerate(zip(roi_sizes, colors)):
        ax = fig.add_subplot(4, 5, 2 + i)
        ax.imshow(basemap, cmap='gray', vmin=0, vmax=1)
        
        # Draw ROI box for node 0
        node_idx = 1
        cy, cx = pixel_coords[node_idx]
        half_k = roi_k // 2
        rect = plt.Rectangle((cx - half_k, cy - half_k), roi_k, roi_k,
                             fill=False, edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.scatter([cx], [cy], c='red', s=40, marker='o', edgecolors='white', linewidths=1)
        
        coverage = (roi_k / img_size) * 100
        ax.set_title(f'ROI={roi_k}x{roi_k}\n{coverage:.0f}% coverage', 
                    fontsize=11, fontweight='bold', color=color)
        ax.axis('off')
    
    # Rows 2-4: ROI samples for each size
    node_indices = [1, 3, 5]  # Pick 3 nodes to show
    for row, node_idx in enumerate(node_indices):
        for col, (roi_k, color) in enumerate(zip(roi_sizes, colors)):
            ax = fig.add_subplot(4, 5, 6 + row * 5 + col)
            roi = sample_roi(basemap, coords[node_idx], roi_k)
            ax.imshow(roi, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=30, marker='+', linewidths=2)
            ax.set_title(f'Node{node_idx} ROI={roi_k}', fontsize=10, color=color)
            ax.axis('off')
        
        # Add info panel on the right
        ax_info = fig.add_subplot(4, 5, 6 + row * 5 + 4)
        ax_info.axis('off')
        if row == 0:
            info_text = f"""ROI Size Comparison

img_size = {img_size}x{img_size}

ROI options:
  21x21: ~33% (current)
  31x31: ~48% 
  41x41: ~64%
  51x51: ~80%

Larger ROI = more
global context but
less local detail
"""
            ax_info.text(0.0, 0.95, info_text, transform=ax_info.transAxes, fontsize=10,
                        verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        elif row == 1:
            rec_text = f"""Recommendation:

For edge prediction:
- 31x31 (~48%): good
  balance of local
  and global context

- 41x41 (~64%): more
  global, still sees
  local roads

Global tokens (16x16)
provide additional
context anyway.
"""
            ax_info.text(0.0, 0.95, rec_text, transform=ax_info.transAxes, fontsize=10,
                        verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.suptitle(f'ROI Size Comparison | Image={img_size}x{img_size}, Soft Binary (Strong)',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'roi_size_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved to: {save_path}")
    
    plt.close()
    return save_path


def visualize_512_config(basemap_path, img_size=512, roi_k=127, num_nodes=20, seed=42):
    """
    Visualize the 512x512 configuration.
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution (no soft binary for high res)
    basemap = load_basemap(basemap_path, img_size)
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Sample ROIs
    rois = [sample_roi(basemap, coord, roi_k) for coord in coords]
    
    # Create global grid (pooled to 128x128)
    global_pool_size = 128
    global_grid = (4, 4)
    # Resize using PIL for global pooling
    basemap_pil = Image.fromarray((basemap * 255).astype(np.uint8))
    basemap_pooled_pil = basemap_pil.resize((global_pool_size, global_pool_size), Image.Resampling.LANCZOS)
    basemap_pooled = np.array(basemap_pooled_pil).astype(np.float32) / 255.0
    patches, _ = create_global_grid(basemap_pooled, (global_pool_size, global_pool_size), global_grid)
    patch_size = global_pool_size // global_grid[0]
    
    # Create figure
    fig = plt.figure(figsize=(24, 16))
    
    # Row 1: Full image and configurations
    ax1 = fig.add_subplot(4, 6, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=30, marker='o', 
                edgecolors='white', linewidths=1)
    ax1.set_title(f'Full Image\n{img_size}x{img_size}', fontsize=11, fontweight='bold')
    ax1.axis('off')
    
    # Show ROI coverage on full image
    ax2 = fig.add_subplot(4, 6, 2)
    ax2.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    node_idx = 5
    cy, cx = pixel_coords[node_idx]
    half_k = roi_k // 2
    rect = plt.Rectangle((cx - half_k, cy - half_k), roi_k, roi_k,
                         fill=False, edgecolor='red', linewidth=2)
    ax2.add_patch(rect)
    ax2.scatter([cx], [cy], c='red', s=40, marker='o', edgecolors='white', linewidths=1)
    coverage = (roi_k / img_size) * 100
    ax2.set_title(f'ROI Coverage\n{roi_k}x{roi_k} ({coverage:.0f}%)', fontsize=11, fontweight='bold', color='red')
    ax2.axis('off')
    
    # Show pooled global image
    ax3 = fig.add_subplot(4, 6, 3)
    ax3.imshow(basemap_pooled, cmap='gray', vmin=0, vmax=1)
    ax3.set_title(f'Global Pooled\n{global_pool_size}x{global_pool_size}', fontsize=11, fontweight='bold', color='blue')
    ax3.axis('off')
    
    # Configuration info
    ax4 = fig.add_subplot(4, 6, 4)
    ax4.axis('off')
    config_text = f"""Configuration (512x512)

Image: {img_size}x{img_size}
  - No soft binary
  - Original resolution

ROI: {roi_k}x{roi_k}
  - Coverage: ~{coverage:.0f}%
  - Clear road details
  - Local context

Global: {global_pool_size}x{global_pool_size}
  - Grid: {global_grid[0]}x{global_grid[1]}
  - Patch: {patch_size}x{patch_size}
  - Pooled for efficiency
"""
    ax4.text(0.0, 0.95, config_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.set_title('Configuration', fontsize=11, fontweight='bold')
    
    # Histogram
    ax5 = fig.add_subplot(4, 6, 5)
    ax5.hist(basemap.flatten(), bins=50, alpha=0.7, color='blue')
    ax5.set_xlabel('Pixel Value')
    ax5.set_ylabel('Count')
    ax5.set_title('Histogram', fontsize=11, fontweight='bold')
    
    # Size comparison
    ax6 = fig.add_subplot(4, 6, 6)
    ax6.axis('off')
    sizes = [
        (img_size, 'Full Image', 'gray', 1.0),
        (roi_k, 'ROI', 'red', roi_k/img_size),
        (global_pool_size, 'Global Pool', 'blue', global_pool_size/img_size),
        (patch_size, 'Global Patch', 'orange', patch_size/img_size),
    ]
    y_pos = 0.9
    for sz, label, color, scale in sizes:
        rect = plt.Rectangle((0.05, y_pos - 0.15), scale * 0.6, 0.1,
                             fill=True, facecolor=color, alpha=0.3,
                             edgecolor=color, linewidth=2)
        ax6.add_patch(rect)
        ax6.text(0.05 + scale * 0.6 + 0.02, y_pos - 0.1,
                f'{label}: {sz}', fontsize=9, va='center')
        y_pos -= 0.2
    ax6.set_xlim(0, 1.1)
    ax6.set_ylim(0, 1)
    ax6.set_title('Size Comparison', fontsize=11, fontweight='bold')
    
    # Row 2-3: ROI samples
    for i in range(6):
        ax = fig.add_subplot(4, 6, 7 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(f'ROI Node{i}\n{roi_k}x{roi_k}', fontsize=9, color='red')
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=20, marker='+', linewidths=1)
        ax.axis('off')
    
    for i in range(6):
        ax = fig.add_subplot(4, 6, 13 + i)
        if i + 6 < len(rois):
            ax.imshow(rois[i + 6], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(f'ROI Node{i+6}\n{roi_k}x{roi_k}', fontsize=9, color='red')
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=20, marker='+', linewidths=1)
        ax.axis('off')
    
    # Row 4: Global patches
    for i in range(6):
        ax = fig.add_subplot(4, 6, 19 + i)
        if i < len(patches):
            ax.imshow(patches[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            row_idx = i // global_grid[1]
            col_idx = i % global_grid[1]
            ax.set_title(f'Global [{row_idx},{col_idx}]\n{patch_size}x{patch_size}', fontsize=9, color='blue')
        ax.axis('off')
    
    plt.suptitle(f'512x512 Resolution Configuration | ROI={roi_k}x{roi_k}, GlobalPool={global_pool_size}x{global_pool_size}',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'resolution_512_config.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved to: {save_path}")
    
    plt.close()
    return save_path


def main():
    # Find a sample basemap
    dataset_root = '../../../MMDataset/Gen_dataset_V1/Gen_dataset'
    
    # Try to find a basemap file
    basemap_path = None
    
    if os.path.exists(dataset_root):
        import glob
        # Look for any basemap file
        patterns = [
            os.path.join(dataset_root, '*', '*', 'mask_prob_*.tif'),
        ]
        for pattern in patterns:
            files = glob.glob(pattern)
            if files:
                basemap_path = files[0]
                break
    
    # Fallback paths
    if basemap_path is None or not os.path.exists(basemap_path):
        fallback_paths = [
            "/home/yuepeng/codes/MMDM/GIMF-S/MMDataset/Gen_dataset/41.796906_123.410659/09_41.769951_123.374510_3000.0/mask_prob_41.769951_123.374510_3000.0_z16.tif",
            "/home/yuepeng/code2/MMDM/GIMF-S/MMDataset/Gen_dataset_V1/Gen_dataset/39.906357_116.391299/00_39.919830_116.391299_3000.0/mask_prob_39.919830_116.391299_3000.0_z16.tif",
        ]
        for path in fallback_paths:
            if os.path.exists(path):
                basemap_path = path
                break
    
    if basemap_path is None or not os.path.exists(basemap_path):
        print("Error: Could not find a basemap file.")
        print("Please specify a basemap path manually.")
        return
    
    print(f"Using basemap: {basemap_path}")
    
    # Visualize 512x512 configuration
    img_size = 512
    roi_k = 127
    
    save_path = visualize_512_config(
        basemap_path=basemap_path,
        img_size=img_size,
        roi_k=roi_k,
        num_nodes=20,
        seed=42
    )
    
    print(f"\n512x512 Configuration Visualization complete!")
    print(f"\nCurrent settings:")
    print(f"  - Image size: {img_size}x{img_size}")
    print(f"  - ROI window: {roi_k}x{roi_k} (~{roi_k/img_size*100:.0f}% coverage)")
    print(f"  - Global pool: 128x128")
    print(f"  - Global grid: 4x4")
    print(f"  - Global patch: 32x32")
    print(f"  - Soft binary: disabled (high res has clear details)")


if __name__ == '__main__':
    main()
