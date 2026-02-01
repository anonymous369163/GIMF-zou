#!/usr/bin/env python3
"""
Visualize the current ALBEF edge pretraining configuration:
- Image: 64x64
- ROI: 11x11 per node
- Pool: mean_max

Shows:
1. What 64x64 image looks like
2. What each ROI patch looks like
3. Coverage analysis
4. Node overlap analysis
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle, Circle
from matplotlib.collections import PatchCollection
import matplotlib.colors as mcolors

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


def sample_roi_numpy(basemap, coord, roi_k, img_size, boundary_aware=True):
    """
    Sample ROI around a coordinate (numpy version for visualization).
    
    Args:
        basemap: (H, W) numpy array
        coord: (2,) coordinate in [0, 1] range, (row, col) format
        roi_k: ROI window size (odd number)
        img_size: image size
        boundary_aware: if True, shift ROI center to keep entire ROI within image bounds (no padding)
    
    Returns:
        roi: (roi_k, roi_k) numpy array
        roi_bounds: (row_start, row_end, col_start, col_end) actual bounds
    """
    H, W = basemap.shape
    r = (roi_k - 1) // 2
    
    # Convert [0, 1] to pixel coordinates
    row = coord[0] * (H - 1)
    col = coord[1] * (W - 1)
    
    if boundary_aware:
        # Shift ROI center to ensure entire ROI stays within image bounds
        # Clamp center so that [center - r, center + r] is within [0, H-1] or [0, W-1]
        row = np.clip(row, r, H - 1 - r)
        col = np.clip(col, r, W - 1 - r)
    
    row_center = int(round(row))
    col_center = int(round(col))
    
    # Calculate ROI bounds
    row_start = row_center - r
    row_end = row_center + r + 1
    col_start = col_center - r
    col_end = col_center + r + 1
    
    # Ensure bounds are valid (should always be true if boundary_aware=True)
    row_start = max(0, row_start)
    row_end = min(H, row_end)
    col_start = max(0, col_start)
    col_end = min(W, col_end)
    
    # Extract ROI
    roi = basemap[row_start:row_end, col_start:col_end]
    
    # Pad if necessary to get exact roi_k x roi_k (only when boundary_aware=False)
    if roi.shape[0] < roi_k or roi.shape[1] < roi_k:
        padded = np.zeros((roi_k, roi_k), dtype=roi.dtype)
        h, w = roi.shape
        # Center the actual roi in the padded array
        pad_row = (roi_k - h) // 2
        pad_col = (roi_k - w) // 2
        padded[pad_row:pad_row+h, pad_col:pad_col+w] = roi
        roi = padded
    
    return roi, (row_start, row_end, col_start, col_end)


def count_nodes_in_roi(coords, center_coord, roi_k, img_size):
    """
    Count how many nodes fall within a ROI centered at center_coord.
    
    Args:
        coords: (N, 2) all node coordinates in [0,1]
        center_coord: (2,) center coordinate in [0,1]
        roi_k: ROI size
        img_size: image size
        
    Returns:
        count: number of nodes in ROI (including center)
        indices: list of node indices in ROI
    """
    r = (roi_k - 1) // 2
    r_norm = r / (img_size - 1)  # ROI radius in normalized coords
    
    # Distance from center in both dimensions
    dist_row = np.abs(coords[:, 0] - center_coord[0])
    dist_col = np.abs(coords[:, 1] - center_coord[1])
    
    # Check if within ROI bounds
    in_roi = (dist_row <= r_norm) & (dist_col <= r_norm)
    
    return in_roi.sum(), np.where(in_roi)[0]


def visualize_64x64_config(basemap_path, img_size=64, roi_k=11, num_nodes=20, seed=42):
    """
    Comprehensive visualization of current configuration.
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Handle multi-channel basemap (take first channel or mean)
    if len(basemap.shape) == 3:
        basemap = basemap.mean(axis=-1) if basemap.shape[-1] <= 4 else basemap[..., 0]
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)  # (N, 2) in [0, 1]
    
    # Sample ROIs for each node
    rois = []
    roi_bounds_list = []
    for coord in coords:
        roi, bounds = sample_roi_numpy(basemap, coord, roi_k, img_size)
        rois.append(roi)
        roi_bounds_list.append(bounds)
    
    # Calculate coverage and overlap statistics
    coverage_pct = (roi_k / img_size) * 100
    overlap_counts = []
    for i, coord in enumerate(coords):
        count, _ = count_nodes_in_roi(coords, coord, roi_k, img_size)
        overlap_counts.append(count)
    
    avg_overlap = np.mean(overlap_counts)
    max_overlap = np.max(overlap_counts)
    
    # Create figure
    fig = plt.figure(figsize=(24, 20))
    
    # ============================================
    # Row 1: Full image with all ROI boxes
    # ============================================
    ax1 = fig.add_subplot(4, 5, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    # Plot node positions
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=50, marker='o', 
                edgecolors='white', linewidths=1.5, zorder=10, label='Nodes')
    
    # Draw all ROI boxes with transparency
    r = (roi_k - 1) // 2
    colors = plt.cm.tab20(np.linspace(0, 1, num_nodes))
    for i in range(num_nodes):
        row, col = pixel_coords[i, 0], pixel_coords[i, 1]
        rect = Rectangle((col - r, row - r), roi_k, roi_k,
                         fill=False, edgecolor=colors[i], linewidth=1.5, alpha=0.7)
        ax1.add_patch(rect)
    
    ax1.set_title(f'Full Image ({img_size}x{img_size})\nwith {num_nodes} nodes & ROIs', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Width (pixels)')
    ax1.set_ylabel('Height (pixels)')
    ax1.legend(loc='upper right')
    
    # ============================================
    # Row 1: Coverage heatmap
    # ============================================
    ax2 = fig.add_subplot(4, 5, 2)
    
    # Create coverage heatmap
    coverage_map = np.zeros((img_size, img_size))
    for coord in coords:
        row = int(round(coord[0] * (img_size - 1)))
        col = int(round(coord[1] * (img_size - 1)))
        row_start = max(0, row - r)
        row_end = min(img_size, row + r + 1)
        col_start = max(0, col - r)
        col_end = min(img_size, col + r + 1)
        coverage_map[row_start:row_end, col_start:col_end] += 1
    
    im = ax2.imshow(coverage_map, cmap='hot', interpolation='nearest')
    ax2.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='cyan', s=30, marker='o', 
                edgecolors='white', linewidths=1, zorder=10)
    plt.colorbar(im, ax=ax2, label='ROI Overlap Count')
    ax2.set_title(f'ROI Coverage Heatmap\nmax overlap: {int(coverage_map.max())} regions', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Zoomed view on a few nodes
    # ============================================
    ax3 = fig.add_subplot(4, 5, 3)
    
    # Find a dense region (highest overlap)
    dense_idx = np.argmax(overlap_counts)
    dense_coord = coords[dense_idx]
    
    # Zoom window (3x ROI size)
    zoom_size = min(roi_k * 3, img_size)
    zoom_r = zoom_size // 2
    center_row = int(round(dense_coord[0] * (img_size - 1)))
    center_col = int(round(dense_coord[1] * (img_size - 1)))
    
    row_start = max(0, center_row - zoom_r)
    row_end = min(img_size, center_row + zoom_r + 1)
    col_start = max(0, center_col - zoom_r)
    col_end = min(img_size, center_col + zoom_r + 1)
    
    zoomed = basemap[row_start:row_end, col_start:col_end]
    ax3.imshow(zoomed, cmap='gray', vmin=0, vmax=1, extent=[col_start, col_end, row_end, row_start])
    
    # Show nodes in this region
    for i, (row, col) in enumerate(pixel_coords):
        if col_start <= col <= col_end and row_start <= row <= row_end:
            ax3.scatter([col], [row], c='red', s=60, marker='o', edgecolors='white', linewidths=1.5, zorder=10)
            # Draw ROI box
            rect = Rectangle((col - r, row - r), roi_k, roi_k,
                             fill=False, edgecolor='cyan', linewidth=2, linestyle='--')
            ax3.add_patch(rect)
    
    ax3.set_title(f'Zoomed View (Node {dense_idx})\nHighest overlap: {overlap_counts[dense_idx]} nodes', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Size comparison
    # ============================================
    ax4 = fig.add_subplot(4, 5, 4)
    ax4.axis('off')
    
    sizes = [
        (img_size, img_size, 'Full Image', 'blue', 1.0),
        (roi_k, roi_k, f'ROI Window (k={roi_k})', 'red', roi_k/img_size),
    ]
    
    y_pos = 0.85
    for h, w, label, color, scale in sizes:
        rect = Rectangle((0.05, y_pos - 0.25), scale * 0.6, 0.2,
                         fill=True, facecolor=color, alpha=0.3,
                         edgecolor=color, linewidth=2)
        ax4.add_patch(rect)
        ax4.text(0.05 + scale * 0.6 + 0.02, y_pos - 0.15,
                f'{label}\n{h}x{w} px ({scale*100:.1f}%)', fontsize=10, va='center')
        y_pos -= 0.35
    
    # Add ROI visualization relative to full image
    ax4.text(0.05, 0.2, f'ROI occupies\n{coverage_pct:.1f}% of image\nwidth/height', 
             fontsize=12, fontweight='bold', color='red')
    
    ax4.set_xlim(0, 1.2)
    ax4.set_ylim(0, 1)
    ax4.set_title('Size Comparison', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Statistics
    # ============================================
    ax5 = fig.add_subplot(4, 5, 5)
    ax5.axis('off')
    
    stats_text = f"""Current Configuration
================================
Image Size:     {img_size} x {img_size}
                = {img_size**2:,} pixels

ROI Window:     {roi_k} x {roi_k}
                = {roi_k**2:,} pixels

Coverage:
  Per ROI:      {coverage_pct:.1f}% of image edge
  Area:         {100*roi_k**2/img_size**2:.1f}% of image area

Node Overlap Analysis:
  Nodes:        {num_nodes}
  Avg overlap:  {avg_overlap:.1f} nodes/ROI
  Max overlap:  {max_overlap} nodes in one ROI
  Min overlap:  {min(overlap_counts)} nodes

Basemap Stats:
  Min: {basemap.min():.3f}
  Max: {basemap.max():.3f}
  Mean: {basemap.mean():.3f}
  Std: {basemap.std():.3f}
"""
    ax5.text(0.0, 0.98, stats_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax5.set_title('Statistics', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 2: First 5 ROI patches
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(4, 5, 6 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            coord = coords[i]
            count, nearby_idx = count_nodes_in_roi(coords, coord, roi_k, img_size)
            ax.set_title(f'ROI Node {i}\ncoord=({coord[0]:.2f}, {coord[1]:.2f})\n'
                        f'{roi_k}x{roi_k} px, {count} node(s) inside',
                        fontsize=9)
            
            # Mark center
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=50, marker='+', linewidths=2)
            
            # Mark other nodes in this ROI
            for j in nearby_idx:
                if j != i:
                    # Calculate relative position in ROI
                    rel_row = (coords[j, 0] - coord[0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coord[1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=30, marker='o', 
                                  edgecolors='white', linewidths=1)
        ax.axis('off')
    
    # ============================================
    # Row 3: Next 5 ROI patches
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(4, 5, 11 + i)
        idx = i + 5
        if idx < len(rois):
            ax.imshow(rois[idx], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            coord = coords[idx]
            count, _ = count_nodes_in_roi(coords, coord, roi_k, img_size)
            ax.set_title(f'ROI Node {idx}\n{count} node(s) inside', fontsize=9)
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=50, marker='+', linewidths=2)
        ax.axis('off')
    
    # ============================================
    # Row 4: Overlap histogram and analysis
    # ============================================
    ax_hist = fig.add_subplot(4, 5, 16)
    ax_hist.hist(overlap_counts, bins=range(1, max(overlap_counts)+2), edgecolor='black', alpha=0.7)
    ax_hist.set_xlabel('Nodes per ROI')
    ax_hist.set_ylabel('Count')
    ax_hist.set_title('Node Overlap Distribution', fontsize=11, fontweight='bold')
    ax_hist.axvline(x=avg_overlap, color='red', linestyle='--', label=f'Avg: {avg_overlap:.1f}')
    ax_hist.legend()
    
    # ROI size comparison with different k values
    ax_compare = fig.add_subplot(4, 5, 17)
    k_values = [7, 11, 15, 21, 31]
    for k in k_values:
        coverage = (k / img_size) * 100
        ax_compare.bar(k, coverage, width=3, alpha=0.7, label=f'k={k}')
    ax_compare.axhline(y=coverage_pct, color='red', linestyle='--', linewidth=2)
    ax_compare.set_xlabel('ROI size (k)')
    ax_compare.set_ylabel('Coverage (%)')
    ax_compare.set_title(f'Coverage vs ROI Size\nCurrent: k={roi_k} ({coverage_pct:.1f}%)', 
                        fontsize=11, fontweight='bold')
    ax_compare.legend(loc='upper left', fontsize=8)
    
    # Show what different ROI sizes would look like
    ax_roi_compare = fig.add_subplot(4, 5, 18)
    ax_roi_compare.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    # Pick one node and show different ROI sizes
    sample_idx = 0
    row, col = pixel_coords[sample_idx]
    colors_k = ['red', 'orange', 'yellow', 'green', 'blue']
    for k, color in zip(k_values, colors_k):
        r_k = (k - 1) // 2
        rect = Rectangle((col - r_k, row - r_k), k, k,
                         fill=False, edgecolor=color, linewidth=2, label=f'k={k}')
        ax_roi_compare.add_patch(rect)
    ax_roi_compare.scatter([col], [row], c='red', s=60, marker='o', edgecolors='white', linewidths=1.5, zorder=10)
    ax_roi_compare.set_title(f'ROI Sizes Comparison\n(Node {sample_idx})', fontsize=11, fontweight='bold')
    ax_roi_compare.legend(loc='upper right', fontsize=8)
    
    # Key insights panel
    ax_insights = fig.add_subplot(4, 5, 19)
    ax_insights.axis('off')
    insights_text = f"""Key Insights
====================

Current ROI (k={roi_k}):
- Very small window
- Only {coverage_pct:.1f}% of image edge
- Captures local road detail

Node Coverage:
- Average {avg_overlap:.1f} nodes/ROI
- This is expected for {num_nodes}
  nodes in 64x64 image

Pros:
+ Fine-grained local info
+ Low computation cost

Cons:
- Limited context
- May miss road junctions
- Many ROIs needed for
  global coverage

Recommendations:
- k=21 (~33%) for more context
- k=31 (~48%) for junction info
"""
    ax_insights.text(0.0, 0.98, insights_text, transform=ax_insights.transAxes, fontsize=9,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax_insights.set_title('Insights', fontsize=11, fontweight='bold')
    
    # Show some specific ROI comparisons
    ax_specific = fig.add_subplot(4, 5, 20)
    ax_specific.axis('off')
    
    # Compute actual pixel area covered
    roi_area = roi_k * roi_k
    img_area = img_size * img_size
    area_pct = 100 * roi_area / img_area
    
    # Expected average nodes per ROI (uniform distribution)
    expected_nodes = num_nodes * area_pct / 100
    
    compare_text = f"""Area Analysis
====================

Image area: {img_area:,} px²
ROI area:   {roi_area:,} px²
Ratio:      {area_pct:.2f}%

For {num_nodes} uniform nodes:
Expected:   {expected_nodes:.2f} nodes/ROI
Actual avg: {avg_overlap:.2f} nodes/ROI

If k were larger:
  k=21: {(21/64)*100:.1f}% edge
        {21*21/img_area*100:.1f}% area
  k=31: {(31/64)*100:.1f}% edge
        {31*31/img_area*100:.1f}% area
  k=41: {(41/64)*100:.1f}% edge
        {41*41/img_area*100:.1f}% area
"""
    ax_specific.text(0.0, 0.98, compare_text, transform=ax_specific.transAxes, fontsize=9,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    ax_specific.set_title('Area Analysis', fontsize=11, fontweight='bold')
    
    plt.suptitle(f'Current ALBEF Config: img_size={img_size}, ROI k={roi_k}, {num_nodes} nodes',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'current_config_visualization.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to: {save_path}")
    
    plt.close()
    
    return save_path


def visualize_128x128_config(basemap_path, img_size=128, roi_k=43, num_nodes=20, seed=42):
    """
    Comprehensive visualization of 128x128 configuration with ROI overlap analysis.
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Handle multi-channel basemap
    if len(basemap.shape) == 3:
        basemap = basemap.mean(axis=-1) if basemap.shape[-1] <= 4 else basemap[..., 0]
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Sample ROIs
    rois = []
    for coord in coords:
        roi, _ = sample_roi_numpy(basemap, coord, roi_k, img_size)
        rois.append(roi)
    
    # Calculate coverage and overlap statistics
    coverage_pct = (roi_k / img_size) * 100
    overlap_counts = []
    for i, coord in enumerate(coords):
        count, _ = count_nodes_in_roi(coords, coord, roi_k, img_size)
        overlap_counts.append(count)
    
    avg_overlap = np.mean(overlap_counts)
    max_overlap = np.max(overlap_counts)
    
    # Create figure
    fig = plt.figure(figsize=(28, 24))
    
    # ============================================
    # Row 1: Full image with all ROI boxes
    # ============================================
    ax1 = fig.add_subplot(5, 5, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=80, marker='o', 
                edgecolors='white', linewidths=2, zorder=10, label='Nodes')
    
    r = (roi_k - 1) // 2
    colors = plt.cm.tab20(np.linspace(0, 1, num_nodes))
    for i in range(num_nodes):
        row, col = pixel_coords[i, 0], pixel_coords[i, 1]
        rect = Rectangle((col - r, row - r), roi_k, roi_k,
                         fill=False, edgecolor=colors[i], linewidth=1.5, alpha=0.8)
        ax1.add_patch(rect)
    
    ax1.set_title(f'Full Image ({img_size}x{img_size})\n{num_nodes} nodes & ROIs', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    
    # ============================================
    # Row 1: Coverage heatmap
    # ============================================
    ax2 = fig.add_subplot(5, 5, 2)
    
    coverage_map = np.zeros((img_size, img_size))
    for coord in coords:
        row = int(round(coord[0] * (img_size - 1)))
        col = int(round(coord[1] * (img_size - 1)))
        row_start = max(0, row - r)
        row_end = min(img_size, row + r + 1)
        col_start = max(0, col - r)
        col_end = min(img_size, col + r + 1)
        coverage_map[row_start:row_end, col_start:col_end] += 1
    
    im = ax2.imshow(coverage_map, cmap='hot', interpolation='nearest')
    ax2.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='cyan', s=40, marker='o', 
                edgecolors='white', linewidths=1, zorder=10)
    plt.colorbar(im, ax=ax2, label='ROI Overlap Count')
    ax2.set_title(f'ROI Coverage Heatmap\nmax overlap: {int(coverage_map.max())} regions', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Zoomed ROI overlap example
    # ============================================
    ax3 = fig.add_subplot(5, 5, 3)
    
    # Find two adjacent nodes with overlapping ROIs
    min_dist = float('inf')
    pair_idx = (0, 1)
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            dist = np.sqrt(((coords[i] - coords[j])**2).sum())
            if dist < min_dist:
                min_dist = dist
                pair_idx = (i, j)
    
    i1, i2 = pair_idx
    c1, c2 = coords[i1], coords[i2]
    center = (c1 + c2) / 2
    
    # Zoom window
    zoom_size = min(roi_k * 2, img_size)
    zoom_r = zoom_size // 2
    center_row = int(round(center[0] * (img_size - 1)))
    center_col = int(round(center[1] * (img_size - 1)))
    
    row_start = max(0, center_row - zoom_r)
    row_end = min(img_size, center_row + zoom_r + 1)
    col_start = max(0, center_col - zoom_r)
    col_end = min(img_size, center_col + zoom_r + 1)
    
    zoomed = basemap[row_start:row_end, col_start:col_end]
    ax3.imshow(zoomed, cmap='gray', vmin=0, vmax=1, extent=[col_start, col_end, row_end, row_start])
    
    # Draw ROI boxes for both nodes
    for idx, color in [(i1, 'cyan'), (i2, 'yellow')]:
        row, col = pixel_coords[idx, 0], pixel_coords[idx, 1]
        rect = Rectangle((col - r, row - r), roi_k, roi_k,
                         fill=True, facecolor=color, alpha=0.2,
                         edgecolor=color, linewidth=3)
        ax3.add_patch(rect)
        ax3.scatter([col], [row], c='red', s=100, marker='o', edgecolors='white', linewidths=2, zorder=10)
    
    # Calculate overlap area
    r1_c, r1_r = pixel_coords[i1, 1], pixel_coords[i1, 0]
    r2_c, r2_r = pixel_coords[i2, 1], pixel_coords[i2, 0]
    overlap_w = max(0, roi_k - abs(r1_c - r2_c))
    overlap_h = max(0, roi_k - abs(r1_r - r2_r))
    overlap_area = overlap_w * overlap_h
    overlap_pct = 100 * overlap_area / (roi_k * roi_k)
    
    ax3.set_title(f'Adjacent Nodes {i1} & {i2}\nROI Overlap: {overlap_pct:.1f}%', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Statistics panel
    # ============================================
    ax4 = fig.add_subplot(5, 5, 4)
    ax4.axis('off')
    
    stats_text = f"""Configuration (128x128)
================================
Image Size:     {img_size} x {img_size}
                = {img_size**2:,} pixels

ROI Window:     {roi_k} x {roi_k}
                = {roi_k**2:,} pixels

Coverage:
  Per ROI:      {coverage_pct:.1f}% of edge
  Area:         {100*roi_k**2/img_size**2:.1f}% of image

Node Overlap Analysis:
  Nodes:        {num_nodes}
  Avg neighbors: {avg_overlap:.1f} nodes/ROI
  Max neighbors: {max_overlap} nodes in one ROI

Basemap Stats:
  Min: {basemap.min():.3f}
  Max: {basemap.max():.3f}
  Mean: {basemap.mean():.3f}
"""
    ax4.text(0.0, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.set_title('Statistics', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Size comparison
    # ============================================
    ax5 = fig.add_subplot(5, 5, 5)
    ax5.axis('off')
    
    comparison_text = f"""Size Comparison
================================

Old Config (64x64, k=11):
  ROI coverage: 17.2% edge
  ROI area:     2.95% image
  Avg neighbors: ~1.3

New Config (128x128, k=43):
  ROI coverage: {coverage_pct:.1f}% edge
  ROI area:     {100*roi_k**2/img_size**2:.1f}% image
  Avg neighbors: {avg_overlap:.1f}

Improvement:
  Resolution:   4x more pixels
  ROI context:  ~4x larger area
  Road clarity: Much better!
"""
    ax5.text(0.0, 0.98, comparison_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax5.set_title('Old vs New', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 2-3: ROI patches for all 20 nodes
    # ============================================
    for i in range(10):
        ax = fig.add_subplot(5, 5, 6 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[i]
            ax.set_title(f'Node {i}: {count} neighbor(s)\n{roi_k}x{roi_k} px', fontsize=9)
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=60, marker='+', linewidths=2)
            
            # Mark other nodes in ROI
            _, nearby_idx = count_nodes_in_roi(coords, coords[i], roi_k, img_size)
            for j in nearby_idx:
                if j != i:
                    rel_row = (coords[j, 0] - coords[i, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[i, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1)
        ax.axis('off')
    
    for i in range(10):
        ax = fig.add_subplot(5, 5, 16 + i)
        idx = i + 10
        if idx < len(rois):
            ax.imshow(rois[idx], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[idx]
            ax.set_title(f'Node {idx}: {count} neighbor(s)', fontsize=9)
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=60, marker='+', linewidths=2)
            
            _, nearby_idx = count_nodes_in_roi(coords, coords[idx], roi_k, img_size)
            for j in nearby_idx:
                if j != idx:
                    rel_row = (coords[j, 0] - coords[idx, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[idx, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1)
        ax.axis('off')
    
    plt.suptitle(f'New Config: img_size={img_size}, ROI k={roi_k} ({coverage_pct:.1f}% coverage), {num_nodes} nodes',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'new_config_128x128_visualization.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to: {save_path}")
    
    plt.close()
    return save_path


def visualize_256x256_config(basemap_path, img_size=256, roi_k=87, num_nodes=20, seed=42):
    """
    Comprehensive visualization of 256x256 configuration with ROI overlap analysis.
    Maintains similar coverage ratio as 128x128 config (roi_k=43 -> 33.6% coverage).
    256x256 with roi_k=87 gives 34.0% coverage.
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Handle multi-channel basemap
    if len(basemap.shape) == 3:
        basemap = basemap.mean(axis=-1) if basemap.shape[-1] <= 4 else basemap[..., 0]
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Sample ROIs
    rois = []
    for coord in coords:
        roi, _ = sample_roi_numpy(basemap, coord, roi_k, img_size)
        rois.append(roi)
    
    # Calculate coverage and overlap statistics
    coverage_pct = (roi_k / img_size) * 100
    overlap_counts = []
    for i, coord in enumerate(coords):
        count, _ = count_nodes_in_roi(coords, coord, roi_k, img_size)
        overlap_counts.append(count)
    
    avg_overlap = np.mean(overlap_counts)
    max_overlap = np.max(overlap_counts)
    
    # Create figure
    fig = plt.figure(figsize=(32, 28))
    
    # ============================================
    # Row 1: Full image with all ROI boxes
    # ============================================
    ax1 = fig.add_subplot(5, 5, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=80, marker='o', 
                edgecolors='white', linewidths=2, zorder=10, label='Nodes')
    
    r = (roi_k - 1) // 2
    colors = plt.cm.tab20(np.linspace(0, 1, num_nodes))
    for i in range(num_nodes):
        row, col = pixel_coords[i, 0], pixel_coords[i, 1]
        rect = Rectangle((col - r, row - r), roi_k, roi_k,
                         fill=False, edgecolor=colors[i], linewidth=1.5, alpha=0.8)
        ax1.add_patch(rect)
    
    ax1.set_title(f'Full Image ({img_size}x{img_size})\n{num_nodes} nodes & ROIs', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    
    # ============================================
    # Row 1: Coverage heatmap
    # ============================================
    ax2 = fig.add_subplot(5, 5, 2)
    
    coverage_map = np.zeros((img_size, img_size))
    for coord in coords:
        row = int(round(coord[0] * (img_size - 1)))
        col = int(round(coord[1] * (img_size - 1)))
        row_start = max(0, row - r)
        row_end = min(img_size, row + r + 1)
        col_start = max(0, col - r)
        col_end = min(img_size, col + r + 1)
        coverage_map[row_start:row_end, col_start:col_end] += 1
    
    im = ax2.imshow(coverage_map, cmap='hot', interpolation='nearest')
    ax2.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='cyan', s=40, marker='o', 
                edgecolors='white', linewidths=1, zorder=10)
    plt.colorbar(im, ax=ax2, label='ROI Overlap Count')
    ax2.set_title(f'ROI Coverage Heatmap\nmax overlap: {int(coverage_map.max())} regions', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Zoomed ROI overlap example
    # ============================================
    ax3 = fig.add_subplot(5, 5, 3)
    
    # Find two adjacent nodes with overlapping ROIs
    min_dist = float('inf')
    pair_idx = (0, 1)
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            dist = np.sqrt(((coords[i] - coords[j])**2).sum())
            if dist < min_dist:
                min_dist = dist
                pair_idx = (i, j)
    
    i1, i2 = pair_idx
    c1, c2 = coords[i1], coords[i2]
    center = (c1 + c2) / 2
    
    # Zoom window
    zoom_size = min(roi_k * 2, img_size)
    zoom_r = zoom_size // 2
    center_row = int(round(center[0] * (img_size - 1)))
    center_col = int(round(center[1] * (img_size - 1)))
    
    row_start = max(0, center_row - zoom_r)
    row_end = min(img_size, center_row + zoom_r + 1)
    col_start = max(0, center_col - zoom_r)
    col_end = min(img_size, center_col + zoom_r + 1)
    
    zoomed = basemap[row_start:row_end, col_start:col_end]
    ax3.imshow(zoomed, cmap='gray', vmin=0, vmax=1, extent=[col_start, col_end, row_end, row_start])
    
    # Draw ROI boxes for both nodes
    for idx, color in [(i1, 'cyan'), (i2, 'yellow')]:
        row, col = pixel_coords[idx, 0], pixel_coords[idx, 1]
        rect = Rectangle((col - r, row - r), roi_k, roi_k,
                         fill=True, facecolor=color, alpha=0.2,
                         edgecolor=color, linewidth=3)
        ax3.add_patch(rect)
        ax3.scatter([col], [row], c='red', s=100, marker='o', edgecolors='white', linewidths=2, zorder=10)
    
    # Calculate overlap area
    r1_c, r1_r = pixel_coords[i1, 1], pixel_coords[i1, 0]
    r2_c, r2_r = pixel_coords[i2, 1], pixel_coords[i2, 0]
    overlap_w = max(0, roi_k - abs(r1_c - r2_c))
    overlap_h = max(0, roi_k - abs(r1_r - r2_r))
    overlap_area = overlap_w * overlap_h
    overlap_pct = 100 * overlap_area / (roi_k * roi_k)
    
    ax3.set_title(f'Adjacent Nodes {i1} & {i2}\nROI Overlap: {overlap_pct:.1f}%', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Statistics panel
    # ============================================
    ax4 = fig.add_subplot(5, 5, 4)
    ax4.axis('off')
    
    stats_text = f"""Configuration (256x256)
================================
Image Size:     {img_size} x {img_size}
                = {img_size**2:,} pixels

ROI Window:     {roi_k} x {roi_k}
                = {roi_k**2:,} pixels

Coverage:
  Per ROI:      {coverage_pct:.1f}% of edge
  Area:         {100*roi_k**2/img_size**2:.1f}% of image

Node Overlap Analysis:
  Nodes:        {num_nodes}
  Avg neighbors: {avg_overlap:.1f} nodes/ROI
  Max neighbors: {max_overlap} nodes in one ROI

Basemap Stats:
  Min: {basemap.min():.3f}
  Max: {basemap.max():.3f}
  Mean: {basemap.mean():.3f}
"""
    ax4.text(0.0, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.set_title('Statistics', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Size comparison across configs
    # ============================================
    ax5 = fig.add_subplot(5, 5, 5)
    ax5.axis('off')
    
    comparison_text = f"""Config Comparison
================================

64x64, k=11:
  ROI coverage: 17.2% edge
  ROI area:     2.95% image
  ROI pixels:   121 px

128x128, k=43:
  ROI coverage: 33.6% edge
  ROI area:     11.3% image
  ROI pixels:   1,849 px

256x256, k=87 (current):
  ROI coverage: {coverage_pct:.1f}% edge
  ROI area:     {100*roi_k**2/img_size**2:.1f}% image
  ROI pixels:   {roi_k**2:,} px

Improvements:
  vs 64x64:  {img_size**2/(64**2):.0f}x resolution
  vs 128x128: {img_size**2/(128**2):.0f}x resolution
  Road detail: Much better!
"""
    ax5.text(0.0, 0.98, comparison_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax5.set_title('Config Comparison', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 2-3: ROI patches for all 20 nodes
    # ============================================
    for i in range(10):
        ax = fig.add_subplot(5, 5, 6 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[i]
            ax.set_title(f'Node {i}: {count} neighbor(s)\n{roi_k}x{roi_k} px', fontsize=9)
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=60, marker='+', linewidths=2)
            
            # Mark other nodes in ROI
            _, nearby_idx = count_nodes_in_roi(coords, coords[i], roi_k, img_size)
            for j in nearby_idx:
                if j != i:
                    rel_row = (coords[j, 0] - coords[i, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[i, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1)
        ax.axis('off')
    
    for i in range(10):
        ax = fig.add_subplot(5, 5, 16 + i)
        idx = i + 10
        if idx < len(rois):
            ax.imshow(rois[idx], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[idx]
            ax.set_title(f'Node {idx}: {count} neighbor(s)', fontsize=9)
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=60, marker='+', linewidths=2)
            
            _, nearby_idx = count_nodes_in_roi(coords, coords[idx], roi_k, img_size)
            for j in nearby_idx:
                if j != idx:
                    rel_row = (coords[j, 0] - coords[idx, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[idx, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1)
        ax.axis('off')
    
    plt.suptitle(f'256x256 Config: img_size={img_size}, ROI k={roi_k} ({coverage_pct:.1f}% coverage), {num_nodes} nodes',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'new_config_256x256_visualization.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to: {save_path}")
    
    plt.close()
    return save_path


def visualize_128x128_config_with_patches(basemap_path, img_size=128, roi_k=64, patch_size=16, num_nodes=20, seed=42):
    """
    Comprehensive visualization of 128x128 configuration:
    - Sample 64x64 ROI from 128x128 image
    - Each ROI consists of 4 patches of 16x16 (2x2 grid)
    - Shows ROI coverage and image clarity
    """
    np.random.seed(seed)
    
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Handle multi-channel basemap
    if len(basemap.shape) == 3:
        basemap = basemap.mean(axis=-1) if basemap.shape[-1] <= 4 else basemap[..., 0]
    
    # Generate random node coordinates
    coords = np.random.rand(num_nodes, 2)
    
    # Sample ROIs (64x64 from original image)
    rois = []
    rois_with_patches = []  # ROIs with patch grid overlay
    for coord in coords:
        roi, _ = sample_roi_numpy(basemap, coord, roi_k, img_size)
        rois.append(roi)
        
        # Create a copy with patch grid overlay for visualization
        roi_with_grid = roi.copy()
        rois_with_patches.append(roi_with_grid)
    
    # Calculate coverage and overlap statistics
    coverage_pct = (roi_k / img_size) * 100
    overlap_counts = []
    for i, coord in enumerate(coords):
        count, _ = count_nodes_in_roi(coords, coord, roi_k, img_size)
        overlap_counts.append(count)
    
    avg_overlap = np.mean(overlap_counts)
    max_overlap = np.max(overlap_counts)
    
    # Create figure
    fig = plt.figure(figsize=(28, 24))
    
    # ============================================
    # Row 1: Full image with all ROI boxes
    # ============================================
    ax1 = fig.add_subplot(5, 5, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    pixel_coords = coords * (img_size - 1)
    ax1.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='red', s=80, marker='o', 
                edgecolors='white', linewidths=2, zorder=10, label='Nodes')
    
    r = (roi_k - 1) // 2
    colors = plt.cm.tab20(np.linspace(0, 1, num_nodes))
    for i in range(num_nodes):
        row, col = pixel_coords[i, 0], pixel_coords[i, 1]
        rect = Rectangle((col - r, row - r), roi_k, roi_k,
                         fill=False, edgecolor=colors[i], linewidth=1.5, alpha=0.8)
        ax1.add_patch(rect)
    
    ax1.set_title(f'Full Image ({img_size}x{img_size})\n{num_nodes} nodes & ROIs', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    
    # ============================================
    # Row 1: Coverage heatmap
    # ============================================
    ax2 = fig.add_subplot(5, 5, 2)
    
    coverage_map = np.zeros((img_size, img_size))
    for coord in coords:
        row = int(round(coord[0] * (img_size - 1)))
        col = int(round(coord[1] * (img_size - 1)))
        row_start = max(0, row - r)
        row_end = min(img_size, row + r + 1)
        col_start = max(0, col - r)
        col_end = min(img_size, col + r + 1)
        coverage_map[row_start:row_end, col_start:col_end] += 1
    
    im = ax2.imshow(coverage_map, cmap='hot', interpolation='nearest')
    ax2.scatter(pixel_coords[:, 1], pixel_coords[:, 0], c='cyan', s=40, marker='o', 
                edgecolors='white', linewidths=1, zorder=10)
    plt.colorbar(im, ax=ax2, label='ROI Overlap Count')
    ax2.set_title(f'ROI Coverage Heatmap\nmax overlap: {int(coverage_map.max())} regions', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Zoomed view
    # ============================================
    ax3 = fig.add_subplot(5, 5, 3)
    
    # Pick a sample node
    sample_idx = 0
    sample_coord = coords[sample_idx]
    
    # Zoom window (2x ROI size)
    zoom_size = min(roi_k * 2, img_size)
    zoom_r = zoom_size // 2
    center_row = int(round(sample_coord[0] * (img_size - 1)))
    center_col = int(round(sample_coord[1] * (img_size - 1)))
    
    row_start = max(0, center_row - zoom_r)
    row_end = min(img_size, center_row + zoom_r + 1)
    col_start = max(0, center_col - zoom_r)
    col_end = min(img_size, center_col + zoom_r + 1)
    
    zoomed = basemap[row_start:row_end, col_start:col_end]
    ax3.imshow(zoomed, cmap='gray', vmin=0, vmax=1, extent=[col_start, col_end, row_end, row_start])
    
    # Show ROI box
    row, col = pixel_coords[sample_idx]
    rect = Rectangle((col - r, row - r), roi_k, roi_k,
                     fill=False, edgecolor='cyan', linewidth=2, linestyle='--')
    ax3.add_patch(rect)
    ax3.scatter([col], [row], c='red', s=80, marker='o', edgecolors='white', linewidths=2, zorder=10)
    
    ax3.set_title(f'Zoomed View (Node {sample_idx})\nROI window highlighted', 
                  fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Statistics
    # ============================================
    ax4 = fig.add_subplot(5, 5, 4)
    ax4.axis('off')
    
    patches_per_side = roi_k // patch_size
    num_patches = patches_per_side * patches_per_side
    
    stats_text = f"""Configuration (128x128)
================================
Image Size:     {img_size} x {img_size}
                = {img_size**2:,} pixels

ROI Size:       {roi_k} x {roi_k}
                = {roi_k**2:,} pixels

Patch Config:
  Patch size:   {patch_size} x {patch_size}
  Patches/ROI:  {patches_per_side} x {patches_per_side} = {num_patches}
  Total pixels: {patch_size**2} px/patch

Coverage:
  Per ROI:      {coverage_pct:.1f}% of edge
  Area:         {100*roi_k**2/img_size**2:.1f}% of image

Node Overlap:
  Nodes:        {num_nodes}
  Avg overlap:  {avg_overlap:.1f} nodes/ROI
  Max overlap:  {max_overlap} nodes

Basemap Stats:
  Min: {basemap.min():.3f}
  Max: {basemap.max():.3f}
  Mean: {basemap.mean():.3f}
"""
    ax4.text(0.0, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.set_title('Statistics', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 1: Size comparison
    # ============================================
    ax5 = fig.add_subplot(5, 5, 5)
    ax5.axis('off')
    
    comparison_text = f"""ROI Patch Structure
================================

Image Resolution:
  {img_size}x{img_size} pixels
  High clarity!

ROI Configuration:
  {roi_k}x{roi_k} pixels
  ({coverage_pct:.1f}% of image edge)

Patch Breakdown:
  {patches_per_side}x{patches_per_side} grid
  Each: {patch_size}x{patch_size} pixels
  Total: {num_patches} patches/ROI

Advantages:
  + Clear road details
  + Efficient processing
  + Good local context
  + Patch-based tokens
"""
    ax5.text(0.0, 0.98, comparison_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax5.set_title('Downsampling Info', fontsize=12, fontweight='bold')
    
    # ============================================
    # Row 2: Original ROI patches (first 5)
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(5, 5, 6 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[i]
            ax.set_title(f'ROI {i} (Original)\n{roi_k}x{roi_k}px, {count} nodes', fontsize=9)
            
            # Mark center node
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=50, marker='+', linewidths=2, zorder=10)
            
            # Mark other nodes in this ROI
            _, nearby_idx = count_nodes_in_roi(coords, coords[i], roi_k, img_size)
            for j in nearby_idx:
                if j != i:
                    # Calculate relative position in ROI
                    rel_row = (coords[j, 0] - coords[i, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[i, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1, zorder=9)
        ax.axis('off')
    
    # ============================================
    # Row 3: ROI with patch grid overlay (first 5)
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(5, 5, 11 + i)
        if i < len(rois):
            ax.imshow(rois[i], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[i]
            ax.set_title(f'ROI {i} (With Patches)\n{patches_per_side}x{patches_per_side} patches', fontsize=9)
            
            # Draw patch grid
            for px in range(patches_per_side + 1):
                pos = px * patch_size
                ax.axhline(y=pos - 0.5, color='yellow', linewidth=1.5, alpha=0.7)
                ax.axvline(x=pos - 0.5, color='yellow', linewidth=1.5, alpha=0.7)
            
            # Mark center node
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=50, marker='+', linewidths=2, zorder=10)
            
            # Mark other nodes
            _, nearby_idx = count_nodes_in_roi(coords, coords[i], roi_k, img_size)
            for j in nearby_idx:
                if j != i:
                    rel_row = (coords[j, 0] - coords[i, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[i, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1, zorder=9)
        ax.axis('off')
    
    # ============================================
    # Row 4: More ROIs with original view (5-9)
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(5, 5, 16 + i)
        idx = i + 5
        if idx < len(rois):
            ax.imshow(rois[idx], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            count = overlap_counts[idx]
            ax.set_title(f'ROI {idx} (Original)\n{roi_k}x{roi_k}px, {count} nodes', fontsize=9)
            
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=50, marker='+', linewidths=2, zorder=10)
            
            _, nearby_idx = count_nodes_in_roi(coords, coords[idx], roi_k, img_size)
            for j in nearby_idx:
                if j != idx:
                    rel_row = (coords[j, 0] - coords[idx, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[idx, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1, zorder=9)
        ax.axis('off')
    
    # ============================================
    # Row 5: More ROIs with patch grid (5-9)
    # ============================================
    for i in range(5):
        ax = fig.add_subplot(5, 5, 21 + i)
        idx = i + 5
        if idx < len(rois):
            ax.imshow(rois[idx], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(f'ROI {idx} (With Patches)\n{patches_per_side}x{patches_per_side} patches', fontsize=9)
            
            # Draw patch grid
            for px in range(patches_per_side + 1):
                pos = px * patch_size
                ax.axhline(y=pos - 0.5, color='yellow', linewidth=1.5, alpha=0.7)
                ax.axvline(x=pos - 0.5, color='yellow', linewidth=1.5, alpha=0.7)
            
            center = (roi_k - 1) // 2
            ax.scatter([center], [center], c='red', s=50, marker='+', linewidths=2, zorder=10)
            
            _, nearby_idx = count_nodes_in_roi(coords, coords[idx], roi_k, img_size)
            for j in nearby_idx:
                if j != idx:
                    rel_row = (coords[j, 0] - coords[idx, 0]) * (img_size - 1) + center
                    rel_col = (coords[j, 1] - coords[idx, 1]) * (img_size - 1) + center
                    if 0 <= rel_row < roi_k and 0 <= rel_col < roi_k:
                        ax.scatter([rel_col], [rel_row], c='cyan', s=40, marker='o', 
                                  edgecolors='white', linewidths=1, zorder=9)
        ax.axis('off')
    
    plt.suptitle(f'128x128 Config: ROI {roi_k}x{roi_k} with {patches_per_side}x{patches_per_side} Patches ({patch_size}x{patch_size} each)',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, 'config_128x128_roi64_patches16.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to: {save_path}")
    
    plt.close()
    return save_path


def visualize_14x14_patch_division(basemap_path, img_size=224, patch_size=16, num_patches_per_side=14):
    """
    Visualize how a large image is divided into 14x14 = 196 patches.
    This is the standard ViT configuration (224x224 image -> 14x14 patches of 16x16).
    
    Args:
        basemap_path: path to basemap image
        img_size: image size (default 224 for standard ViT)
        patch_size: size of each patch (default 16)
        num_patches_per_side: number of patches per side (default 14)
    """
    # Load basemap at target resolution
    basemap = load_basemap(basemap_path, img_size)
    
    # Handle multi-channel basemap
    if len(basemap.shape) == 3:
        basemap = basemap.mean(axis=-1) if basemap.shape[-1] <= 4 else basemap[..., 0]
    
    # Calculate actual values
    actual_patch_size = img_size // num_patches_per_side
    total_patches = num_patches_per_side * num_patches_per_side
    
    # Create figure
    fig = plt.figure(figsize=(24, 16))
    
    # ============================================
    # Panel 1: Original image
    # ============================================
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    ax1.set_title(f'Original Image\n{img_size}x{img_size} pixels', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Width (pixels)')
    ax1.set_ylabel('Height (pixels)')
    
    # ============================================
    # Panel 2: Image with patch grid overlay
    # ============================================
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    # Draw patch grid
    for i in range(num_patches_per_side + 1):
        pos = i * actual_patch_size
        ax2.axhline(y=pos - 0.5, color='red', linewidth=1.5, alpha=0.8)
        ax2.axvline(x=pos - 0.5, color='red', linewidth=1.5, alpha=0.8)
    
    ax2.set_title(f'Patch Division\n{num_patches_per_side}x{num_patches_per_side} = {total_patches} patches', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Width (pixels)')
    ax2.set_ylabel('Height (pixels)')
    
    # ============================================
    # Panel 3: Numbered patches (first few rows)
    # ============================================
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(basemap, cmap='gray', vmin=0, vmax=1)
    
    # Draw patch grid and number each patch
    for i in range(num_patches_per_side + 1):
        pos = i * actual_patch_size
        ax3.axhline(y=pos - 0.5, color='yellow', linewidth=1.0, alpha=0.7)
        ax3.axvline(x=pos - 0.5, color='yellow', linewidth=1.0, alpha=0.7)
    
    # Add patch numbers (show only first 4x4 to avoid clutter)
    show_rows = min(4, num_patches_per_side)
    show_cols = min(4, num_patches_per_side)
    for row in range(show_rows):
        for col in range(show_cols):
            patch_idx = row * num_patches_per_side + col
            center_y = row * actual_patch_size + actual_patch_size // 2
            center_x = col * actual_patch_size + actual_patch_size // 2
            ax3.text(center_x, center_y, str(patch_idx), 
                    color='red', fontsize=8, fontweight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    # Add "..." to indicate more patches
    if num_patches_per_side > 4:
        ax3.text(img_size * 0.7, img_size * 0.7, '...', 
                color='red', fontsize=16, fontweight='bold',
                ha='center', va='center')
    
    ax3.set_title(f'Patch Indices\n(showing first {show_rows}x{show_cols})', 
                  fontsize=12, fontweight='bold')
    ax3.set_xlabel('Width (pixels)')
    ax3.set_ylabel('Height (pixels)')
    
    # ============================================
    # Panel 4: Sample individual patches
    # ============================================
    ax4 = fig.add_subplot(2, 3, 4)
    
    # Create a grid showing sample patches
    sample_positions = [
        (0, 0, 'Top-left'),
        (0, num_patches_per_side-1, 'Top-right'),
        (num_patches_per_side//2, num_patches_per_side//2, 'Center'),
        (num_patches_per_side-1, 0, 'Bottom-left'),
        (num_patches_per_side-1, num_patches_per_side-1, 'Bottom-right'),
    ]
    
    # Create a composite image showing these patches
    composite_size = actual_patch_size * 2  # 2x spacing for visualization
    composite = np.ones((composite_size * 2 + actual_patch_size, composite_size * 3 + actual_patch_size * 2)) * 0.5
    
    # Extract and place patches
    patch_positions_in_composite = [
        (0, 0),  # Top-left
        (0, composite_size + actual_patch_size),  # Top-right  
        (composite_size, composite_size // 2 + actual_patch_size // 2),  # Center
        (composite_size + actual_patch_size, 0),  # Bottom-left
        (composite_size + actual_patch_size, composite_size + actual_patch_size),  # Bottom-right
    ]
    
    # Show as subplot grid instead
    ax4.axis('off')
    
    # Create small subplots for sample patches
    for idx, (row, col, label) in enumerate(sample_positions[:5]):
        # Extract patch
        row_start = row * actual_patch_size
        row_end = row_start + actual_patch_size
        col_start = col * actual_patch_size
        col_end = col_start + actual_patch_size
        patch = basemap[row_start:row_end, col_start:col_end]
        
        # Create small inset axes
        inset_size = 0.15
        inset_x = 0.05 + (idx % 3) * 0.32
        inset_y = 0.55 - (idx // 3) * 0.5
        inset_ax = ax4.inset_axes([inset_x, inset_y, inset_size, inset_size * 1.5])
        inset_ax.imshow(patch, cmap='gray', vmin=0, vmax=1)
        inset_ax.set_title(f'{label}\n[{row},{col}]', fontsize=7)
        inset_ax.axis('off')
    
    ax4.set_title('Sample Patches', fontsize=12, fontweight='bold')
    
    # ============================================
    # Panel 5: Statistics and explanation
    # ============================================
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.axis('off')
    
    stats_text = f"""Patch Division Configuration
================================

Image Size:
  {img_size} x {img_size} pixels
  = {img_size**2:,} total pixels

Patch Grid:
  {num_patches_per_side} x {num_patches_per_side} patches
  = {total_patches} patches total

Each Patch:
  {actual_patch_size} x {actual_patch_size} pixels
  = {actual_patch_size**2} pixels/patch

Coverage:
  Each patch covers {100/num_patches_per_side:.2f}% of edge
  Each patch covers {100/total_patches:.3f}% of area

This is the standard ViT configuration:
  - 224x224 image
  - 14x14 patch grid
  - 16x16 pixels per patch
  - 196 patch tokens

Patch indices (flattened):
  Row 0: 0, 1, 2, ..., {num_patches_per_side-1}
  Row 1: {num_patches_per_side}, {num_patches_per_side+1}, ..., {2*num_patches_per_side-1}
  ...
  Row {num_patches_per_side-1}: {(num_patches_per_side-1)*num_patches_per_side}, ..., {total_patches-1}
"""
    ax5.text(0.0, 0.98, stats_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax5.set_title('Configuration Details', fontsize=12, fontweight='bold')
    
    # ============================================
    # Panel 6: Visual patch map
    # ============================================
    ax6 = fig.add_subplot(2, 3, 6)
    
    # Create a colorful patch map
    patch_map = np.zeros((img_size, img_size, 3))
    colors = plt.cm.viridis(np.linspace(0, 1, total_patches))
    
    for row in range(num_patches_per_side):
        for col in range(num_patches_per_side):
            patch_idx = row * num_patches_per_side + col
            row_start = row * actual_patch_size
            row_end = row_start + actual_patch_size
            col_start = col * actual_patch_size
            col_end = col_start + actual_patch_size
            patch_map[row_start:row_end, col_start:col_end, :3] = colors[patch_idx][:3]
    
    ax6.imshow(patch_map)
    
    # Draw grid lines
    for i in range(num_patches_per_side + 1):
        pos = i * actual_patch_size
        ax6.axhline(y=pos - 0.5, color='white', linewidth=0.5, alpha=0.5)
        ax6.axvline(x=pos - 0.5, color='white', linewidth=0.5, alpha=0.5)
    
    ax6.set_title(f'Patch Index Map\n(color = patch index)', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Width (pixels)')
    ax6.set_ylabel('Height (pixels)')
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0, vmax=total_patches-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax6, label='Patch Index')
    
    plt.suptitle(f'Image Divided into {num_patches_per_side}x{num_patches_per_side} = {total_patches} Patches\n'
                 f'(Image: {img_size}x{img_size}, Patch: {actual_patch_size}x{actual_patch_size})',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(output_dir, f'patch_division_{num_patches_per_side}x{num_patches_per_side}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved visualization to: {save_path}")
    
    plt.close()
    
    # Print summary
    print(f"\n" + "="*60)
    print(f"Patch Division Summary ({num_patches_per_side}x{num_patches_per_side})")
    print("="*60)
    print(f"  Image size:           {img_size}x{img_size} pixels")
    print(f"  Patch grid:           {num_patches_per_side}x{num_patches_per_side}")
    print(f"  Total patches:        {total_patches}")
    print(f"  Patch size:           {actual_patch_size}x{actual_patch_size} pixels")
    print(f"  Pixels per patch:     {actual_patch_size**2}")
    print(f"\nPatch index layout:")
    print(f"  [0]   [1]   [2]   ... [{num_patches_per_side-1}]")
    print(f"  [{num_patches_per_side}]  [{num_patches_per_side+1}]  [{num_patches_per_side+2}]  ... [{2*num_patches_per_side-1}]")
    print(f"  ...")
    print(f"  [{(num_patches_per_side-1)*num_patches_per_side}] [{(num_patches_per_side-1)*num_patches_per_side+1}] ... [{total_patches-1}]")
    
    return save_path


def main():
    # Find a sample basemap
    dataset_root = '../../../MMDataset/Gen_dataset_V1/Gen_dataset'
    
    # Try to find a basemap file
    basemap_path = None
    
    if os.path.exists(dataset_root):
        import glob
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
    
    # 128x128 configuration: 64x64 ROI with 4 patches of 16x16
    img_size = 128
    roi_k = 64  # Sample 64x64 ROI from original image
    patch_size = 16  # Each patch is 16x16
    num_nodes = 20
    
    save_path = visualize_128x128_config_with_patches(
        basemap_path=basemap_path,
        img_size=img_size,
        roi_k=roi_k,
        patch_size=patch_size,
        num_nodes=num_nodes,
        seed=42
    )
    
    patches_per_side = roi_k // patch_size
    num_patches = patches_per_side * patches_per_side
    
    print(f"\n" + "="*60)
    print("128x128 Configuration Summary:")
    print("="*60)
    print(f"  Image size:           {img_size}x{img_size} pixels")
    print(f"  ROI size:             {roi_k}x{roi_k} pixels")
    print(f"  Patch size:           {patch_size}x{patch_size} pixels")
    print(f"  Patches per ROI:      {patches_per_side}x{patches_per_side} = {num_patches} patches")
    print(f"  ROI coverage:         {(roi_k/img_size)*100:.1f}% of edge")
    print(f"  ROI area:             {(roi_k*roi_k)/(img_size*img_size)*100:.2f}% of image")
    print(f"  Num nodes:            {num_nodes}")
    print(f"\nVisualization saved to: {save_path}")
    
    print(f"\n" + "="*60)
    print("Patch Configuration:")
    print("="*60)
    print(f"  Each ROI:             {roi_k}x{roi_k} = {roi_k*roi_k:,} pixels")
    print(f"  Divided into:         {patches_per_side}x{patches_per_side} patches")
    print(f"  Each patch:           {patch_size}x{patch_size} = {patch_size**2} pixels")
    print(f"  Total tokens/ROI:     {num_patches} patch tokens")
    print(f"  ")
    print(f"  Coverage per node:    {(roi_k/img_size)*100:.1f}% of image edge")
    print(f"  Image clarity:        HIGH (128x128 resolution)")
    
    # Also visualize 14x14 patch division
    print("\n" + "="*60)
    print("Visualizing 14x14 Patch Division...")
    print("="*60)
    
    # Standard ViT config: 224x224 -> 14x14 patches of 16x16
    visualize_14x14_patch_division(
        basemap_path=basemap_path,
        img_size=224,
        patch_size=16,
        num_patches_per_side=14
    )


if __name__ == '__main__':
    main()
