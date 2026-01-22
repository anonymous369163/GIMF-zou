#!/usr/bin/env python
"""
Visualization script to verify multimodal augmentation correctness.
Shows how node coordinates and basemap transform together under 8 geometric transformations.
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from MOTSProblemDef import (
    apply_transform_to_coords,
    apply_transform_to_basemap,
)


# Transform names for display
TRANSFORM_NAMES = {
    0: "Original (x, y)",
    1: "H-Flip (1-x, y)",
    2: "V-Flip (x, 1-y)",
    3: "180° Rot (1-x, 1-y)",
    4: "Transpose (y, x)",
    5: "90° CCW (1-y, x)",
    6: "90° CW (y, 1-x)",
    7: "Trans+180° (1-y, 1-x)",
}


def load_sample_data(dataset_root, region='hangzhou', num_nodes=10):
    """Load a sample problem and basemap from the dataset."""
    
    # Region mapping
    REGION_MAPPING = {
        'hangzhou': '30.256330_120.159448',
        'shanghai': '31.240186_121.496062',
        'chongqing': '29.558731_106.522964',
        'chengdu': '30.657398_104.065859',
    }
    
    region_coord = REGION_MAPPING.get(region, region)
    region_path = os.path.join(dataset_root, region_coord)
    
    if not os.path.exists(region_path):
        raise FileNotFoundError(f"Region path not found: {region_path}")
    
    # Find a subfolder with data
    import glob
    subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*')))
    if not subfolders:
        raise FileNotFoundError(f"No subfolders found in {region_path}")
    
    subfolder = subfolders[0]
    print(f"Using subfolder: {subfolder}")
    
    # Load NPZ file
    npz_files = glob.glob(os.path.join(subfolder, 'distance_dataset_train_*.npz'))
    if not npz_files:
        raise FileNotFoundError(f"No NPZ files found in {subfolder}")
    
    npz_path = npz_files[0]
    print(f"Loading NPZ: {npz_path}")
    
    data = np.load(npz_path, allow_pickle=True)
    coords = data['matched_node_norm'][0][:num_nodes]  # First instance, first num_nodes nodes
    
    # Load basemap
    basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
    if not basemap_files:
        basemap_files = glob.glob(os.path.join(subfolder, '*.tif'))
    
    if basemap_files:
        basemap_path = basemap_files[0]
        print(f"Loading basemap: {basemap_path}")
        basemap = np.array(Image.open(basemap_path), dtype=np.float32)
        # Resize to 256x256 for visualization
        basemap_pil = Image.fromarray(basemap, mode='F')
        basemap_pil = basemap_pil.resize((256, 256), Image.Resampling.BOX)
        basemap = np.array(basemap_pil, dtype=np.float32)
    else:
        print("No basemap found, using synthetic basemap")
        basemap = create_synthetic_basemap(256)
    
    return coords, basemap


def create_synthetic_data(num_nodes=8, img_size=256):
    """Create synthetic data for testing."""
    # Create random node coordinates
    np.random.seed(42)
    coords = np.random.rand(num_nodes, 2)
    
    # Create a synthetic basemap with some features
    basemap = create_synthetic_basemap(img_size)
    
    return coords, basemap


def create_synthetic_basemap(img_size=256):
    """Create a synthetic basemap with recognizable features."""
    basemap = np.zeros((img_size, img_size), dtype=np.float32)
    
    # Add some road-like features
    # Horizontal road in upper part
    basemap[img_size//4-2:img_size//4+2, :] = 0.8
    
    # Vertical road on left side
    basemap[:, img_size//5-2:img_size//5+2] = 0.7
    
    # Diagonal road
    for i in range(img_size):
        j = i
        if 0 <= j < img_size:
            basemap[max(0,i-1):min(img_size,i+2), max(0,j-1):min(img_size,j+2)] = 0.6
    
    # Add an "L" shape in bottom right for orientation reference
    basemap[img_size*3//4:img_size*3//4+10, img_size*3//4:] = 1.0  # horizontal part
    basemap[img_size*3//4:, img_size*3//4:img_size*3//4+10] = 1.0  # vertical part
    
    # Add a circle in top-left for reference
    center = (img_size//6, img_size//6)
    for i in range(img_size):
        for j in range(img_size):
            if (i - center[0])**2 + (j - center[1])**2 < 400:
                basemap[i, j] = 0.9
    
    return basemap


def visualize_all_transforms(coords, basemap, output_path='augmentation_visualization.png'):
    """Visualize all 8 transforms side by side."""
    
    # Convert to torch tensors
    coords_tensor = torch.tensor(coords, dtype=torch.float32).unsqueeze(0)  # (1, N, 2)
    basemap_tensor = torch.tensor(basemap, dtype=torch.float32)  # (H, W)
    
    img_size = basemap.shape[0]
    
    # Create figure with 2x4 subplots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for transform_id in range(8):
        ax = axes[transform_id]
        
        # Apply transforms
        transformed_coords = apply_transform_to_coords(coords_tensor, transform_id)
        transformed_basemap = apply_transform_to_basemap(basemap_tensor, transform_id)
        
        # Convert back to numpy
        coords_np = transformed_coords[0].numpy()  # (N, 2)
        basemap_np = transformed_basemap.numpy()   # (H, W)
        
        # Plot basemap
        ax.imshow(basemap_np, cmap='gray', origin='upper', extent=[0, 1, 1, 0])
        
        # Plot nodes
        # Note: coords are (x, y) where x maps to column (horizontal) and y maps to row (vertical)
        # In imshow with extent=[0,1,1,0], x is horizontal position, y is vertical position (flipped)
        ax.scatter(coords_np[:, 1], coords_np[:, 0], c='red', s=100, edgecolors='white', linewidths=2, zorder=5)
        
        # Add node numbers
        for i, (x, y) in enumerate(coords_np):
            ax.annotate(str(i), (y, x), fontsize=8, ha='center', va='center', 
                       color='white', fontweight='bold', zorder=6)
        
        # Draw path connecting nodes in order (for visualization)
        for i in range(len(coords_np)):
            next_i = (i + 1) % len(coords_np)
            ax.plot([coords_np[i, 1], coords_np[next_i, 1]], 
                   [coords_np[i, 0], coords_np[next_i, 0]], 
                   'b-', alpha=0.5, linewidth=1)
        
        ax.set_title(f"ID={transform_id}: {TRANSFORM_NAMES[transform_id]}", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)  # Flip y-axis to match image coordinates
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Multimodal Augmentation Visualization\n(Red dots: nodes, Blue lines: path, Gray: basemap)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to: {output_path}")
    plt.close()
    
    return output_path


def visualize_single_transform_detail(coords, basemap, transform_id, output_path=None):
    """Visualize a single transform with before/after comparison."""
    
    coords_tensor = torch.tensor(coords, dtype=torch.float32).unsqueeze(0)
    basemap_tensor = torch.tensor(basemap, dtype=torch.float32)
    
    # Apply transform
    transformed_coords = apply_transform_to_coords(coords_tensor, transform_id)
    transformed_basemap = apply_transform_to_basemap(basemap_tensor, transform_id)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original
    ax = axes[0]
    ax.imshow(basemap, cmap='gray', origin='upper', extent=[0, 1, 1, 0])
    ax.scatter(coords[:, 1], coords[:, 0], c='red', s=150, edgecolors='white', linewidths=2)
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i), (y, x), fontsize=10, ha='center', va='center', color='white', fontweight='bold')
    ax.set_title('Original', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Transformed
    ax = axes[1]
    coords_np = transformed_coords[0].numpy()
    basemap_np = transformed_basemap.numpy()
    ax.imshow(basemap_np, cmap='gray', origin='upper', extent=[0, 1, 1, 0])
    ax.scatter(coords_np[:, 1], coords_np[:, 0], c='red', s=150, edgecolors='white', linewidths=2)
    for i, (x, y) in enumerate(coords_np):
        ax.annotate(str(i), (y, x), fontsize=10, ha='center', va='center', color='white', fontweight='bold')
    ax.set_title(f'Transform {transform_id}: {TRANSFORM_NAMES[transform_id]}', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved to: {output_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Visualize multimodal augmentation')
    parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset',
                       help='Root directory of dataset')
    parser.add_argument('--region', type=str, default='hangzhou',
                       help='Region to use (hangzhou, shanghai, etc.)')
    parser.add_argument('--num_nodes', type=int, default=8,
                       help='Number of nodes to visualize')
    parser.add_argument('--synthetic', action='store_true',
                       help='Use synthetic data instead of real data')
    parser.add_argument('--output', type=str, default='augmentation_visualization.png',
                       help='Output file path')
    parser.add_argument('--transform_id', type=int, default=None,
                       help='Visualize only this transform (0-7), None for all')
    
    args = parser.parse_args()
    
    # Load or create data
    if args.synthetic:
        print("Using synthetic data...")
        coords, basemap = create_synthetic_data(args.num_nodes)
    else:
        print(f"Loading data from {args.dataset_root}, region={args.region}...")
        try:
            coords, basemap = load_sample_data(args.dataset_root, args.region, args.num_nodes)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            print("Falling back to synthetic data...")
            coords, basemap = create_synthetic_data(args.num_nodes)
    
    print(f"Coords shape: {coords.shape}")
    print(f"Basemap shape: {basemap.shape}")
    print(f"Basemap value range: [{basemap.min():.4f}, {basemap.max():.4f}]")
    
    # Visualize
    if args.transform_id is not None:
        output_path = args.output.replace('.png', f'_transform{args.transform_id}.png')
        visualize_single_transform_detail(coords, basemap, args.transform_id, output_path)
    else:
        visualize_all_transforms(coords, basemap, args.output)
    
    print("\nDone! Check the output image to verify that:")
    print("1. Node positions transform correctly with the basemap")
    print("2. The relative positions of nodes w.r.t. basemap features are preserved")
    print("3. Each transform shows the expected geometric change")


if __name__ == '__main__':
    main()
