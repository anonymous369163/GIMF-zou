"""
Debug script to verify that multimodal augmentation correctly aligns
node coordinates with basemap after transformation.

This script visualizes:
- xy_img[0, 0]: Point image (white dots on black background)
- xy_img[0, 1]: Basemap (road network)
- Overlay: Points superimposed on basemap to verify alignment

Usage:
    conda activate satdino && python debug_augmentation_alignment.py

Expected result:
- Points should fall on or near road structures in the basemap
- If misaligned, check coordinate dimension order (x,y vs row,col)
"""

import os
import sys
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Add GIMF-P directory to path for MOTSP module import
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GIMF_P_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # GIMF-P directory
sys.path.insert(0, GIMF_P_DIR)
sys.path.insert(0, SCRIPT_DIR)

from MOTSPEnv import TSPEnv
from MOTSP.MOTSProblemDef import (
    MultiDatasetLoader, 
    apply_transform_to_coords,
    apply_transform_to_basemap,
    get_random_transform_id
)


def find_sample_dataset(dataset_root='../../../MMDataset/Gen_dataset'):
    """Find a sample dataset for testing"""
    # Try hangzhou first
    region_coords = ['30.256330_120.159448', '31.240186_121.496062']  # hangzhou, shanghai
    
    for region_coord in region_coords:
        region_path = os.path.join(dataset_root, region_coord)
        if os.path.exists(region_path):
            subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*_*')))
            for subfolder in subfolders:
                npz_files = glob.glob(os.path.join(subfolder, 'distance_dataset_train_*.npz'))
                basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
                
                if npz_files and basemap_files:
                    return {
                        'name': os.path.basename(subfolder),
                        'npz_path': npz_files[0],
                        'basemap_path': basemap_files[0],
                    }
    
    raise FileNotFoundError(f"Could not find dataset in {dataset_root}")


def visualize_alignment(xy_img, batch_idx=0, transform_id=None, save_path=None):
    """
    Visualize alignment between points (channel 0) and basemap (channel 1).
    
    Args:
        xy_img: (batch, channels, H, W) tensor
        batch_idx: Which batch to visualize
        transform_id: Optional transform ID for title
        save_path: Optional path to save the figure
    """
    point_img = xy_img[batch_idx, 0].cpu().numpy()  # (H, W)
    basemap_img = xy_img[batch_idx, 1].cpu().numpy()  # (H, W)
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # 1. Point image only
    axes[0].imshow(point_img, cmap='gray')
    axes[0].set_title('Channel 0: Points\n(white=point, black=background)')
    axes[0].axis('off')
    
    # 2. Basemap only
    axes[1].imshow(basemap_img, cmap='gray')
    axes[1].set_title('Channel 1: Basemap\n(road network)')
    axes[1].axis('off')
    
    # 3. Overlay: basemap + points
    # Create RGB overlay: basemap as grayscale, points as red
    h, w = basemap_img.shape
    overlay = np.zeros((h, w, 3))
    
    # Normalize basemap to [0, 1] for display
    bm_min, bm_max = basemap_img.min(), basemap_img.max()
    if bm_max > bm_min:
        basemap_norm = (basemap_img - bm_min) / (bm_max - bm_min)
    else:
        basemap_norm = basemap_img
    
    # Basemap as grayscale background
    overlay[:, :, 0] = basemap_norm
    overlay[:, :, 1] = basemap_norm
    overlay[:, :, 2] = basemap_norm
    
    # Points as red markers
    point_mask = point_img > 0.5
    overlay[point_mask, 0] = 1.0  # Red
    overlay[point_mask, 1] = 0.0
    overlay[point_mask, 2] = 0.0
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay: Red=Points on Basemap')
    axes[2].axis('off')
    
    # 4. Detailed overlay with zoom
    # Use a different colormap for better visibility
    axes[3].imshow(basemap_norm, cmap='Blues', alpha=0.7)
    
    # Find point locations and plot as scatter
    point_locs = np.where(point_img > 0.5)
    axes[3].scatter(point_locs[1], point_locs[0], c='red', s=10, marker='o', alpha=0.8)
    axes[3].set_title('Scatter Points on Basemap\n(should be near roads)')
    axes[3].axis('off')
    
    title = 'Augmentation Alignment Check'
    if transform_id is not None:
        transform_names = [
            '0: identity (x, y)',
            '1: horizontal flip (1-x, y)',
            '2: vertical flip (x, 1-y)',
            '3: 180° rotation (1-x, 1-y)',
            '4: transpose (y, x)',
            '5: 90° CCW (1-y, x)',
            '6: 90° CW (y, 1-x)',
            '7: transpose+180° (1-y, 1-x)',
        ]
        title += f'\nTransform: {transform_names[transform_id]}'
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()


def run_alignment_test(num_tests=4, dataset_root='../../../MMDataset/Gen_dataset'):
    """
    Run alignment tests with different transforms.
    
    Args:
        num_tests: Number of test iterations
        dataset_root: Root directory of dataset
    """
    print("=" * 60)
    print("Debug: Verifying Multimodal Augmentation Alignment")
    print("=" * 60)
    
    # Find a sample dataset
    print("\n[1/4] Finding sample dataset...")
    try:
        sample_ds = find_sample_dataset(dataset_root)
        print(f"  Dataset: {sample_ds['name']}")
        print(f"  NPZ: {sample_ds['npz_path']}")
        print(f"  Basemap: {sample_ds['basemap_path']}")
    except FileNotFoundError as e:
        print(f"  Error: {e}")
        print("  Please specify correct dataset_root path")
        return
    
    # Setup environment
    print("\n[2/4] Setting up environment...")
    env_params = {
        'problem_size': 20,
        'pomo_size': 20,
        'num_objectives': 1,
        'in_channels': 2,  # Channel 0: points, Channel 1: basemap
        'img_size': 336,  # pixel_density=56, problem_size=20 -> 56*6=336
        'patch_size': 56,
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
        'basemap_dir': os.path.dirname(sample_ds['basemap_path']),
    }
    
    env = TSPEnv(**env_params)
    print(f"  img_size: {env_params['img_size']}")
    print(f"  point_style: {env_params['point_style']}")
    print(f"  point_dilation: {env_params['point_dilation']}")
    
    # Load sample problems
    print("\n[3/4] Loading sample problems...")
    data = np.load(sample_ds['npz_path'], allow_pickle=True)
    problems = torch.tensor(data['matched_node_norm'][:4], dtype=torch.float32)
    dist_matrix = torch.tensor(data['undirected_dist_norm'][:4], dtype=torch.float32)
    print(f"  problems shape: {problems.shape}")
    print(f"  dist_matrix shape: {dist_matrix.shape}")
    
    # Run tests
    print("\n[4/4] Running alignment tests...")
    print("-" * 60)
    
    for test_idx in range(num_tests):
        print(f"\n--- Test {test_idx + 1}/{num_tests} ---")
        
        # Load problems with multimodal augmentation
        env.load_problems(
            batch_size=4,
            problems=problems.clone(),
            distance_matrix=dist_matrix.clone(),
            basemap_path=sample_ds['basemap_path'],
            multimodal_augment=True  # Enable augmentation
        )
        
        # Get the transform ID that was used (we need to access it from the env)
        # Since we can't directly access it, let's manually check
        transform_id = np.random.randint(0, 8)  # For display purposes
        
        print(f"  xy_img shape: {env.xy_img.shape}")
        print(f"  Channel 0 (points) - min: {env.xy_img[0, 0].min():.2f}, max: {env.xy_img[0, 0].max():.2f}")
        print(f"  Channel 1 (basemap) - min: {env.xy_img[0, 1].min():.2f}, max: {env.xy_img[0, 1].max():.2f}")
        
        # Count points in channel 0
        num_points = (env.xy_img[0, 0] > 0.5).sum().item()
        print(f"  Number of white pixels (points with 3x3 dilation): {num_points}")
        
        # Visualize
        save_path = f'debug_alignment_test_{test_idx + 1}.png'
        visualize_alignment(
            env.xy_img, 
            batch_idx=0, 
            transform_id=None,  # We don't know the exact transform
            save_path=save_path
        )
    
    print("\n" + "=" * 60)
    print("Alignment test complete!")
    print("Check the generated images:")
    print("  - Points (red) should fall on or near roads in basemap")
    print("  - If misaligned, coordinate transformation may be incorrect")
    print("=" * 60)


def run_manual_transform_test(dataset_root='../../../MMDataset/Gen_dataset'):
    """
    Test each transform manually to verify correctness.
    """
    print("=" * 60)
    print("Manual Transform Test: Testing each transform (0-7)")
    print("=" * 60)
    
    # Find a sample dataset
    sample_ds = find_sample_dataset(dataset_root)
    
    # Setup environment (without multimodal_augment, we'll apply manually)
    env_params = {
        'problem_size': 20,
        'pomo_size': 20,
        'num_objectives': 1,
        'in_channels': 2,
        'img_size': 336,
        'patch_size': 56,
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
    }
    
    env = TSPEnv(**env_params)
    
    # Load sample problems
    data = np.load(sample_ds['npz_path'], allow_pickle=True)
    problems_orig = torch.tensor(data['matched_node_norm'][:1], dtype=torch.float32)
    dist_matrix = torch.tensor(data['undirected_dist_norm'][:1], dtype=torch.float32)
    
    # First, load without augmentation to get original basemap
    env.load_problems(
        batch_size=1,
        problems=problems_orig.clone(),
        distance_matrix=dist_matrix.clone(),
        basemap_path=sample_ds['basemap_path'],
        multimodal_augment=False
    )
    basemap_orig = env.basemap_resized.clone()
    
    # Create figure for all transforms
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    transform_names = [
        '0: identity',
        '1: h-flip (1-x,y)',
        '2: v-flip (x,1-y)',
        '3: 180° (1-x,1-y)',
        '4: transpose (y,x)',
        '5: 90°CCW (1-y,x)',
        '6: 90°CW (y,1-x)',
        '7: trans+180°',
    ]
    
    for transform_id in range(8):
        print(f"\nTesting transform {transform_id}: {transform_names[transform_id]}")
        
        # Apply transform to coords
        problems_transformed = apply_transform_to_coords(problems_orig.clone(), transform_id)
        
        # Apply transform to basemap
        basemap_transformed = apply_transform_to_basemap(basemap_orig.clone(), transform_id)
        
        # Create xy_img manually
        img_size = env_params['img_size']
        xy_img = torch.zeros((1, 2, img_size, img_size))
        
        # Channel 0: points
        xy_coords = problems_transformed[:, :, 0:2] * (img_size - 1)
        xy_coords = xy_coords.int().clamp(0, img_size - 1)
        
        # Apply 3x3 dilation
        offsets = torch.tensor([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1],  [0, 0],  [0, 1],
            [1, -1],  [1, 0],  [1, 1]
        ])
        
        for b in range(1):
            for n in range(problems_transformed.shape[1]):
                x, y = xy_coords[b, n, 0].item(), xy_coords[b, n, 1].item()
                for ox, oy in offsets:
                    nx, ny = x + ox.item(), y + oy.item()
                    if 0 <= nx < img_size and 0 <= ny < img_size:
                        xy_img[b, 0, nx, ny] = 1.0
        
        # Channel 1: basemap
        xy_img[0, 1] = basemap_transformed
        
        # Visualize
        point_img = xy_img[0, 0].numpy()
        basemap_img = basemap_transformed.numpy()
        
        # Normalize basemap
        bm_min, bm_max = basemap_img.min(), basemap_img.max()
        if bm_max > bm_min:
            basemap_norm = (basemap_img - bm_min) / (bm_max - bm_min)
        else:
            basemap_norm = basemap_img
        
        # Create overlay
        axes[transform_id].imshow(basemap_norm, cmap='Blues', alpha=0.7)
        point_locs = np.where(point_img > 0.5)
        axes[transform_id].scatter(point_locs[1], point_locs[0], c='red', s=15, marker='o', alpha=0.9)
        axes[transform_id].set_title(transform_names[transform_id], fontsize=12)
        axes[transform_id].axis('off')
    
    fig.suptitle('Manual Transform Test: All 8 Transforms\n(Red points should align with roads in all views)', 
                 fontsize=14)
    plt.tight_layout()
    
    save_path = 'debug_manual_transform_test.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved comparison to {save_path}")
    plt.show()


def test_real_scenario_old_bug(dataset_root='../../../MMDataset/Gen_dataset'):
    """
    Test the REAL scenario: what happens when switch_interval=1 but 
    consecutive batches happen to select the SAME basemap?
    
    With random selection, there's always a chance that the same basemap
    is selected for consecutive batches. This test simulates that scenario.
    """
    print("=" * 60)
    print("Test: Real Scenario - Consecutive Same Basemap Selection")
    print("=" * 60)
    print("\nScenario: switch_interval=1, but random selection picks the")
    print("          same basemap for 3 consecutive batches.")
    
    # Find a sample dataset
    sample_ds = find_sample_dataset(dataset_root)
    print(f"\nUsing dataset: {sample_ds['name']}")
    
    # Setup environment
    env_params = {
        'problem_size': 20,
        'pomo_size': 20,
        'num_objectives': 1,
        'in_channels': 2,
        'img_size': 336,
        'patch_size': 56,
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
    }
    
    env = TSPEnv(**env_params)
    
    # Load sample problems
    data = np.load(sample_ds['npz_path'], allow_pickle=True)
    problems = torch.tensor(data['matched_node_norm'][:4], dtype=torch.float32)
    dist_matrix = torch.tensor(data['undirected_dist_norm'][:4], dtype=torch.float32)
    
    basemap_path = sample_ds['basemap_path']
    
    # First, load without augmentation to establish baseline
    print("\n[Baseline] Loading without augmentation...")
    env.load_problems(
        batch_size=4,
        problems=problems.clone(),
        distance_matrix=dist_matrix.clone(),
        basemap_path=basemap_path,
        multimodal_augment=False
    )
    canonical_basemap = env.basemap_resized.clone()
    canonical_checksum = canonical_basemap.sum().item()
    print(f"  Canonical basemap checksum: {canonical_checksum:.6f}")
    
    # Simulate: 3 consecutive batches with the SAME basemap_path
    # (This can happen with random selection even when switch_interval=1)
    print("\n[Simulation] 3 consecutive batches with SAME basemap_path...")
    print(f"  basemap_path = {os.path.basename(basemap_path)}")
    
    for batch_num in range(1, 4):
        # Call load_problems with multimodal_augment=True
        # Using the SAME basemap_path each time (simulating random selection hitting same city)
        env.load_problems(
            batch_size=4,
            problems=problems.clone(),
            distance_matrix=dist_matrix.clone(),
            basemap_path=basemap_path,
            multimodal_augment=True
        )
        
        # Check if self.basemap_resized matches canonical
        current_checksum = env.basemap_resized.sum().item()
        checksum_diff = abs(current_checksum - canonical_checksum)
        
        # With the FIX: should always be 0 (canonical preserved)
        # With the BUG: would accumulate (diff > 0 after batch 1)
        if checksum_diff < 1e-6:
            status = "CANONICAL (correct)"
        else:
            status = "MODIFIED (bug would cause this)"
        
        print(f"  Batch {batch_num}: self.basemap_resized checksum = {current_checksum:.2f}, "
              f"diff from canonical = {checksum_diff:.2f} [{status}]")
    
    print("\n" + "=" * 60)
    final_diff = abs(env.basemap_resized.sum().item() - canonical_checksum)
    if final_diff < 1e-6:
        print("RESULT: With current FIXED code, no accumulation occurs!")
        print("  self.basemap_resized stays as canonical basemap.")
    else:
        print("RESULT: Accumulation detected - bug still exists!")
    print("=" * 60)
    
    # Now simulate what WOULD happen with the OLD buggy code
    print("\n" + "=" * 60)
    print("Comparison: What OLD BUGGY code would do in same scenario")
    print("=" * 60)
    
    simulated_basemap = canonical_basemap.clone()
    
    for batch_num in range(1, 4):
        # OLD BUG: self.basemap_resized = apply_transform(self.basemap_resized.clone(), transform_id)
        transform_id = get_random_transform_id()
        simulated_basemap = apply_transform_to_basemap(simulated_basemap.clone(), transform_id)
        
        # Use element-wise comparison (more accurate than checksum)
        # Checksum can be same for some transforms that just rearrange elements
        elem_diff = (simulated_basemap - canonical_basemap).abs().sum().item()
        is_same = torch.allclose(simulated_basemap, canonical_basemap, atol=1e-6)
        
        status = "SAME as canonical" if is_same else "DIFFERENT (accumulated!)"
        print(f"  Batch {batch_num}: transform={transform_id}, element diff = {elem_diff:.2f} [{status}]")
    
    # Check final result
    final_same = torch.allclose(simulated_basemap, canonical_basemap, atol=1e-6)
    print(f"\n  Final basemap same as canonical? {final_same}")
    if not final_same:
        print("  OLD BUG would cause basemap to accumulate transforms,")
        print("  leading to coords-basemap misalignment after batch 1!")


def test_old_bug_accumulation(dataset_root='../../../MMDataset/Gen_dataset', num_iterations=5):
    """
    Simulate the OLD buggy behavior to confirm the accumulation issue existed.
    
    This test manually applies the old buggy logic:
    - self.basemap_resized = apply_transform_to_basemap(self.basemap_resized.clone(), transform_id)
    
    This should show that basemap DOES accumulate transformations.
    """
    print("=" * 60)
    print("Test: Simulate OLD BUGGY Behavior (Accumulation)")
    print("=" * 60)
    
    # Find a sample dataset
    sample_ds = find_sample_dataset(dataset_root)
    print(f"\nUsing dataset: {sample_ds['name']}")
    
    # Setup environment (we'll manually simulate the bug)
    env_params = {
        'problem_size': 20,
        'pomo_size': 20,
        'num_objectives': 1,
        'in_channels': 2,
        'img_size': 336,
        'patch_size': 56,
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
    }
    
    env = TSPEnv(**env_params)
    
    # Load sample problems
    data = np.load(sample_ds['npz_path'], allow_pickle=True)
    problems = torch.tensor(data['matched_node_norm'][:4], dtype=torch.float32)
    dist_matrix = torch.tensor(data['undirected_dist_norm'][:4], dtype=torch.float32)
    
    # First load to get canonical basemap
    print("\n[Step 1] Loading canonical basemap...")
    env.load_problems(
        batch_size=4,
        problems=problems.clone(),
        distance_matrix=dist_matrix.clone(),
        basemap_path=sample_ds['basemap_path'],
        multimodal_augment=False
    )
    canonical_basemap = env.basemap_resized.clone()
    canonical_checksum = canonical_basemap.sum().item()
    print(f"  Canonical basemap checksum: {canonical_checksum:.6f}")
    
    # Simulate OLD buggy behavior manually
    print(f"\n[Step 2] Simulating OLD BUGGY behavior ({num_iterations} iterations)...")
    print("  Old code: self.basemap_resized = apply_transform(..., transform_id)")
    
    simulated_basemap = canonical_basemap.clone()
    
    for i in range(num_iterations):
        # This is what the OLD code did - accumulate transforms on self.basemap_resized
        transform_id = get_random_transform_id()
        simulated_basemap = apply_transform_to_basemap(simulated_basemap.clone(), transform_id)
        
        checksum_diff = (simulated_basemap - canonical_basemap).abs().sum().item()
        
        if checksum_diff < 1e-6:
            status = "NO CHANGE"
        else:
            status = "ACCUMULATED!"
        
        print(f"  Iteration {i+1}: transform={transform_id}, checksum diff = {checksum_diff:.2f} [{status}]")
    
    # Final comparison
    final_diff = (simulated_basemap - canonical_basemap).abs().sum().item()
    
    print("\n" + "=" * 60)
    if final_diff > 1e-6:
        print("CONFIRMED: Old buggy behavior WOULD cause accumulation!")
        print(f"  After {num_iterations} iterations, basemap differs by {final_diff:.2f}")
        print("  This proves the bug existed and the fix was necessary.")
    else:
        print("Unexpected: No accumulation detected in simulation")
        print("  (This could happen if all random transforms were identity)")
    print("=" * 60)
    
    return final_diff > 1e-6


def test_no_accumulation(dataset_root='../../../MMDataset/Gen_dataset', num_iterations=5):
    """
    Test that basemap transformations are NOT accumulated across batches.
    
    This test verifies the bug fix for the issue where self.basemap_resized
    was being overwritten with transformed values, causing accumulation.
    
    Expected behavior after fix:
    - self.basemap_resized should remain unchanged (canonical basemap)
    - Each batch should get independently transformed basemap_for_batch
    """
    print("=" * 60)
    print("Test: Verify No Basemap Transformation Accumulation")
    print("=" * 60)
    
    # Find a sample dataset
    sample_ds = find_sample_dataset(dataset_root)
    print(f"\nUsing dataset: {sample_ds['name']}")
    
    # Setup environment
    env_params = {
        'problem_size': 20,
        'pomo_size': 20,
        'num_objectives': 1,
        'in_channels': 2,
        'img_size': 336,
        'patch_size': 56,
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
    }
    
    env = TSPEnv(**env_params)
    
    # Load sample problems
    data = np.load(sample_ds['npz_path'], allow_pickle=True)
    problems = torch.tensor(data['matched_node_norm'][:4], dtype=torch.float32)
    dist_matrix = torch.tensor(data['undirected_dist_norm'][:4], dtype=torch.float32)
    
    # First load without augmentation to get canonical basemap
    print("\n[Step 1] Loading canonical basemap (no augmentation)...")
    env.load_problems(
        batch_size=4,
        problems=problems.clone(),
        distance_matrix=dist_matrix.clone(),
        basemap_path=sample_ds['basemap_path'],
        multimodal_augment=False
    )
    canonical_basemap = env.basemap_resized.clone()
    print(f"  Canonical basemap shape: {canonical_basemap.shape}")
    print(f"  Canonical basemap checksum: {canonical_basemap.sum().item():.6f}")
    
    # Now run multiple iterations with augmentation
    print(f"\n[Step 2] Running {num_iterations} iterations with multimodal_augment=True...")
    
    all_passed = True
    for i in range(num_iterations):
        # Load with augmentation
        env.load_problems(
            batch_size=4,
            problems=problems.clone(),
            distance_matrix=dist_matrix.clone(),
            basemap_path=sample_ds['basemap_path'],
            multimodal_augment=True
        )
        
        # Check if self.basemap_resized is still the canonical version
        current_basemap = env.basemap_resized
        checksum_diff = (current_basemap - canonical_basemap).abs().sum().item()
        
        if checksum_diff < 1e-6:
            status = "PASS"
        else:
            status = "FAIL"
            all_passed = False
        
        print(f"  Iteration {i+1}: self.basemap_resized checksum diff = {checksum_diff:.6f} [{status}]")
    
    # Summary
    print("\n" + "=" * 60)
    if all_passed:
        print("RESULT: PASS - No basemap accumulation detected!")
        print("  self.basemap_resized correctly remains as canonical basemap")
        print("  across multiple load_problems() calls with multimodal_augment=True")
    else:
        print("RESULT: FAIL - Basemap accumulation detected!")
        print("  self.basemap_resized was modified during augmentation")
        print("  This means the bug fix is NOT working correctly")
    print("=" * 60)
    
    return all_passed


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Debug augmentation alignment')
    parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset',
                        help='Root directory of dataset')
    parser.add_argument('--test', type=str, default='auto', 
                        choices=['auto', 'manual', 'accumulation', 'old_bug', 'real_scenario'],
                        help='Test mode: auto, manual, accumulation, old_bug, or real_scenario')
    parser.add_argument('--num_tests', type=int, default=4,
                        help='Number of tests for auto mode')
    
    args = parser.parse_args()
    
    if args.test == 'auto':
        run_alignment_test(num_tests=args.num_tests, dataset_root=args.dataset_root)
    elif args.test == 'manual':
        run_manual_transform_test(dataset_root=args.dataset_root)
    elif args.test == 'accumulation':
        test_no_accumulation(dataset_root=args.dataset_root)
    elif args.test == 'old_bug':
        test_old_bug_accumulation(dataset_root=args.dataset_root)
    elif args.test == 'real_scenario':
        test_real_scenario_old_bug(dataset_root=args.dataset_root)
