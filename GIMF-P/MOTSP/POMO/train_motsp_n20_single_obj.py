##########################################################################################
# Machine Environment Config
import argparse
import glob
import os

# Parse command line arguments
parser = argparse.ArgumentParser(description='Train MOTSP with single objective')

# Basic settings
parser.add_argument('--gpu', type=int, default=0, help='GPU device number to use (default: 0)')
parser.add_argument('--debug', action='store_true', help='Enable debug mode')

# Training settings
parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs (default: 100)')
parser.add_argument('--batch_size', type=int, default=64, help='Training batch size (default: 64)')
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (default: 1e-4)')
parser.add_argument('--seed', type=int, default=1234, help='Random seed (default: 1234)')
parser.add_argument('--validation_interval', type=int, default=10, help='Validate every N epochs (default: 10, 0 to disable)')
parser.add_argument('--early_stop_patience', type=int, default=0, help='Early stopping patience: stop if no improvement for N validations (default: 0=disabled, set >0 to enable)')
parser.add_argument('--save_best_model', type=int, default=1, help='Save best model based on validation gap (default: 1)')

# Dataset settings
parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset',
                    help='Root directory of dataset (default: ../../../MMDataset/Gen_dataset)')
parser.add_argument('--problem_size', type=int, default=20,
                    help='Problem size (number of nodes), e.g., 20 or 50 (default: 20)')
parser.add_argument('--npz_suffix', type=str, default='p20',
                    help='NPZ file suffix to match, e.g., "p20" or "p50" (default: p20)')
parser.add_argument('--regions', type=str, default='hangzhou',
                    help='Comma-separated list of regions to use. Options: hangzhou, shanghai, chongqing, chengdu, lasa, xian, shenyang, hegang, all (default: hangzhou)')
parser.add_argument('--train_folders', type=str, default='04-15',
                    help='Training folder range, e.g., "04-15" means folders 04 to 15 (default: 04-15)')
parser.add_argument('--test_folders', type=str, default='00-03',
                    help='Test folder range for validation, e.g., "00-03" means folders 00 to 03 (default: 00-03)')
parser.add_argument('--split_strategy', type=str, default='random_per_city', choices=['fixed', 'random_per_city'],
                    help='Dataset split strategy: fixed (use train/test_folders), random_per_city (each city randomly picks 1 test location)')
parser.add_argument('--split_seed', type=int, default=None,
                    help='Random seed for random_per_city split (default: None uses system random)')

# Environment settings
parser.add_argument('--use_basemap', type=int, default=1, help='Use basemap as additional channel (default: 1)')
parser.add_argument('--point_style', type=str, default='white_on_black', 
                    choices=['white_on_black', 'black_on_white'], help='Point representation style')
parser.add_argument('--point_dilation', type=str, default='3x3', 
                    choices=['3x3', '1x1'], help='Point dilation size')
parser.add_argument('--basemap_normalize', type=str, default='zscore', 
                    choices=['none', 'zscore'], help='Basemap normalization method')
parser.add_argument('--basemap_norm_clip', type=float, default=3.0, help='Clip value after zscore (default: 3.0)')
parser.add_argument('--use_distance_matrix', type=int, default=1, help='Use roadnet distance matrix (default: 1)')
parser.add_argument('--multimodal_augment', type=int, default=1, 
                    help='Enable multimodal augmentation: synchronized random transforms on coords and basemap (default: 1)')

# Model settings
parser.add_argument('--encoder_layer_num', type=int, default=6, help='Number of encoder layers (default: 6)')
parser.add_argument('--fusion_layer_num', type=int, default=3, help='Number of fusion layers (default: 3). Set to 0 if not using global tokens')
parser.add_argument('--patch_size', type=int, default=42, help='Patch size for image tokenization (default: 42). Ignored if adaptive_patch_size=1')
parser.add_argument('--pixel_density', type=int, default=56, help='Pixel density for image tokenization (default: 56, larger=finer image)')
parser.add_argument('--adaptive_patch_size', type=int, default=1, help='Enable adaptive patch size to maintain fixed number of patches (default: 1)')
parser.add_argument('--target_patches_per_dim', type=int, default=6, help='Target patches per dimension when adaptive (default: 6, means 6x6=36 patches)')
parser.add_argument('--use_edge_head', type=int, default=1, help='Enable edge prediction head (default: 1)')
parser.add_argument('--use_edge_bias', type=int, default=0, help='Enable edge bias in decoder (default: 0, 不影响路径选择)')
parser.add_argument('--edge_head_use_roi', type=int, default=0,
                    help='Use node ROI embeddings in edge head (0=off, 1=on, default: 0)')
parser.add_argument('--edge_head_roi_dim', type=int, default=None,
                    help='ROI embedding dim for edge head (default: None=embedding_dim)')

# Sparse mode for large-scale problems (reduces O(N²) to O(N*k))
parser.add_argument('--edge_sparse_threshold', type=int, default=10, 
                    help='Use sparse edge prediction when N > threshold (default: 50, 0 to disable)')
parser.add_argument('--edge_sparse_k', type=int, default=10, 
                    help='Number of neighbors to compute in sparse mode (default: 10, should >= euclid_topk)')

# Auxiliary loss settings
parser.add_argument('--edge_pretrain_enable', type=int, default=1, help='Enable pretrain stage (default: 1)')
parser.add_argument('--edge_pretrain_epochs', type=int, default=20, help='Pretrain epochs (default: 20)')
parser.add_argument('--edge_sup_enable', type=int, default=0, help='Enable edge supervised loss (default: 0, 消融实验显示禁用更好)')
parser.add_argument('--edge_sup_weight', type=float, default=1.0, help='Edge supervised loss weight (default: 1.0)')
parser.add_argument('--edge_rank_enable', type=int, default=1, help='Enable edge ranking loss (default: 1)')
parser.add_argument('--edge_rank_weight', type=float, default=1.0, help='Edge ranking loss weight (default: 1.0, 消融实验显示较高权重更好)')
parser.add_argument('--edge_rank_multilevel', type=int, default=0, help='Enable multi-level Hard Negative Mining (default: 0)')
parser.add_argument('--edge_rank_k_levels', type=str, default='5,10', help='Comma-separated k values for multi-level ranking (default: "5,10")')
parser.add_argument('--edge_rank_level_weights', type=str, default='', nargs='?', const='', help='Comma-separated weights for each level (default: empty=equal weights)')

# Node Basemap (方案A) - 为每个节点提取ROI特征
parser.add_argument('--use_node_basemap', type=int, default=1, help='Enable node basemap ROI features (方案A, default: 1)')
parser.add_argument('--basemap_roi_embed', type=str, default='cnn', choices=['flat', 'cnn'],   # default: cnn
                    help='ROI embedding method: flat (flatten+MLP) or cnn (conv layers, default: flat)')
parser.add_argument('--basemap_roi_k', type=int, default=63, help='ROI size in pixels (default: 63)')
parser.add_argument('--basemap_roi_ds', type=int, default=16, help='Downsample factor for flat mode (default: 16)')
parser.add_argument('--basemap_scales', type=str, default='1,2', 
                    help='Multi-scale factors, comma-separated (e.g., "1,2,4" for 3 scales, default: "1,2")')
parser.add_argument('--basemap_scales_fuse', type=str, default='concat_linear', 
                    choices=['concat_linear', 'sum', 'mean'],
                    help='Multi-scale fusion method (default: concat_linear)')
parser.add_argument('--basemap_roi_cnn_pool_size', type=int, default=4,
                    help='AdaptiveAvgPool size for CNN ROI encoder (default: 1, larger retains more spatial info)')
parser.add_argument('--basemap_node_hidden_dim', type=int, default=128, 
                    help='Hidden dimension for node basemap MLP (default: 128)')
parser.add_argument('--basemap_roi_boundary_aware', type=int, default=1,
                    help='Boundary-aware ROI sampling: adjust center for edge nodes to maximize valid pixels (default: 1)')
parser.add_argument('--use_basemap_gate', type=int, default=1, 
                    help='Use learned gate to control basemap feature injection (default: 1, 0=direct add)')
parser.add_argument('--use_initial_fusion', type=int, default=0,
                    help='Enable initial fusion of basemap features into node embeddings (default: 1, 0=only per-layer injection)')

# Global Tokens (方案B) - 添加全局上下文token
parser.add_argument('--use_global_tokens', type=int, default=1, help='Enable global context tokens (方案B, default: 1)')
parser.add_argument('--global_pool_hw', type=str, default='252,252',
                    help='Pool basemap to this size before grid split, format: "H,W" (default: "252,252")')
parser.add_argument('--global_grid', type=str, default='4,4',
                    help='Grid size for global tokens, format: "H,W" (e.g., "4,4" = 16 tokens, default: "4,4")')
parser.add_argument('--global_patch_ds', type=int, default=16, help='Downsample factor for global patches (default: 16)')
parser.add_argument('--global_pool', type=str, default='mean_max', choices=['mean', 'max', 'mean_max'],
                    help='Pooling method for global patches (default: mean_max)')
parser.add_argument('--global_roi_embed', type=str, default='cnn', choices=['flat', 'cnn', 'stats'],
                    help='ROI embedding method for global tokens, independent from local (default: cnn)')
parser.add_argument('--global_roi_cnn_pool_size', type=int, default=4,
                    help='AdaptiveAvgPool size for global CNN encoder (default: 4)')
parser.add_argument('--share_local_global_cnn', type=int, default=1,
                    help='Share CNN conv layers between local ROI and global tokens (0=separate, 1=share, default: 1)')
parser.add_argument('--share_local_global_mlp', type=int, default=1,
                    help='Share MLP (FC layers) after CNN between local ROI and global tokens (0=separate, 1=share, default: 1)')
parser.add_argument('--global_use_point_channel', type=int, default=1,
                    help='Include point channel in global tokens to see node distribution (0=off, 1=on, default: 1)')

# Common basemap parameters
parser.add_argument('--basemap_channel_start', type=int, default=1, 
                    help='Channel index where basemap starts (C0=points, default: 1)')
parser.add_argument('--basemap_dropout_p', type=float, default=0.0, 
                    help='Dropout probability for basemap features (default: 0.0)')
parser.add_argument('--basemap_smooth_kernel', type=int, default=1, 
                    help='Smoothing kernel size for node ROI sampling (1 to disable, default: 1)')
parser.add_argument('--global_smooth_kernel', type=int, default=1,
                    help='Smoothing kernel size for global tokens (default: 1, 禁用平滑保留清晰度)')

# New: Enhanced image-graph fusion parameters
parser.add_argument('--local_use_point_channel', type=int, default=1,
                    help='Include point channel in local ROI to see nearby node distribution (0=off, 1=on, default: 1)')
parser.add_argument('--use_img_layers_when_node_basemap', type=int, default=1,
                    help='Run img transformer layers in node-basemap mode so global tokens are feature-extracted before fusion (0=off, 1=on, default: 1)')
parser.add_argument('--roi_inject_each_layer', type=int, default=0,
                    help='Inject ROI token into node stream at each encoder layer (0=off, 1=on, default: 0)')
parser.add_argument('--roi_inject_init', type=float, default=0.10,
                    help='Initial alpha value for per-layer ROI injection (default: 0.10, range: 0.05~0.15)')

# NEW: Treat local ROI as independent img-stream tokens (recommended for better modality separation)
parser.add_argument('--local_roi_as_img_tokens', type=int, default=0,
                    help='Treat local ROI as independent img-stream tokens instead of injecting into node stream (0=off/inject, 1=on/independent, default: 0)')
parser.add_argument('--local_roi_in_fusion', type=int, default=0,
                    help='Allow local ROI to participate in node/img fusion (0=edge-only, 1=use in fusion, default: 0)')
parser.add_argument('--local_roi_add_pos', type=int, default=1,
                    help='Add position embedding to local ROI tokens for node-ROI alignment (0=off, 1=on, default: 1)')
parser.add_argument('--local_roi_add_type', type=int, default=1,
                    help='Add type embedding to distinguish local vs global tokens in img stream (0=off, 1=on, default: 1)')

# ROI-Node Fusion: Concat node features with ROI features, project and add as weighted residual
parser.add_argument('--roi_node_fusion_mode', type=str, default='concat_linear_residual',
                    choices=['none', 'concat_linear_residual'],
                    help='ROI-Node fusion mode: none (no fusion) or concat_linear_residual (default: concat_linear_residual)')
parser.add_argument('--roi_node_fusion_alpha_init', type=float, default=0.1,
                    help='Initial alpha value for ROI-Node fusion residual (default: 0.1)')
parser.add_argument('--roi_node_fusion_use_refined', type=int, default=0,
                    help='Use refined ROI from out_img[:,:N] instead of cached_node_roi (0=off, 1=on, default: 0)')

# Ablation: No Global Image Mode (消融实验配置)
parser.add_argument('--encoder_drop_img_tokens', type=int, default=0,
                    help='Drop img tokens from encoder output, only return node tokens (0=keep, 1=drop, default: 0)')
parser.add_argument('--use_mean_pool_global_context', type=int, default=0,
                    help='Use mean pooling of node embeddings as global context in decoder (0=off, 1=on, default: 0)')

# SatDINO Global Context: precomputed cls_token embedding from satellite imagery
parser.add_argument('--use_satdino_global', type=int, default=0,
                    help='Use precomputed SatDINO cls_token as global context in decoder (0=off, 1=on, default: 0)')

# Multi-token ROI mode: represent each node's ROI as multiple spatial tokens for richer information
parser.add_argument('--basemap_roi_multi_tokens', type=int, default=0,
                    help='Enable multi-token ROI mode: each node ROI becomes multiple spatial tokens (0=off, 1=on, default: 0)')
parser.add_argument('--use_roi_scale_embed', type=int, default=0,
                    help='Add learnable scale embedding to distinguish tokens from different ROI scales (0=off, 1=on, default: 0)')
parser.add_argument('--roi_read_twice', type=int, default=0,
                    help='Read ROI tokens twice per layer for iterative refinement (0=off, 1=on, default: 0)')
parser.add_argument('--basemap_roi_token_grid', type=int, default=3,
                    help='Grid size for multi-token ROI in flat mode (e.g., 3 means 3x3=9 tokens per scale, default: 3)')

# Script path for saving the training script to result folder
parser.add_argument('--script_path', type=str, default=None,
                    help='Path to the bash script that launched this training (will be copied to result/src/)')

args = parser.parse_args()

# Parse tuple-like string arguments
def parse_int_tuple(s):
    """Parse comma-separated string to tuple of ints, e.g., '1,2,4' -> (1,2,4)"""
    return tuple(int(x.strip()) for x in s.split(','))

args.basemap_scales_parsed = parse_int_tuple(args.basemap_scales)
args.global_pool_hw_parsed = parse_int_tuple(args.global_pool_hw)
args.global_grid_parsed = parse_int_tuple(args.global_grid)

##########################################################################################
# Region name to coordinate mapping
REGION_MAPPING = {
    'hangzhou': '30.256330_120.159448',    # 杭州
    'shanghai': '31.240186_121.496062',    # 上海
    'chongqing': '29.558731_106.522964',   # 重庆
    'chengdu': '30.657398_104.065859',     # 成都
    'lasa': '29.657377_91.117333',         # 拉萨
    'xian': '34.269888_108.947180',        # 西安
    'shenyang': '41.796906_123.410659',    # 沈阳
    'hegang': '47.332394_130.278898',      # 鹤岗
}

# Reverse mapping for display
COORD_TO_NAME = {v: k for k, v in REGION_MAPPING.items()}

def parse_folder_range(range_str):
    """Parse folder range string like '04-15' to list of folder indices"""
    if '-' in range_str:
        start, end = range_str.split('-')
        return list(range(int(start), int(end) + 1))
    else:
        # Single folder or comma-separated list
        return [int(x) for x in range_str.split(',')]

def get_selected_regions(regions_arg):
    """Parse regions argument and return list of region coordinates"""
    regions_arg = regions_arg.lower().strip()
    
    if regions_arg == 'all':
        return list(REGION_MAPPING.values())
    
    selected = []
    for region in regions_arg.split(','):
        region = region.strip()
        if region in REGION_MAPPING:
            selected.append(REGION_MAPPING[region])
        elif region in REGION_MAPPING.values():
            # Already a coordinate string
            selected.append(region)
        else:
            raise ValueError(f"Unknown region: {region}. Available: {list(REGION_MAPPING.keys())} or 'all'")
    
    return selected

def build_datasets_from_regions(dataset_root, regions, folder_indices, npz_suffix='p20'):
    """
    Build DATASETS list by scanning specified regions and folders.
    
    Args:
        dataset_root: Root directory of the dataset (e.g., ../../../MMDataset/Gen_dataset)
        regions: List of region coordinate strings (e.g., ['30.256330_120.159448'])
        folder_indices: List of folder indices to include (e.g., [4, 5, 6, ...])
        npz_suffix: NPZ file suffix to match, e.g., 'p20' or 'p50' (default: 'p20')
    
    Returns:
        List of dataset configurations
    """
    datasets = []
    
    for region_coord in regions:
        region_path = os.path.join(dataset_root, region_coord)
        
        if not os.path.exists(region_path):
            print(f"Warning: Region path does not exist: {region_path}")
            continue
        
        # Scan all subfolders in this region
        subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*_*')))
        
        for subfolder in subfolders:
            folder_name = os.path.basename(subfolder)
            
            # Extract folder index (first two digits)
            try:
                folder_idx = int(folder_name.split('_')[0])
            except (ValueError, IndexError):
                continue
            
            # Check if this folder should be included
            if folder_idx not in folder_indices:
                continue
            
            # Find npz and basemap files (use npz_suffix to match correct file)
            # Support both old format (distance_dataset_train_*) and new format (distance_dataset_all_*)
            npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_train_*_{npz_suffix}.npz'))
            if not npz_files:
                npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_all_*_{npz_suffix}.npz'))
            basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
            
            if not npz_files or not basemap_files:
                print(f"Warning: Missing files in {subfolder} (looking for *_{npz_suffix}.npz)")
                continue
            
            # Find SatDINO embedding file (optional, for global context)
            satdino_emb_files = glob.glob(os.path.join(subfolder, 'satdino_emb_*.npy'))
            
            # Extract location info from folder name for dataset name
            parts = folder_name.split('_')
            if len(parts) >= 3:
                lat, lon = parts[1], parts[2]
                loc_name = f"loc_{lat}_{lon}"
            else:
                loc_name = folder_name
            
            # Add region prefix to distinguish same locations from different regions
            region_name = COORD_TO_NAME.get(region_coord, region_coord[:10])
            
            datasets.append({
                'name': f'{region_name}_{loc_name}',
                'npz_path': npz_files[0],
                'basemap_path': basemap_files[0],
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'region': region_coord,
            })
    
    return datasets


def build_datasets_with_random_split(dataset_root, regions, split_seed=None, npz_suffix='p20'):
    """
    Build train and test datasets with random split per city.
    Each city independently and randomly selects 1 location as test, rest as train.
    
    Args:
        dataset_root: Root directory of the dataset
        regions: List of region coordinate strings
        split_seed: Random seed for reproducibility (None for random)
        npz_suffix: NPZ file suffix to match, e.g., 'p20' or 'p50' (default: 'p20')
    
    Returns:
        train_datasets: List of training dataset configurations
        test_datasets: List of test dataset configurations
        split_info: Dict mapping region -> test_folder_idx (for logging)
    """
    import random as rnd
    
    # Set random seed if provided
    if split_seed is not None:
        rnd.seed(split_seed)
    
    train_datasets = []
    test_datasets = []
    split_info = {}  # region_name -> test_folder_idx
    
    for region_coord in regions:
        region_path = os.path.join(dataset_root, region_coord)
        region_name = COORD_TO_NAME.get(region_coord, region_coord[:10])
        
        if not os.path.exists(region_path):
            print(f"Warning: Region path does not exist: {region_path}")
            continue
        
        # Scan all subfolders in this region
        subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*_*')))
        
        # Collect all valid folders
        valid_folders = []
        for subfolder in subfolders:
            folder_name = os.path.basename(subfolder)
            
            try:
                folder_idx = int(folder_name.split('_')[0])
            except (ValueError, IndexError):
                continue
            
            # Support both old format (distance_dataset_train_*) and new format (distance_dataset_all_*)
            npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_train_*_{npz_suffix}.npz'))
            if not npz_files:
                npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_all_*_{npz_suffix}.npz'))
            basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
            
            if not npz_files or not basemap_files:
                continue
            
            # Find SatDINO embedding file (optional, for global context)
            satdino_emb_files = glob.glob(os.path.join(subfolder, 'satdino_emb_*.npy'))
            
            parts = folder_name.split('_')
            if len(parts) >= 3:
                lat, lon = parts[1], parts[2]
                loc_name = f"loc_{lat}_{lon}"
            else:
                loc_name = folder_name
            
            valid_folders.append({
                'folder_idx': folder_idx,
                'name': f'{region_name}_{loc_name}',
                'npz_path': npz_files[0],
                'basemap_path': basemap_files[0],
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'region': region_coord,
            })
        
        if len(valid_folders) < 2:
            print(f"Warning: Region {region_name} has less than 2 valid folders, skipping")
            continue
        
        # Randomly select 1 folder as test for this city
        test_idx = rnd.randint(0, len(valid_folders) - 1)
        test_folder = valid_folders[test_idx]
        split_info[region_name] = test_folder['folder_idx']
        
        # Split into train and test
        for i, folder in enumerate(valid_folders):
            if i == test_idx:
                test_datasets.append(folder)
            else:
                train_datasets.append(folder)
    
    return train_datasets, test_datasets, split_info

DEBUG_MODE = args.debug
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = args.gpu

##########################################################################################
# Path Config
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils

##########################################################################################
# import
import logging
from utils.utils import create_logger, copy_all_src, get_result_folder
import shutil
import math
import torch
import numpy as np
import random
from MOTSPTrainer import TSPTrainer as Trainer

##########################################################################################
# parameters - SINGLE OBJECTIVE VERSION

# Multi-dataset configuration
# Each dataset entry contains: name, npz_path, basemap_path
# Dataset structure: MMDataset/Gen_dataset/{region_coord}/xx_lat_lon_radius/distance_dataset_train_*.npz
# 
# Available regions:
#   hangzhou  (30.256330_120.159448) - 杭州
#   shanghai  (31.240186_121.496062) - 上海
#   chongqing (29.558731_106.522964) - 重庆
#   chengdu   (30.657398_104.065859) - 成都
#   lasa      (29.657377_91.117333)  - 拉萨
#   xian      (34.269888_108.947180) - 西安
#   shenyang  (41.796906_123.410659) - 沈阳
#   hegang    (47.332394_130.278898) - 鹤岗
#
# Each region has 16 subfolders (00-15), typically:
#   Training set: folders 04-15 (12 locations, 75%)
#   Test set: folders 00-03 (4 locations, 25%)

# Parse selected regions
selected_regions = get_selected_regions(args.regions)

# Build datasets based on split strategy
print(f"\n{'='*60}")
print(f"Dataset Configuration:")
print(f"  Dataset root: {args.dataset_root}")
print(f"  Selected regions: {args.regions}")
print(f"  Regions resolved: {[COORD_TO_NAME.get(r, r) for r in selected_regions]}")
print(f"  Split strategy: {args.split_strategy}")

print(f"  Problem size: {args.problem_size}")
print(f"  NPZ suffix: {args.npz_suffix}")

if args.split_strategy == 'random_per_city':
    # Each city independently and randomly selects 1 location as test
    DATASETS, TEST_DATASETS, split_info = build_datasets_with_random_split(
        dataset_root=args.dataset_root,
        regions=selected_regions,
        split_seed=args.split_seed,
        npz_suffix=args.npz_suffix
    )
    print(f"  Split seed: {args.split_seed if args.split_seed is not None else 'random'}")
    print(f"  Random split per city:")
    for region_name, test_idx in split_info.items():
        print(f"    - {region_name}: test folder = {test_idx:02d}")
    print(f"  Total training locations: {len(DATASETS)}")
    print(f"  Total test locations: {len(TEST_DATASETS)}")
else:
    # Fixed split strategy (use train_folders / test_folders)
    train_folder_indices = parse_folder_range(args.train_folders)
    test_folder_indices = parse_folder_range(args.test_folders)
    DATASETS = build_datasets_from_regions(
        dataset_root=args.dataset_root,
        regions=selected_regions,
        folder_indices=train_folder_indices,
        npz_suffix=args.npz_suffix
    )
    # Build TEST_DATASETS from test_folders for validation on unseen locations
    TEST_DATASETS = build_datasets_from_regions(
        dataset_root=args.dataset_root,
        regions=selected_regions,
        folder_indices=test_folder_indices,
        npz_suffix=args.npz_suffix
    )
    print(f"  Training folders: {args.train_folders} -> {train_folder_indices}")
    print(f"  Test folders: {args.test_folders} -> {test_folder_indices}")
    print(f"  Total training locations: {len(DATASETS)}")
    print(f"  Total test locations: {len(TEST_DATASETS)}")

if DATASETS:
    print(f"  Sample dataset entry: {DATASETS[0]['name']}")
print(f"{'='*60}\n")


env_params = {
    'problem_size': args.problem_size,
    'pomo_size': args.problem_size,  # POMO size equals problem size
    'num_objectives': 1,
    'use_basemap': bool(args.use_basemap),  # Enable basemap as additional channel
    
    # Point representation configuration
    'point_style': args.point_style,  # 'white_on_black' or 'black_on_white'
    'point_dilation': args.point_dilation,  # '3x3' or '1x1'
    'basemap_normalize': args.basemap_normalize,  # 'none' or 'zscore'
    'basemap_norm_clip': args.basemap_norm_clip if args.basemap_norm_clip > 0 else None,  # clip after zscore
    
    # Multi-dataset configuration
    'use_custom_dataset': True,  # Set to False to use random generated problems (BENCHMARK TEST)
    'datasets': DATASETS,  # List of dataset configurations
    'use_distance_matrix': bool(args.use_distance_matrix),  # Use pre-computed road network distance matrix
    'dataset_switch_interval': 1,  # Batches before switching to next dataset (reduces basemap overhead)
    
    # Multimodal augmentation: synchronized random transforms on node coordinates and basemap
    'multimodal_augment': bool(args.multimodal_augment),
    
    # Default basemap for random generation mode (when use_custom_dataset=False)
    'basemap_dir': 'data',
    'basemap_pattern': 'basemap_{id}.tif',
    'default_basemap_id': '0',
    
    # SatDINO global context: precomputed cls_token embedding from satellite imagery
    'use_satdino_global': bool(args.use_satdino_global),
}

model_params = {
    'embedding_dim': 128,
    'sqrt_embedding_dim': 128**(1/2),
    'encoder_layer_num': args.encoder_layer_num,
    'qkv_dim': 16,
    'head_num': 8,
    'logit_clipping': 10,
    'ff_hidden_dim': 512,
    'eval_type': 'argmax',
    'hyper_hidden_dim': 256,
    'num_objectives': 1,  # Single objective!
    'in_channels': 2 if args.use_basemap else 1,  # 2 channels with basemap, 1 without
    'patch_size': args.patch_size,
    'pixel_density': args.pixel_density,  # 56 for 256x256, 10 for 48x48  todo: import params  origin: 56
    'fusion_layer_num': args.fusion_layer_num,
    'bn_num': 10,
    'bn_img_num': 10,

    # Edge-aware auxiliary module
    'use_edge_head': bool(args.use_edge_head),
    'use_edge_bias': bool(args.use_edge_bias),  # 禁用edge_bias，避免干扰RL决策
    'edge_head_hidden_dim': 256,
    'edge_head_use_euclid': True,
    'edge_head_use_roi': bool(args.edge_head_use_roi),
    'edge_head_roi_dim': args.edge_head_roi_dim,
    'edge_bias_alpha': 1.0,
    'edge_bias_clip': 5.0,
    
    # Sparse mode for large-scale problems (N > threshold uses O(N*k) instead of O(N²))
    'edge_sparse_threshold': args.edge_sparse_threshold,  # Use sparse when N > threshold (0 to disable)
    'edge_sparse_k': args.edge_sparse_k,                  # Number of neighbors in sparse mode
    
    # SatDINO pretrained model (如果需要使用 SatDINO 作为 PatchEmbedding)
    'pretrained_satdino': False,  # 设置为 True 启用 SatDINO 替代 PatchEmbedding
    # 启用 SatDINO 时需要提供以下参数：
    'satdino_ckpt_path': '../../../SatDINO/SatDINO-main/checkpoints/satdino-vit_small-16.pth',  # 相对于训练脚本的路径
    'satdino_layer_idx': -1,          # 使用最后一层特征，也可以用 -4/-6 做更通用的中间层
    'satdino_freeze': True,           # 先冻结，验证 OK 后再考虑解冻最后K层微调
    'satdino_mean': (0.4289243221282959, 0.436435729265213, 0.33658021688461304),  # 数据集统计的均值
    'satdino_std': (0.18790578842163086, 0.15177381038665771, 0.15511956810951233),  # 数据集统计的标准差
    
    # SatDINO global context: precomputed cls_token embedding from satellite imagery
    # 使用离线预计算的 SatDINO cls_token 作为全局上下文注入 decoder
    'use_satdino_global': bool(args.use_satdino_global),
}

# Calculate img_size and patch_size based on adaptive mode
if args.adaptive_patch_size:
    # Adaptive mode: maintain fixed number of patches (e.g., 6x6=36)
    # 1. Calculate theoretical image size based on problem_size and pixel_density
    theoretical_size = env_params['problem_size'] ** (1/2) * model_params['pixel_density']
    # 2. Calculate patch_size to achieve target number of patches
    target_patches = args.target_patches_per_dim
    adaptive_patch_size = math.ceil(theoretical_size / target_patches)
    # 3. Final img_size = patch_size * target_patches
    final_img_size = adaptive_patch_size * target_patches
    
    model_params['patch_size'] = adaptive_patch_size
    model_params['img_size'] = final_img_size
    
    print(f"\n{'='*60}")
    print(f"Adaptive Patch Size Enabled:")
    print(f"  problem_size: {env_params['problem_size']}")
    print(f"  pixel_density: {model_params['pixel_density']}")
    print(f"  theoretical_size: {theoretical_size:.1f}")
    print(f"  target_patches: {target_patches}×{target_patches} = {target_patches**2}")
    print(f"  => patch_size: {adaptive_patch_size} (auto-calculated)")
    print(f"  => img_size: {final_img_size}×{final_img_size}")
    print(f"  => total patches: {target_patches**2}")
    print(f"{'='*60}\n")
else:
    # Fixed mode: use user-specified patch_size
    model_params['img_size'] = math.ceil(
        env_params['problem_size'] ** (1/2) * model_params['pixel_density'] / model_params['patch_size']
    ) * model_params['patch_size']
    
    n_patches = model_params['img_size'] // model_params['patch_size']
    print(f"\n{'='*60}")
    print(f"Fixed Patch Size Mode:")
    print(f"  problem_size: {env_params['problem_size']}")
    print(f"  pixel_density: {model_params['pixel_density']}")
    print(f"  patch_size: {model_params['patch_size']} (user-specified)")
    print(f"  => img_size: {model_params['img_size']}×{model_params['img_size']}")
    print(f"  => total patches: {n_patches}×{n_patches} = {n_patches**2}")
    print(f"{'='*60}\n")

env_params['img_size'] = model_params['img_size']
env_params['patch_size'] = model_params['patch_size']
env_params['in_channels'] = model_params['in_channels']

# Node Basemap (方案A) and Global Tokens (方案B) configuration from args
model_params.update({
    # 方案A: Node Basemap ROI Features
    "use_node_basemap": bool(args.use_node_basemap),
    "basemap_roi_embed": args.basemap_roi_embed,     # "flat" 或 "cnn"
    "basemap_roi_k": args.basemap_roi_k,
    "basemap_roi_ds": args.basemap_roi_ds,           # flat 模式强烈建议给
    "basemap_scales": args.basemap_scales_parsed,    # e.g., (1,2,4)
    "basemap_scales_fuse": args.basemap_scales_fuse,

    # 方案B: Global Context Tokens
    "use_global_tokens": bool(args.use_global_tokens),
    "global_pool_hw": args.global_pool_hw_parsed,    # e.g., (144, 144)
    "global_grid": args.global_grid_parsed,          # e.g., (3, 3) = 9 tokens
    "global_patch_ds": args.global_patch_ds,
    "global_pool": args.global_pool,                 # "mean", "max", or "mean_max"
    "global_roi_embed": args.global_roi_embed,       # Separate embed mode for global (flat/cnn/stats)
    "global_roi_cnn_pool_size": args.global_roi_cnn_pool_size,  # CNN pool size for global
    "global_use_point_channel": bool(args.global_use_point_channel),  # Include point channel in global tokens
    "share_local_global_cnn": bool(args.share_local_global_cnn),  # Share CNN conv layers
    "share_local_global_mlp": bool(args.share_local_global_mlp),  # Share MLP (FC layers) after CNN

    # Common basemap parameters
    "basemap_channel_start": args.basemap_channel_start,
    "basemap_dropout_p": args.basemap_dropout_p,
    "basemap_smooth_kernel": args.basemap_smooth_kernel,
    "global_smooth_kernel": args.global_smooth_kernel,  # Separate smooth for global tokens (1=no smooth)
    "basemap_roi_cnn_pool_size": args.basemap_roi_cnn_pool_size,  # CNN pooling size (4 retains more spatial info)
    "basemap_node_hidden_dim": args.basemap_node_hidden_dim,
    "basemap_roi_boundary_aware": bool(args.basemap_roi_boundary_aware),  # Boundary-aware ROI sampling
    "use_basemap_gate": bool(args.use_basemap_gate),  # Gate for adaptive basemap feature injection
    "use_initial_fusion": bool(args.use_initial_fusion),  # Enable initial fusion (0=only per-layer injection)
    
    # Enhanced image-graph fusion parameters
    "local_use_point_channel": bool(args.local_use_point_channel),  # Local ROI includes point channel
    "use_img_layers_when_node_basemap": bool(args.use_img_layers_when_node_basemap),  # Run img layers in node-basemap mode
    "roi_inject_each_layer": bool(args.roi_inject_each_layer),  # Per-layer ROI injection
    "roi_inject_init": args.roi_inject_init,  # Initial alpha for per-layer injection
    
    # NEW: Local ROI as independent img-stream tokens (modality separation)
    "local_roi_as_img_tokens": bool(args.local_roi_as_img_tokens),  # Treat local ROI as img-stream tokens
    "local_roi_in_fusion": bool(args.local_roi_in_fusion),          # If False: local ROI only for edge head
    "local_roi_add_pos": bool(args.local_roi_add_pos),  # Position embedding for node-ROI alignment
    "local_roi_add_type": bool(args.local_roi_add_type),  # Type embedding for local vs global distinction
    
    # ROI-Node Fusion: fuse node features with ROI before fusion layers
    "roi_node_fusion_mode": args.roi_node_fusion_mode,  # 'none' or 'concat_linear_residual'
    "roi_node_fusion_alpha_init": args.roi_node_fusion_alpha_init,  # Initial alpha for fusion residual
    "roi_node_fusion_use_refined": bool(args.roi_node_fusion_use_refined),  # Use refined ROI from out_img[:,:N]
    
    # Ablation: No Global Image Mode
    "encoder_drop_img_tokens": bool(args.encoder_drop_img_tokens),  # Drop img tokens from encoder output
    "use_mean_pool_global_context": bool(args.use_mean_pool_global_context),  # Use mean pooling as global context
    
    # Multi-token ROI mode parameters
    "basemap_roi_multi_tokens": bool(args.basemap_roi_multi_tokens),  # Enable multi-token ROI mode
    "use_roi_scale_embed": bool(args.use_roi_scale_embed),  # Scale embedding for multi-scale tokens
    "roi_read_twice": bool(args.roi_read_twice),  # Read ROI twice per layer
    "basemap_roi_token_grid": args.basemap_roi_token_grid,  # Grid size for flat mode multi-token
})


# Consistency checks
assert env_params['num_objectives'] == model_params['num_objectives'], \
    "num_objectives must match in env and model"

num_objectives = model_params['num_objectives']
in_channels = model_params['in_channels']

if num_objectives == 1:
    # Single objective: in_channels=1 (points only) or in_channels>1 (with basemap)
    if in_channels > 1:
        assert env_params.get('use_basemap', False), \
            f"Single objective with in_channels={in_channels} requires basemap (set use_basemap=True)"
        print(f"Using {in_channels}-channel input: Channel 0=Points, Channel 1+=Basemap")
    else:
        print(f"Using {in_channels}-channel input: Points only (no basemap)")
else:
    # Multi-objective: in_channels must equal num_objectives
    assert in_channels == num_objectives, \
        f"Multi-objective (num_objectives={num_objectives}) requires in_channels={num_objectives}"

optimizer_params = {
    'optimizer': {
        'lr': args.lr, 
        'weight_decay': 1e-6
    },
    'scheduler': {
        'milestones': [180,],
        'gamma': 0.1
    }
}

trainer_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'dec_method': 'WS',  # For single objective, WS is just identity
    'epochs': args.epochs,
    'train_episodes': 100 * 1000,
    'train_batch_size': args.batch_size,
    'random_seed': args.seed,  # Fixed random seed for reproducibility
    
    # Optimality gap validation settings
    'validation_interval': args.validation_interval,  # Validate every N epochs (set to 0 to disable)
    'validation_batch_size': 64,  # Batch size for validation
    'validation_datasets': TEST_DATASETS,  # Use held-out test locations for validation (unseen satellite images)
    
    # Early stopping and best model saving
    'early_stop_patience': args.early_stop_patience,  # Stop if no improvement for N validations (0 to disable)
    'save_best_model': bool(args.save_best_model),  # Save best model based on validation gap
    
    # Edge-aware multi-task training (roadnet supervision)
    'edge_pretrain': {
        'enable': bool(args.edge_pretrain_enable),
        'epochs': args.edge_pretrain_epochs,
    },
    'edge_supervised': {
        'enable': bool(args.edge_sup_enable),
        'weight': args.edge_sup_weight,
        'unreachable_threshold': None,
        'eps': 1e-6,
    },
    'edge_ranking': {
        'enable': bool(args.edge_rank_enable),
        'weight': args.edge_rank_weight,
        'euclid_topk': 10,
        'margin': 0.5,
        'unreachable_threshold': None,
        'eps': 1e-6,
        # Multi-level Hard Negative Mining
        'multilevel': bool(args.edge_rank_multilevel),
        'k_levels': [int(k) for k in args.edge_rank_k_levels.split(',')],
        'level_weights': [float(w) for w in args.edge_rank_level_weights.split(',') if w.strip()] if (args.edge_rank_level_weights and args.edge_rank_level_weights.strip()) else None,
    },

    'logging': {
        'model_save_interval': 5,
        'img_save_interval': 10,
        'log_image_params_1': {
            'json_foldername': 'log_image_style',
            'filename': 'style_tsp_20_single.json'
        },
        'log_image_params_2': {
            'json_foldername': 'log_image_style',
            'filename': 'style_loss_1_single.json'
        },
    },
    'model_load': {
        'enable': False,  # enable loading pre-trained model
        'path': './result/saved_tsp20_single_model',  # directory path of pre-trained model and log files saved.
        'epoch': 1,  # epoch version of pre-trained model to laod.
    },
    
    # Save all command-line arguments for TensorBoard logging
    'cli_args': vars(args),  # Convert argparse.Namespace to dict
}

# Generate logger desc based on dataset and model configuration
def _get_dataset_names():
    """Extract dataset names for logging - use short format to avoid long paths"""
    if env_params.get('use_custom_dataset', False):
        datasets = env_params.get('datasets', [])
        if datasets:
            # Count total locations
            num_datasets = len(datasets)
            
            # Get unique regions from datasets
            regions = set()
            for ds in datasets:
                region = ds.get('region', '')
                if region:
                    region_name = COORD_TO_NAME.get(region, region[:8])
                    regions.add(region_name)
            
            # Create region identifier
            if len(regions) == 1:
                region_id = list(regions)[0]
            elif len(regions) == len(REGION_MAPPING):
                region_id = 'all'
            else:
                # Use abbreviated names for multiple regions
                region_id = '+'.join(sorted(regions)[:3])
                if len(regions) > 3:
                    region_id += f'+{len(regions)-3}more'
            
            return f'{num_datasets}loc_{region_id}'
        return 'custom'
    return 'random'

def _get_auxiliary_training_suffix():
    """Generate suffix based on auxiliary training tasks configuration"""
    aux_parts = []
    
    # Edge-aware auxiliary training tasks
    edge_pretrain = trainer_params.get('edge_pretrain', {})
    edge_supervised = trainer_params.get('edge_supervised', {})
    edge_ranking = trainer_params.get('edge_ranking', {})
    
    if edge_pretrain.get('enable', False):
        aux_parts.append(f"pretrain{edge_pretrain.get('epochs', 0)}ep")
    
    if edge_supervised.get('enable', False):
        weight = edge_supervised.get('weight', 1.0)
        aux_parts.append(f"sup{weight:.1f}")
    
    if edge_ranking.get('enable', False):
        weight = edge_ranking.get('weight', 0.1)
        aux_parts.append(f"rank{weight:.1f}")
    
    # Edge bias status (important for distinguishing experiments)
    use_edge_bias = model_params.get('use_edge_bias', False)
    if use_edge_bias:
        aux_parts.append("bias_on")
    else:
        aux_parts.append("bias_off")
    
    if aux_parts:
        return 'aux_' + '_'.join(aux_parts)
    else:
        return 'no_aux'

def _get_model_config_suffix():
    """Generate suffix based on model configuration for avoiding overwrites"""
    suffix_parts = []
    
    # Basemap configuration & point representation
    use_basemap = env_params.get('use_basemap', False)
    point_style = env_params.get('point_style', 'white_on_black' if use_basemap else 'black_on_white')
    point_dilation = env_params.get('point_dilation', '3x3' if use_basemap else '1x1')
    
    if use_basemap:
        suffix_parts.append(f"ch{model_params['in_channels']}")  # e.g., ch2
        # Point style: white_on_black -> blackW, black_on_white -> whiteB
        if point_style == 'white_on_black':
            style_str = "blackW"  # black background, white points
        else:
            style_str = "whiteB"  # white background, black points
        # Point dilation: 3x3 or 1x1
        dilation_str = point_dilation
        suffix_parts.append(f"{style_str}{dilation_str}")
    else:
        suffix_parts.extend(["no_basemap", "whiteB1px"])  # white background, black points, 1 pixel
    
    # Distance matrix configuration
    if env_params.get('use_distance_matrix', False):
        suffix_parts.append("roadnet")
    else:
        suffix_parts.append("euclidean")
    
    return '_'.join(suffix_parts)

dataset_names = _get_dataset_names()
model_config = _get_model_config_suffix()
auxiliary_config = _get_auxiliary_training_suffix()
logger_desc = f'train__tsp_n20_single_obj_{dataset_names}_{model_config}_{auxiliary_config}'

logger_params = {
    'log_file': {
        'desc': logger_desc,
        'filename': 'run_log'
    }
}

##########################################################################################
# main
def main():
    if DEBUG_MODE:
        _set_debug_mode()

    # Set random seed for reproducibility
    _set_random_seed(trainer_params['random_seed'])

    create_logger(**logger_params)
    _print_config()

    trainer = Trainer(env_params=env_params,
                      model_params=model_params,
                      optimizer_params=optimizer_params,
                      trainer_params=trainer_params)

    copy_all_src(trainer.result_folder)
    
    # Copy the bash script that launched this training (if provided)
    if args.script_path and os.path.exists(args.script_path):
        src_dir = os.path.join(trainer.result_folder, 'src')
        if not os.path.exists(src_dir):
            os.makedirs(src_dir)
        script_name = os.path.basename(args.script_path)
        dst_path = os.path.join(src_dir, script_name)
        shutil.copy(args.script_path, dst_path)
        logging.getLogger('root').info(f'Copied training script: {script_name} -> {dst_path}')

    trainer.run()

def _set_random_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # For deterministic behavior (may affect performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed} for reproducibility")

def _set_debug_mode():
    global trainer_params
    trainer_params['epochs'] = 2
    trainer_params['train_episodes'] = 10
    trainer_params['train_batch_size'] = 4


def _print_config():
    logger = logging.getLogger('root')
    logger.info('DEBUG_MODE: {}'.format(DEBUG_MODE))
    logger.info('USE_CUDA: {}, CUDA_DEVICE_NUM: {}'.format(USE_CUDA, CUDA_DEVICE_NUM))
    [logger.info(f"{g_key}{globals()[g_key]}") for g_key in globals() if g_key.endswith('params')]
    
    # Print TensorBoard command for easy access
    # result_folder is set by create_logger (called before this function)
    result_folder = get_result_folder()
    tensorboard_log_dir = f'{result_folder}/tensorboard'
    logger.info('=' * 80)
    logger.info('TensorBoard Command:')
    logger.info(f'  tensorboard --logdir={tensorboard_log_dir}')
    logger.info('=' * 80)

##########################################################################################

if __name__ == "__main__":
    main()

