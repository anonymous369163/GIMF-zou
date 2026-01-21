#!/usr/bin/env python3
"""
Test trained MOTSP models on optimal solution benchmark.

This script evaluates trained models (with or without basemap) against 
pre-computed optimal solutions and reports detailed performance metrics.

Usage:
    # Test a single model with basemap
    python test_model.py --checkpoint path/to/checkpoint.pt --use_basemap
    
    # Test a single model without basemap
    python test_model.py --checkpoint path/to/checkpoint.pt --no_basemap
    
    # Compare two models (with and without basemap)
    python test_model.py --compare \
        --checkpoint_basemap path/to/with_basemap.pt \
        --checkpoint_no_basemap path/to/without_basemap.pt
    
    # Test using dynamic dataset from regions
    python test_model.py --checkpoint path/to/checkpoint.pt --config basemap_whiteB3x3 \
        --regions hangzhou,shanghai,chongqing,chengdu,xian,shenyang --test_folders 00-03
    
    # Specify GPU
    python test_model.py --checkpoint path/to/checkpoint.pt --gpu 0
"""

import argparse
import os
import sys
import math
import time
import glob

# Path Config
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils

import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from MOTSPEnv import TSPEnv as Env
from MOTSPModel import TSPModel as Model


##########################################################################################
# Region Configuration (Same as training code)
##########################################################################################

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


def build_datasets_from_regions(dataset_root, regions, folder_indices):
    """
    Build DATASETS list by scanning specified regions and folders.
    
    Args:
        dataset_root: Root directory of the dataset (e.g., ../../../MMDataset/Gen_dataset)
        regions: List of region coordinate strings (e.g., ['30.256330_120.159448'])
        folder_indices: List of folder indices to include (e.g., [0, 1, 2, 3])
    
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
            
            # Find npz and basemap files
            npz_files = glob.glob(os.path.join(subfolder, 'distance_dataset_train_*.npz'))
            basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
            
            if not npz_files or not basemap_files:
                print(f"Warning: Missing files in {subfolder}")
                continue
            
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
                'region': region_coord,
            })
    
    return datasets


##########################################################################################
# Legacy Dataset Configuration (for backward compatibility)
##########################################################################################

DATASETS = [
    # Training locations (12 locations used during training) - folders 04-15
    {
        'name': 'loc_30.283276_120.065850',
        'npz_path': '../../../MMDataset/30.256330_120.159448/04_30.283276_120.065850_3000.0/distance_dataset_train_30.283276_120.065850_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/04_30.283276_120.065850_3000.0/mask_prob_30.283276_120.065850_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.283276_120.128249',
        'npz_path': '../../../MMDataset/30.256330_120.159448/05_30.283276_120.128249_3000.0/distance_dataset_train_30.283276_120.128249_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/05_30.283276_120.128249_3000.0/mask_prob_30.283276_120.128249_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.283276_120.190647',
        'npz_path': '../../../MMDataset/30.256330_120.159448/06_30.283276_120.190647_3000.0/distance_dataset_train_30.283276_120.190647_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/06_30.283276_120.190647_3000.0/mask_prob_30.283276_120.190647_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.283276_120.253046',
        'npz_path': '../../../MMDataset/30.256330_120.159448/07_30.283276_120.253046_3000.0/distance_dataset_train_30.283276_120.253046_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/07_30.283276_120.253046_3000.0/mask_prob_30.283276_120.253046_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.229377_120.065850',
        'npz_path': '../../../MMDataset/30.256330_120.159448/08_30.229377_120.065850_3000.0/distance_dataset_train_30.229377_120.065850_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/08_30.229377_120.065850_3000.0/mask_prob_30.229377_120.065850_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.229377_120.128249',
        'npz_path': '../../../MMDataset/30.256330_120.159448/09_30.229377_120.128249_3000.0/distance_dataset_train_30.229377_120.128249_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/09_30.229377_120.128249_3000.0/mask_prob_30.229377_120.128249_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.229377_120.190647',
        'npz_path': '../../../MMDataset/30.256330_120.159448/10_30.229377_120.190647_3000.0/distance_dataset_train_30.229377_120.190647_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/10_30.229377_120.190647_3000.0/mask_prob_30.229377_120.190647_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.229377_120.253046',
        'npz_path': '../../../MMDataset/30.256330_120.159448/11_30.229377_120.253046_3000.0/distance_dataset_train_30.229377_120.253046_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/11_30.229377_120.253046_3000.0/mask_prob_30.229377_120.253046_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.175448_120.065850',
        'npz_path': '../../../MMDataset/30.256330_120.159448/12_30.175448_120.065850_3000.0/distance_dataset_train_30.175448_120.065850_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/12_30.175448_120.065850_3000.0/mask_prob_30.175448_120.065850_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.175448_120.128249',
        'npz_path': '../../../MMDataset/30.256330_120.159448/13_30.175448_120.128249_3000.0/distance_dataset_train_30.175448_120.128249_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/13_30.175448_120.128249_3000.0/mask_prob_30.175448_120.128249_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.175448_120.190647',
        'npz_path': '../../../MMDataset/30.256330_120.159448/14_30.175448_120.190647_3000.0/distance_dataset_train_30.175448_120.190647_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/14_30.175448_120.190647_3000.0/mask_prob_30.175448_120.190647_3000.0_z16.tif',
    },
    {
        'name': 'loc_30.175448_120.253046',
        'npz_path': '../../../MMDataset/30.256330_120.159448/15_30.175448_120.253046_3000.0/distance_dataset_train_30.175448_120.253046_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/15_30.175448_120.253046_3000.0/mask_prob_30.175448_120.253046_3000.0_z16.tif',
    },
    # Test locations (4 unseen locations NOT used during training) - folders 00-03
    {
        'name': 'test_loc_30.337145_120.065850',
        'npz_path': '../../../MMDataset/30.256330_120.159448/00_30.337145_120.065850_3000.0/distance_dataset_train_30.337145_120.065850_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/00_30.337145_120.065850_3000.0/mask_prob_30.337145_120.065850_3000.0_z16.tif',
    },
    {
        'name': 'test_loc_30.337145_120.128249',
        'npz_path': '../../../MMDataset/30.256330_120.159448/01_30.337145_120.128249_3000.0/distance_dataset_train_30.337145_120.128249_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/01_30.337145_120.128249_3000.0/mask_prob_30.337145_120.128249_3000.0_z16.tif',
    },
    {
        'name': 'test_loc_30.337145_120.190647',
        'npz_path': '../../../MMDataset/30.256330_120.159448/02_30.337145_120.190647_3000.0/distance_dataset_train_30.337145_120.190647_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/02_30.337145_120.190647_3000.0/mask_prob_30.337145_120.190647_3000.0_z16.tif',
    },
    {
        'name': 'test_loc_30.337145_120.253046',
        'npz_path': '../../../MMDataset/30.256330_120.159448/03_30.337145_120.253046_3000.0/distance_dataset_train_30.337145_120.253046_3000.0_p20.npz',
        'basemap_path': '../../../MMDataset/30.256330_120.159448/03_30.337145_120.253046_3000.0/mask_prob_30.337145_120.253046_3000.0_z16.tif',
    },
]


##########################################################################################
# Helper Functions
##########################################################################################

def get_env_params(use_basemap=True, point_style=None, point_dilation=None, 
                   basemap_normalize='none', basemap_norm_clip=None, problem_size=20,
                   patch_size=16, pixel_density=56):
    """
    Get environment parameters based on configuration.
    
    Args:
        use_basemap: Whether to use basemap (in_channels=2 if True, 1 if False)
        point_style: 'white_on_black' or 'black_on_white' (default depends on use_basemap)
        point_dilation: '3x3' or '1x1' (default depends on use_basemap)
        basemap_normalize: 'none' or 'zscore' (must match training config!)
        basemap_norm_clip: clip value after zscore (None to disable)
        problem_size: Number of nodes in TSP
        patch_size: Patch size for image tokenization (MUST match training config!)
        pixel_density: Pixel density for image tokenization
    """
    in_channels = 2 if use_basemap else 1
    img_size = math.ceil(problem_size ** (1/2) * pixel_density / patch_size) * patch_size
    
    # Set defaults based on use_basemap if not specified
    if point_style is None:
        point_style = 'white_on_black' if use_basemap else 'black_on_white'
    if point_dilation is None:
        point_dilation = '3x3' if use_basemap else '1x1'
    
    return {
        'problem_size': problem_size,
        'pomo_size': problem_size,
        'num_objectives': 1,
        'use_basemap': use_basemap,
        'point_style': point_style,
        'point_dilation': point_dilation,
        'use_custom_dataset': True,
        'datasets': DATASETS,
        'use_distance_matrix': True,
        'dataset_switch_interval': 10,
        'basemap_dir': 'data',
        'basemap_pattern': 'basemap_{id}.tif',
        'default_basemap_id': '0',
        'img_size': img_size,
        'patch_size': patch_size,
        'in_channels': in_channels,
        # Basemap normalization (must match training config!)
        'basemap_normalize': basemap_normalize,
        'basemap_norm_clip': basemap_norm_clip,
    }


def get_model_params(use_basemap=True, problem_size=20, use_edge_head=False,
                     patch_size=16, pixel_density=56):
    """Get model parameters based on basemap usage and edge head configuration.
    
    Args:
        use_basemap: Whether to use basemap (in_channels=2 if True, 1 if False)
        problem_size: Number of nodes in TSP
        use_edge_head: Whether to use edge prediction head
        patch_size: Patch size for image tokenization (MUST match training config!)
        pixel_density: Pixel density for image tokenization
    """
    in_channels = 2 if use_basemap else 1
    img_size = math.ceil(problem_size ** (1/2) * pixel_density / patch_size) * patch_size
    
    return {
        'embedding_dim': 128,
        'sqrt_embedding_dim': 128**(1/2),
        'encoder_layer_num': 6,
        'qkv_dim': 16,
        'head_num': 8,
        'logit_clipping': 10,
        'ff_hidden_dim': 512,
        'eval_type': 'argmax',
        'hyper_hidden_dim': 256,
        'num_objectives': 1,
        'in_channels': in_channels,
        'patch_size': patch_size,
        'pixel_density': pixel_density,
        'fusion_layer_num': 3,
        'bn_num': 10,
        'bn_img_num': 10,
        'img_size': img_size,
        # Edge-aware auxiliary module (for inference, edge_head doesn't affect output)
        'use_edge_head': use_edge_head,
        'use_edge_bias': False,  # Edge bias disabled during inference
        'edge_head_hidden_dim': 256,
        'edge_head_use_euclid': True,
        'edge_bias_alpha': 1.0,
        'edge_bias_clip': 5.0,
    }


# Pre-defined model configurations
MODEL_CONFIGS = {
    # ======== Baseline (No Basemap) Configurations ========
    'no_basemap': {
        'name': 'No Basemap (黑点白底 1x1)',
        'use_basemap': False,
        'point_style': 'black_on_white',
        'point_dilation': '1x1',
        'basemap_normalize': 'none',  # No basemap, no normalization needed
        'basemap_norm_clip': None,
        'use_edge_head': False,
        'patch_size': 16,
        'pixel_density': 56,
    },
    
    # ======== Basemap Configurations ========
    'basemap_blackW1x1': {
        'name': 'Basemap + 黑点白底 1x1 (ch2_roadnet)',
        'use_basemap': True,
        'point_style': 'black_on_white',
        'point_dilation': '1x1',
        'basemap_normalize': 'none',  # Old models trained without zscore
        'basemap_norm_clip': None,
        'use_edge_head': False,
        'patch_size': 16,
        'pixel_density': 56,
    },
    'basemap_whiteB3x3': {
        'name': 'Basemap + 白点黑底 3x3 (ch2_blackW3x3_zscore)',
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',  # New model trained with zscore normalization
        'basemap_norm_clip': 3.0,
        'use_edge_head': True,  # Edge-aware model with aux supervision
        'patch_size': 16,
        'pixel_density': 56,
    },
    
    # ======== 20260118 Trained Models (旧划分: test=00-03) ========
    # Model 1: With basemap, white_on_black, 3x3 dilation, zscore normalization, edge head
    # Trained with: train_n20_single_obj.sh (old split)
    # Path: result/20260118_170150_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_ch2_blackW3x3_roadnet_aux_sup1.0_rank0.1_bias_off
    'basemap_whiteB3x3_aux': {
        'name': 'Basemap + 白点黑底 3x3 + Aux (ch2_blackW3x3_zscore_aux)',
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
        'use_edge_head': True,  # Model has edge head for aux supervision
        'patch_size': 16,  # 旧模型使用 patch_size=16
        'pixel_density': 56,
    },
    
    # Model 2: No basemap, black_on_white, 1x1, baseline
    # Trained with: train_n20_single_obj_baseline.sh (old split)
    # Path: result/20260118_170101_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_no_basemap_whiteB1px_roadnet_aux_bias_off
    'no_basemap_baseline': {
        'name': 'No Basemap Baseline (黑点白底 1x1, 无Aux)',
        'use_basemap': False,
        'point_style': 'black_on_white',
        'point_dilation': '1x1',
        'basemap_normalize': 'none',
        'basemap_norm_clip': None,
        'use_edge_head': False,  # No edge head in baseline
        'patch_size': 16,
        'pixel_density': 56,
    },
    
    # ======== 20260120 Trained Models (对角线划分: test=00,05,10,15) ========
    # Model 1: With basemap, white_on_black, 3x3 dilation, zscore normalization, edge head
    # Trained with: train_n20_single_obj.sh (diagonal split)
    # Path: result/20260120_173031_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_ch2_blackW3x3_roadnet_aux_sup1.0_rank0.1_bias_off
    # 从训练日志获取的实际参数: patch_size=48, pixel_density=56, img_size=288
    'basemap_whiteB3x3_aux_p48': {
        'name': 'Basemap + 白点黑底 3x3 + Aux (patch48, pd56)',
        'use_basemap': True,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
        'use_edge_head': True,  # Model has edge head for aux supervision
        'patch_size': 48,
        'pixel_density': 56,
    },
    
    # Model 2: No basemap, black_on_white, 1x1, baseline
    # Trained with: train_n20_single_obj_baseline.sh (diagonal split)
    # Path: result/20260120_165712_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_no_basemap_whiteB1px_roadnet_aux_bias_off
    # 从训练日志获取的实际参数: patch_size=48, pixel_density=28, img_size=144 (注意与脚本不同！)
    'no_basemap_baseline_p48_pd28': {
        'name': 'No Basemap Baseline (patch48, pd28)',
        'use_basemap': False,
        'point_style': 'black_on_white',
        'point_dilation': '1x1',
        'basemap_normalize': 'none',
        'basemap_norm_clip': None,
        'use_edge_head': False,  # No edge head in baseline
        'patch_size': 48,  # 实际训练使用48，不是脚本中的16
        'pixel_density': 28,  # 实际训练使用28，不是脚本中的56
    },
}


def load_optimal_solutions(script_dir, datasets_list=None, dataset_names=None):
    """Load pre-computed optimal solutions for all datasets.
    
    This function supports two modes:
    1. Load from separate optimal file (*_optimal_undirected_exact_dp.npz) if exists
    2. Fall back to using tsp_obj_norm from original data file (OR-Tools solution)
    
    Note: OR-Tools solutions are nearly identical to exact DP solutions (gap ~0%),
    so both can be used as optimal baselines.
    
    Args:
        script_dir: Directory of the script for resolving relative paths.
        datasets_list: Optional list of dataset configurations to use (from build_datasets_from_regions).
                      If None, uses the default DATASETS list.
        dataset_names: Optional list of dataset names to filter. If None, load all.
    """
    optimal_data = {}
    source_data = {}
    
    # Use provided datasets_list or fall back to default DATASETS
    if datasets_list is not None:
        datasets_to_load = datasets_list
    else:
        datasets_to_load = DATASETS
    
    # Filter by dataset names if provided
    if dataset_names:
        datasets_to_load = [d for d in datasets_to_load if d['name'] in dataset_names]
        if not datasets_to_load:
            print(f"Warning: No matching datasets found for: {dataset_names}")
            print(f"Available datasets: {[d['name'] for d in (datasets_list or DATASETS)]}")
    
    for ds_config in datasets_to_load:
        name = ds_config['name']
        npz_path = ds_config['npz_path']
        basemap_path = ds_config.get('basemap_path', None)
        
        # Resolve paths - handle both absolute and relative paths
        if os.path.isabs(npz_path):
            source_path = npz_path
        else:
            source_path = os.path.normpath(os.path.join(script_dir, npz_path))
        
        if not os.path.exists(source_path):
            print(f'Warning: Source dataset not found for {name}: {source_path}')
            continue
        
        # Load source data
        src_data = np.load(source_path, allow_pickle=True)
        
        # Check for separate optimal solution file
        base_name = os.path.basename(source_path).replace('.npz', '')
        optimal_path = os.path.join(os.path.dirname(source_path), 
                                    f'{base_name}_optimal_undirected_exact_dp.npz')
        
        if os.path.exists(optimal_path):
            # Load from separate optimal file
            opt_data = np.load(optimal_path, allow_pickle=True)
            sample_indices = opt_data['sample_indices']
            optimal_data[name] = {
                'sample_indices': sample_indices,
                'optimal_tours': opt_data['optimal_tours'],
                'optimal_distances_m': opt_data['optimal_distances_m'],
                'optimal_distances_norm': opt_data['optimal_distances_norm'],
            }
            print(f'Loaded {len(sample_indices)} optimal solutions for {name} (from exact DP file)')
        else:
            # Fall back to using tsp_obj_norm from original data file
            # OR-Tools solutions are nearly identical to exact DP (~0% gap)
            num_samples = len(src_data['tsp_obj_norm'])
            sample_indices = np.arange(num_samples)
            optimal_data[name] = {
                'sample_indices': sample_indices,
                'optimal_tours': src_data['tsp_route_idx'][:, :-1],  # Remove last node (return to depot)
                'optimal_distances_m': src_data['tsp_obj_m'],
                'optimal_distances_norm': src_data['tsp_obj_norm'],
            }
            print(f'Loaded {len(sample_indices)} optimal solutions for {name} (from OR-Tools in data file)')
        
        # Handle basemap path - both absolute and relative paths
        if basemap_path:
            if os.path.isabs(basemap_path):
                resolved_basemap_path = basemap_path
            else:
                resolved_basemap_path = os.path.normpath(os.path.join(script_dir, basemap_path))
        else:
            resolved_basemap_path = None
        
        source_data[name] = {
            'matched_node_norm': src_data['matched_node_norm'][sample_indices],  # 使用匹配到路网的节点坐标
            'undirected_dist_norm': src_data['undirected_dist_norm'][sample_indices],
            'basemap_path': resolved_basemap_path,
        }
    
    return optimal_data, source_data


def evaluate_model(model, env, optimal_data, source_data, batch_size=64, use_basemap=True, 
                   point_style=None, point_dilation=None, device='cpu'):
    """
    Evaluate model on optimal solution test set.
    
    Returns:
        dict: {dataset_name: {'gap_percent': float, 'gap_std': float, 'model_distances': array, ...}}
    """
    model.eval()
    results = {}
    
    with torch.no_grad():
        for dataset_name in optimal_data.keys():
            opt = optimal_data[dataset_name]
            src = source_data[dataset_name]
            
            num_samples = len(opt['sample_indices'])
            
            model_distances = []
            all_gaps = []
            inference_times = []
            
            # Process all samples in batches
            pbar = tqdm(range(0, num_samples, batch_size), 
                       desc=f'Testing {dataset_name}', leave=False)
            
            for start_idx in pbar:
                end_idx = min(start_idx + batch_size, num_samples)
                batch_indices = np.arange(start_idx, end_idx)
                actual_batch_size = len(batch_indices)
                
                # Get batch data (使用匹配到路网的节点坐标，与距离矩阵一致)
                problems = torch.from_numpy(src['matched_node_norm'][batch_indices]).float().to(device)
                dist_matrix = torch.from_numpy(src['undirected_dist_norm'][batch_indices]).float().to(device)
                opt_dist = opt['optimal_distances_norm'][batch_indices]
                basemap_path = src['basemap_path'] if use_basemap else None
                
                # Load problems into environment
                env.load_problems(
                    actual_batch_size, 
                    problems=problems, 
                    distance_matrix=dist_matrix,
                    basemap_path=basemap_path
                )
                
                # Generate preference vector (single objective)
                pref = torch.tensor([1.0]).float().to(device)
                
                # Reset environment
                reset_state, _, _ = env.reset()
                
                # Model forward
                model.decoder.assign(pref)
                model.pre_forward(reset_state)
                
                # POMO Rollout (greedy)
                start_time = time.time()
                state, reward, done = env.pre_step()
                while not done:
                    selected, _ = model(state)
                    state, reward, done = env.step(selected)
                inference_time = time.time() - start_time
                
                # Get best tour distance from POMO
                tour_distances = -reward[:, :, 0]  # (batch, pomo)
                best_distances = tour_distances.min(dim=1).values  # (batch,)
                
                # Calculate gaps for this batch
                batch_model_dist = best_distances.cpu().numpy()
                batch_gaps = (batch_model_dist - opt_dist) / opt_dist * 100
                
                model_distances.extend(batch_model_dist.tolist())
                all_gaps.extend(batch_gaps.tolist())
                inference_times.append(inference_time)
                
                # Update progress bar
                current_gap = np.mean(batch_gaps)
                pbar.set_postfix({'Gap': f'{current_gap:.2f}%'})
            
            # Calculate statistics
            model_distances = np.array(model_distances)
            optimal_distances = opt['optimal_distances_norm']
            all_gaps = np.array(all_gaps)
            
            results[dataset_name] = {
                'gap_percent_mean': np.mean(all_gaps),
                'gap_percent_std': np.std(all_gaps),
                'gap_percent_min': np.min(all_gaps),
                'gap_percent_max': np.max(all_gaps),
                'model_distance_mean': np.mean(model_distances),
                'model_distance_std': np.std(model_distances),
                'optimal_distance_mean': np.mean(optimal_distances),
                'optimal_distance_std': np.std(optimal_distances),
                'num_samples': num_samples,
                'inference_time_total': sum(inference_times),
                'inference_time_per_instance': sum(inference_times) / num_samples,
                'model_distances': model_distances,
                'optimal_distances': optimal_distances,
                'gaps': all_gaps,
            }
    
    model.train()
    return results


def print_results(results, model_name="Model"):
    """Print formatted evaluation results."""
    print(f"\n{'='*70}")
    print(f" {model_name} - Evaluation Results")
    print(f"{'='*70}")
    
    all_gaps = []
    
    for dataset_name, metrics in results.items():
        print(f"\n{dataset_name}:")
        print(f"  Samples: {metrics['num_samples']}")
        print(f"  Gap:     {metrics['gap_percent_mean']:.2f}% ± {metrics['gap_percent_std']:.2f}%")
        print(f"           [Min: {metrics['gap_percent_min']:.2f}%, Max: {metrics['gap_percent_max']:.2f}%]")
        print(f"  Model:   {metrics['model_distance_mean']:.4f} ± {metrics['model_distance_std']:.4f}")
        print(f"  Optimal: {metrics['optimal_distance_mean']:.4f} ± {metrics['optimal_distance_std']:.4f}")
        print(f"  Time:    {metrics['inference_time_per_instance']*1000:.2f} ms/instance")
        
        all_gaps.extend(metrics['gaps'].tolist())
    
    all_gaps = np.array(all_gaps)
    print(f"\n{'─'*70}")
    print(f"Overall Average Gap: {np.mean(all_gaps):.2f}% ± {np.std(all_gaps):.2f}%")
    print(f"{'='*70}")
    
    return np.mean(all_gaps)


def print_comparison(results_basemap, results_no_basemap):
    """Print comparison between two models."""
    print(f"\n{'='*80}")
    print(f" Model Comparison: With Basemap vs Without Basemap")
    print(f"{'='*80}")
    
    print(f"\n{'Dataset':<12} {'With Basemap':<20} {'Without Basemap':<20} {'Improvement':<15}")
    print(f"{'─'*80}")
    
    improvements = []
    
    for dataset_name in results_basemap.keys():
        gap_with = results_basemap[dataset_name]['gap_percent_mean']
        gap_without = results_no_basemap[dataset_name]['gap_percent_mean']
        improvement = gap_without - gap_with  # Positive means basemap is better
        
        print(f"{dataset_name:<12} {gap_with:>6.2f}% ± {results_basemap[dataset_name]['gap_percent_std']:<6.2f}  "
              f"{gap_without:>6.2f}% ± {results_no_basemap[dataset_name]['gap_percent_std']:<6.2f}  "
              f"{improvement:>+.2f}%")
        
        improvements.append(improvement)
    
    avg_improvement = np.mean(improvements)
    print(f"{'─'*80}")
    print(f"{'Average':<12} {np.mean([r['gap_percent_mean'] for r in results_basemap.values()]):>6.2f}%          "
          f"     {np.mean([r['gap_percent_mean'] for r in results_no_basemap.values()]):>6.2f}%          "
          f"     {avg_improvement:>+.2f}%")
    print(f"{'='*80}")
    
    if avg_improvement > 0:
        print(f"\n✓ Model WITH basemap performs better by {avg_improvement:.2f}% on average")
    elif avg_improvement < 0:
        print(f"\n✓ Model WITHOUT basemap performs better by {-avg_improvement:.2f}% on average")
    else:
        print(f"\n✓ Both models perform equally")


def test_single_model(checkpoint_path, config_name, gpu, batch_size, 
                      datasets_list=None, dataset_names=None):
    """
    Test a single model with specified configuration.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_name: Configuration name from MODEL_CONFIGS or dict with config
        gpu: GPU device number (-1 for CPU)
        batch_size: Batch size for evaluation
        datasets_list: Optional list of dataset configurations (from build_datasets_from_regions)
        dataset_names: Optional list of dataset names to evaluate on
    """
    # Get configuration
    if isinstance(config_name, str):
        if config_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown config: {config_name}. Available: {list(MODEL_CONFIGS.keys())}")
        config = MODEL_CONFIGS[config_name]
    else:
        config = config_name
    
    use_basemap = config['use_basemap']
    point_style = config.get('point_style')
    point_dilation = config.get('point_dilation')
    basemap_normalize = config.get('basemap_normalize', 'none')
    basemap_norm_clip = config.get('basemap_norm_clip', None)
    use_edge_head = config.get('use_edge_head', False)
    patch_size = config.get('patch_size', 16)
    pixel_density = config.get('pixel_density', 56)
    model_name = config.get('name', f"Model ({config_name})")
    
    # Setup device
    if gpu >= 0 and torch.cuda.is_available():
        device = torch.device('cuda', gpu)
        torch.cuda.set_device(gpu)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        print(f"Using GPU: {gpu}")
    else:
        device = torch.device('cpu')
        torch.set_default_tensor_type('torch.FloatTensor')
        print("Using CPU")
    
    # Load model
    print(f"\nLoading model from: {checkpoint_path}")
    print(f"Configuration: {model_name}")
    print(f"  use_basemap: {use_basemap}")
    print(f"  point_style: {point_style}")
    print(f"  point_dilation: {point_dilation}")
    print(f"  basemap_normalize: {basemap_normalize}")
    print(f"  use_edge_head: {use_edge_head}")
    print(f"  patch_size: {patch_size}")
    print(f"  pixel_density: {pixel_density}")
    
    env_params = get_env_params(
        use_basemap=use_basemap,
        point_style=point_style,
        point_dilation=point_dilation,
        basemap_normalize=basemap_normalize,
        basemap_norm_clip=basemap_norm_clip,
        patch_size=patch_size,
        pixel_density=pixel_density
    )
    model_params = get_model_params(use_basemap=use_basemap, use_edge_head=use_edge_head,
                                    patch_size=patch_size, pixel_density=pixel_density)
    
    model = Model(**model_params)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # Use strict=False to ignore extra keys like edge_head from aux_pretrain models
    load_result = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    if load_result.unexpected_keys:
        print(f"  Note: Ignoring unexpected keys (aux pretrain layers): {load_result.unexpected_keys}")
    if load_result.missing_keys:
        print(f"  Note: Missing keys (will use random init): {load_result.missing_keys}")
    model.to(device)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create environment
    env = Env(**env_params)
    
    # Load optimal solutions
    script_dir = os.path.dirname(os.path.abspath(__file__))
    optimal_data, source_data = load_optimal_solutions(
        script_dir, 
        datasets_list=datasets_list,
        dataset_names=dataset_names
    )
    
    if not optimal_data:
        print("Error: No optimal solution data found. Run solve_optimal_ortools.py first.")
        return None
    
    # Evaluate
    print("\nEvaluating model...")
    results = evaluate_model(
        model, env, optimal_data, source_data,
        batch_size=batch_size,
        use_basemap=use_basemap,
        point_style=point_style,
        point_dilation=point_dilation,
        device=device
    )
    
    # Print results
    avg_gap = print_results(results, model_name)
    
    return results, avg_gap


def compare_models(checkpoint_basemap, checkpoint_no_basemap, gpu, batch_size, 
                   datasets_list=None, dataset_names=None):
    """Compare two models: with and without basemap (legacy function)."""
    # Use the new test_multiple_models function
    checkpoints = {
        'basemap_whiteB3x3': checkpoint_basemap,
        'no_basemap': checkpoint_no_basemap,
    }
    return test_multiple_models(checkpoints, gpu, batch_size, 
                                datasets_list=datasets_list, dataset_names=dataset_names)


def test_multiple_models(checkpoints, gpu, batch_size, datasets_list=None, dataset_names=None):
    """
    Test multiple models with different configurations.
    
    Args:
        checkpoints: Dict of {config_name: checkpoint_path}
        gpu: GPU device number (-1 for CPU)
        batch_size: Batch size for evaluation
        datasets_list: Optional list of dataset configurations (from build_datasets_from_regions)
        dataset_names: Optional list of dataset names to evaluate on
    
    Returns:
        Dict of {config_name: results}
    """
    # Setup device
    if gpu >= 0 and torch.cuda.is_available():
        device = torch.device('cuda', gpu)
        torch.cuda.set_device(gpu)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        print(f"Using GPU: {gpu}")
    else:
        device = torch.device('cpu')
        torch.set_default_tensor_type('torch.FloatTensor')
        print("Using CPU")
    
    # Load optimal solutions
    script_dir = os.path.dirname(os.path.abspath(__file__))
    optimal_data, source_data = load_optimal_solutions(
        script_dir, 
        datasets_list=datasets_list,
        dataset_names=dataset_names
    )
    
    if not optimal_data:
        print("Error: No optimal solution data found. Run solve_optimal_ortools.py first.")
        return
    
    all_results = {}
    
    for config_name, checkpoint_path in checkpoints.items():
        if config_name not in MODEL_CONFIGS:
            print(f"Warning: Unknown config '{config_name}', skipping")
            continue
        
        config = MODEL_CONFIGS[config_name]
        use_basemap = config['use_basemap']
        point_style = config.get('point_style')
        point_dilation = config.get('point_dilation')
        basemap_normalize = config.get('basemap_normalize', 'none')
        basemap_norm_clip = config.get('basemap_norm_clip', None)
        use_edge_head = config.get('use_edge_head', False)
        patch_size = config.get('patch_size', 16)
        pixel_density = config.get('pixel_density', 56)
        model_name = config['name']
        
        print(f"\n{'='*70}")
        print(f"Testing: {model_name}")
        print(f"{'='*70}")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Config: use_basemap={use_basemap}, point_style={point_style}, point_dilation={point_dilation}")
        print(f"        basemap_normalize={basemap_normalize}, use_edge_head={use_edge_head}")
        print(f"        patch_size={patch_size}, pixel_density={pixel_density}")
        
        env_params = get_env_params(
            use_basemap=use_basemap,
            point_style=point_style,
            point_dilation=point_dilation,
            basemap_normalize=basemap_normalize,
            basemap_norm_clip=basemap_norm_clip,
            patch_size=patch_size,
            pixel_density=pixel_density
        )
        model_params = get_model_params(use_basemap=use_basemap, use_edge_head=use_edge_head,
                                        patch_size=patch_size, pixel_density=pixel_density)
        
        model = Model(**model_params)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        # Use strict=False to ignore extra keys like edge_head from aux_pretrain models
        load_result = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if load_result.unexpected_keys:
            print(f"  Note: Ignoring unexpected keys (aux pretrain layers): {load_result.unexpected_keys}")
        if load_result.missing_keys:
            print(f"  Note: Missing keys (will use random init): {load_result.missing_keys}")
        model.to(device)
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        
        env = Env(**env_params)
        
        print("\nEvaluating...")
        results = evaluate_model(
            model, env, optimal_data, source_data,
            batch_size=batch_size,
            use_basemap=use_basemap,
            point_style=point_style,
            point_dilation=point_dilation,
            device=device
        )
        
        all_results[config_name] = results
        
        # Clean up
        del model, env
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Print individual results
    for config_name, results in all_results.items():
        model_name = MODEL_CONFIGS[config_name]['name']
        print_results(results, model_name)
    
    # Print comparison table
    print_multi_comparison(all_results)
    
    return all_results


def print_multi_comparison(all_results):
    """Print comparison table for multiple models."""
    if len(all_results) < 2:
        return
    
    print(f"\n{'='*100}")
    print(f" Multi-Model Comparison")
    print(f"{'='*100}")
    
    # Get dataset names
    first_results = list(all_results.values())[0]
    dataset_names = list(first_results.keys())
    
    # Header
    header = f"{'Dataset':<12}"
    for config_name in all_results.keys():
        model_name = MODEL_CONFIGS[config_name]['name']
        # Truncate model name if too long
        short_name = model_name[:20] if len(model_name) > 20 else model_name
        header += f" {short_name:<22}"
    print(header)
    print(f"{'─'*100}")
    
    # Data rows
    for dataset_name in dataset_names:
        row = f"{dataset_name:<12}"
        for config_name, results in all_results.items():
            gap = results[dataset_name]['gap_percent_mean']
            std = results[dataset_name]['gap_percent_std']
            row += f" {gap:>6.2f}% ± {std:<6.2f}      "
        print(row)
    
    # Average row
    print(f"{'─'*100}")
    row = f"{'Average':<12}"
    avg_gaps = []
    for config_name, results in all_results.items():
        avg_gap = np.mean([r['gap_percent_mean'] for r in results.values()])
        avg_gaps.append((config_name, avg_gap))
        row += f" {avg_gap:>6.2f}%                  "
    print(row)
    print(f"{'='*100}")
    
    # Find best model
    best_config, best_gap = min(avg_gaps, key=lambda x: x[1])
    best_name = MODEL_CONFIGS[best_config]['name']
    print(f"\n✓ Best Model: {best_name} with average gap {best_gap:.2f}%")


def save_results(all_results, output_path, metadata=None):
    """
    Save test results to JSON file for later visualization.
    
    Args:
        all_results: Dict of {config_name: {dataset_name: results}}
        output_path: Path to save the results
        metadata: Optional dict with additional metadata (regions, folders, etc.)
    """
    import json
    from datetime import datetime
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_results = {}
    for config_name, results in all_results.items():
        serializable_results[config_name] = {}
        for dataset_name, metrics in results.items():
            serializable_results[config_name][dataset_name] = {
                'gap_percent_mean': float(metrics['gap_percent_mean']),
                'gap_percent_std': float(metrics['gap_percent_std']),
                'gap_percent_min': float(metrics['gap_percent_min']),
                'gap_percent_max': float(metrics['gap_percent_max']),
                'model_distance_mean': float(metrics['model_distance_mean']),
                'model_distance_std': float(metrics['model_distance_std']),
                'optimal_distance_mean': float(metrics['optimal_distance_mean']),
                'optimal_distance_std': float(metrics['optimal_distance_std']),
                'num_samples': int(metrics['num_samples']),
                'inference_time_per_instance': float(metrics['inference_time_per_instance']),
                # Store individual sample data
                'model_distances': metrics['model_distances'].tolist(),
                'optimal_distances': metrics['optimal_distances'].tolist(),
                'gaps': metrics['gaps'].tolist(),
            }
    
    # Build output data
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'results': serializable_results,
        'model_configs': {
            config_name: {
                'name': MODEL_CONFIGS[config_name]['name'],
                'use_basemap': MODEL_CONFIGS[config_name]['use_basemap'],
                'point_style': MODEL_CONFIGS[config_name]['point_style'],
                'point_dilation': MODEL_CONFIGS[config_name]['point_dilation'],
                'patch_size': MODEL_CONFIGS[config_name].get('patch_size', 16),
                'pixel_density': MODEL_CONFIGS[config_name].get('pixel_density', 56),
            } for config_name in all_results.keys()
        }
    }
    
    if metadata:
        output_data['metadata'] = metadata
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Test trained MOTSP models on optimal solution benchmark',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test a single model with specific config
  python test_model.py --checkpoint path/to/checkpoint.pt --config basemap_whiteB3x3
  
  # Test a single model without basemap
  python test_model.py --checkpoint path/to/checkpoint.pt --config no_basemap
  
  # Test using dynamic dataset from multiple regions (same as training)
  python test_model.py --checkpoint path/to/checkpoint.pt --config basemap_whiteB3x3_aux \\
      --regions hangzhou,shanghai,chongqing,chengdu,xian,shenyang --test_folders 00-03
  
  # Compare two models (legacy)
  python test_model.py --compare \\
      --checkpoint_basemap path/to/with_basemap.pt \\
      --checkpoint_no_basemap path/to/without_basemap.pt
  
  # Test multiple models with different configurations
  python test_model.py --test_all \\
      --ckpt_no_basemap path/to/no_basemap.pt \\
      --ckpt_basemap_white_3x3 path/to/ch2_blackW3x3.pt \\
      --regions hangzhou,shanghai,chongqing,chengdu,xian,shenyang --test_folders 00-03
        
Available configurations:
  - no_basemap:           No basemap, black points on white bg, 1x1, patch_size=16
  - no_basemap_baseline:  No basemap baseline (same as no_basemap, for 20260118 models)
  - basemap_blackW1x1:    Basemap + black points on white bg, 1x1  (ch2_roadnet)
  - basemap_whiteB3x3:    Basemap + white points on black bg, 3x3  (ch2_blackW3x3)
  - basemap_whiteB3x3_aux: Basemap + white points + 3x3 + aux (for 20260118 models, patch_size=16)
  
  # 20260120 models (对角线划分, 参数从训练日志获取)
  - basemap_whiteB3x3_aux_p48:    Basemap + white + 3x3 + aux (patch=48, pd=56)
  - no_basemap_baseline_p48_pd28: No basemap baseline (patch=48, pd=28)

Available regions:
  hangzhou, shanghai, chongqing, chengdu, lasa, xian, shenyang, hegang, all
        """
    )
    
    # Mode selection
    parser.add_argument('--compare', action='store_true',
                        help='Compare two models (with and without basemap) - legacy mode')
    parser.add_argument('--test_all', action='store_true',
                        help='Test multiple models with different configurations')
    
    # Single model testing
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint for single model testing')
    parser.add_argument('--config', type=str, default=None,
                        choices=list(MODEL_CONFIGS.keys()),
                        help='Model configuration (default: auto-detect from checkpoint name)')
    
    # Legacy comparison mode
    parser.add_argument('--checkpoint_basemap', type=str, default=None,
                        help='Path to model checkpoint WITH basemap (legacy)')
    parser.add_argument('--checkpoint_no_basemap', type=str, default=None,
                        help='Path to model checkpoint WITHOUT basemap (legacy)')
    
    # Multi-model testing
    parser.add_argument('--ckpt_no_basemap', type=str, default=None,
                        help='Checkpoint for no_basemap model')
    parser.add_argument('--ckpt_basemap_black_1x1', type=str, default=None,
                        help='Checkpoint for basemap + black points + 1x1 model')
    parser.add_argument('--ckpt_basemap_white_3x3', type=str, default=None,
                        help='Checkpoint for basemap + white points + 3x3 model')
    
    # Dynamic dataset configuration (same as training)
    parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset',
                        help='Root directory of dataset (default: ../../../MMDataset/Gen_dataset)')
    parser.add_argument('--regions', type=str, default=None,
                        help='Comma-separated list of regions to test. Options: hangzhou, shanghai, chongqing, chengdu, lasa, xian, shenyang, hegang, all')
    parser.add_argument('--test_folders', type=str, default='00-03',
                        help='Test folder range, e.g., "00-03" means folders 00 to 03 (default: 00-03)')
    
    # Common options
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device number (default: 0, use -1 for CPU)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for evaluation (default: 64)')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                        help='Specific dataset names to evaluate (default: all)')
    
    # Output options
    parser.add_argument('--save_results', type=str, default=None,
                        help='Path to save results JSON file (e.g., results/test_results.json)')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results (default: results)')
    
    args = parser.parse_args()
    
    # Build dynamic datasets if regions are specified
    datasets_list = None
    if args.regions:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_root = os.path.normpath(os.path.join(script_dir, args.dataset_root))
        
        selected_regions = get_selected_regions(args.regions)
        test_folder_indices = parse_folder_range(args.test_folders)
        
        datasets_list = build_datasets_from_regions(
            dataset_root=dataset_root,
            regions=selected_regions,
            folder_indices=test_folder_indices
        )
        
        print(f"\n{'='*60}")
        print(f"Test Dataset Configuration:")
        print(f"  Dataset root: {dataset_root}")
        print(f"  Selected regions: {args.regions}")
        print(f"  Regions resolved: {[COORD_TO_NAME.get(r, r) for r in selected_regions]}")
        print(f"  Test folders: {args.test_folders} -> {test_folder_indices}")
        print(f"  Total test locations: {len(datasets_list)}")
        if datasets_list:
            print(f"  Sample dataset entry: {datasets_list[0]['name']}")
        print(f"{'='*60}\n")
        
        if not datasets_list:
            parser.error(f"No datasets found for regions={args.regions}, folders={args.test_folders}")
    
    if args.test_all:
        # Test multiple models
        checkpoints = {}
        if args.ckpt_no_basemap:
            # Auto-detect config type
            if 'baseline' in args.ckpt_no_basemap.lower():
                checkpoints['no_basemap_baseline'] = args.ckpt_no_basemap
            else:
                checkpoints['no_basemap'] = args.ckpt_no_basemap
        if args.ckpt_basemap_black_1x1:
            checkpoints['basemap_blackW1x1'] = args.ckpt_basemap_black_1x1
        if args.ckpt_basemap_white_3x3:
            # Auto-detect if it's aux model
            if 'aux' in args.ckpt_basemap_white_3x3.lower():
                checkpoints['basemap_whiteB3x3_aux'] = args.ckpt_basemap_white_3x3
            else:
                checkpoints['basemap_whiteB3x3'] = args.ckpt_basemap_white_3x3
        
        if len(checkpoints) < 1:
            parser.error("--test_all requires at least 1 checkpoint")
        
        all_results = test_multiple_models(checkpoints, args.gpu, args.batch_size, 
                            datasets_list=datasets_list, dataset_names=args.datasets)
        
        # Save results if requested
        if args.save_results and all_results:
            metadata = {
                'regions': args.regions,
                'test_folders': args.test_folders,
                'batch_size': args.batch_size,
                'checkpoints': checkpoints,
            }
            save_results(all_results, args.save_results, metadata)
    
    elif args.compare:
        # Legacy comparison mode
        if not args.checkpoint_basemap or not args.checkpoint_no_basemap:
            parser.error("--compare requires both --checkpoint_basemap and --checkpoint_no_basemap")
        
        compare_models(
            args.checkpoint_basemap,
            args.checkpoint_no_basemap,
            args.gpu,
            args.batch_size,
            datasets_list=datasets_list,
            dataset_names=args.datasets
        )
    else:
        # Single model testing
        if not args.checkpoint:
            parser.error("Please provide --checkpoint for single model testing")
        
        # Auto-detect config from checkpoint name if not specified
        config = args.config
        if config is None:
            checkpoint_name = args.checkpoint.lower()
            if 'no_basemap' in checkpoint_name:
                if 'baseline' in checkpoint_name or 'aux_bias_off' in checkpoint_name:
                    config = 'no_basemap_baseline'
                else:
                    config = 'no_basemap'
            elif 'blackw3x3' in checkpoint_name or 'black_w3x3' in checkpoint_name:
                if 'aux' in checkpoint_name:
                    config = 'basemap_whiteB3x3_aux'
                else:
                    config = 'basemap_whiteB3x3'
            elif 'ch2' in checkpoint_name:
                # ch2 with blackW3x3 and aux
                if 'blackw3x3' in checkpoint_name or 'black_w3x3' in checkpoint_name:
                    config = 'basemap_whiteB3x3_aux'
                else:
                    # Default ch2 without blackW3x3 is black points 1x1
                    config = 'basemap_blackW1x1'
            else:
                print("Warning: Could not auto-detect config, defaulting to basemap_whiteB3x3")
                config = 'basemap_whiteB3x3'
            print(f"Auto-detected config: {config}")
        
        test_single_model(
            args.checkpoint,
            config,
            args.gpu,
            args.batch_size,
            datasets_list=datasets_list,
            dataset_names=args.datasets
        )


if __name__ == "__main__":
    main()
