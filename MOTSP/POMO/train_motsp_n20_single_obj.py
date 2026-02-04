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
parser.add_argument('--dataset_root', type=str, default='../../../MMDataset/Gen_dataset_V2/Gen_dataset',
                    help='Root directory of dataset (default: ../../../MMDataset/Gen_dataset_V2/Gen_dataset)')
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
parser.add_argument('--point_style', type=str, default='white_on_black', 
                    choices=['white_on_black', 'black_on_white'], help='Point representation style')
parser.add_argument('--point_dilation', type=str, default='3x3', 
                    choices=['3x3', '1x1'], help='Point dilation size')
parser.add_argument('--use_distance_matrix', type=int, default=1, help='Use roadnet distance matrix (default: 1)')
parser.add_argument('--multimodal_augment', type=int, default=1, 
                    help='Enable multimodal augmentation: synchronized random transforms on coords and satdino (default: 1)')

# Cost-map auxiliary supervision (GT=roadnet_*.png), Vision stream from SatDINO fmap (no GT basemap in input)
parser.add_argument('--costmap_aux_enable', type=int, default=1,
                    help='Enable cost-map auxiliary loss using roadnet_*.png GT (default: 1)')
parser.add_argument('--lambda_costmap', type=float, default=1.0,
                    help='Weight for cost-map auxiliary loss (default: 1.0)')
parser.add_argument('--lambda_decay', type=str, default='none',
                    choices=['none', 'cosine', 'linear', 'exponential', 'step'],
                    help='Decay schedule for lambda_costmap: none, cosine, linear, exponential, step (default: none)')
parser.add_argument('--lambda_min', type=float, default=0.001,
                    help='Minimum lambda value after decay (default: 0.001)')
parser.add_argument('--lambda_warmup_epochs', type=int, default=0,
                    help='Warmup epochs: gradually increase lambda from 0 to lambda_costmap (default: 0)')

# Model settings
parser.add_argument('--encoder_layer_num', type=int, default=6, help='Number of encoder layers (default: 6)')
parser.add_argument('--fusion_layer_num', type=int, default=3, help='Number of fusion layers (default: 3). Set to 0 if not using global tokens')
parser.add_argument('--patch_size', type=int, default=42, help='Patch size for image tokenization (default: 42). Ignored if adaptive_patch_size=1')
parser.add_argument('--pixel_density', type=int, default=56, help='Pixel density for image tokenization (default: 56, larger=finer image)')
parser.add_argument('--adaptive_patch_size', type=int, default=1, help='Enable adaptive patch size to maintain fixed number of patches (default: 1)')
parser.add_argument('--target_patches_per_dim', type=int, default=6, help='Target patches per dimension when adaptive (default: 6, means 6x6=36 patches)')
parser.add_argument('--use_edge_head', type=int, default=1, help='Enable edge prediction head (default: 1)')
parser.add_argument('--use_edge_bias', type=int, default=0, help='Enable edge bias in decoder (default: 0, 不影响路径选择)')
# 方案B: 距离矩阵注入到Encoder
parser.add_argument('--use_distance_in_encoder', type=int, default=0,
                    help='Enable distance matrix injection into encoder embedding (方案B: 将路网距离矩阵注入到encoder embedding, default: 0)')
parser.add_argument('--distance_use_stats', type=int, default=1,
                    help='Use statistical features (mean/min/max) instead of full distance matrix (default: 1, more stable)')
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
parser.add_argument('--edge_sup_enable', type=int, default=0, help='Enable edge supervised loss (default: 0)')
parser.add_argument('--edge_sup_weight', type=float, default=1.0, help='Edge supervised loss weight (default: 1.0)')

# Symmetry loss
parser.add_argument('--edge_sym_enable', type=int, default=0, help='Enable symmetry consistency loss (default: 0)')
parser.add_argument('--edge_sym_weight', type=float, default=0.1, help='Symmetry loss weight (default: 0.1)')

# NEW: Corridor Sampling for Edge Prediction
parser.add_argument('--edge_head_use_corridor', type=int, default=0, help='Enable corridor sampling in edge head (default: 0)')
parser.add_argument('--edge_head_corridor_dim', type=int, default=128, help='Corridor embedding dimension (default: 128)')
parser.add_argument('--edge_head_corridor_samples', type=int, default=8, help='Number of sample points along each edge (default: 8)')
parser.add_argument('--edge_head_corridor_use_attention', type=int, default=1, help='Use attention pooling (1) or mean pooling (0) (default: 1)')

# NEW: Three-Branch Fusion Architecture
parser.add_argument('--use_three_branch_fusion', type=int, default=0, help='Enable three-branch fusion (default: 0)')
parser.add_argument('--three_branch_road_channels', type=int, default=1, help='Road segmentation input channels (default: 1)')
parser.add_argument('--three_branch_node_channels', type=int, default=1, help='Node heatmap input channels (default: 1)')
parser.add_argument('--three_branch_dim', type=int, default=64, help='CNN branch hidden dimension (default: 64)')
parser.add_argument('--three_branch_fusion_dim', type=int, default=128, help='Fused feature map dimension (default: 128)')
parser.add_argument('--three_branch_fusion_resolution', type=int, default=56, 
                    help='Intermediate spatial resolution for fusion (default: 56, memory optimization)')
parser.add_argument('--use_film_fusion', type=int, default=0, help='Use FiLM modulation instead of concat fusion (default: 0)')
parser.add_argument('--use_node_branch', type=int, default=1, 
                    help='Enable node branch in three-branch fusion (default: 1, set 0 to disable)')

# Ablation: No Global Image Mode (消融实验配置)
parser.add_argument('--encoder_drop_img_tokens', type=int, default=0,
                    help='Drop img tokens from encoder output, only return node tokens (0=keep, 1=drop, default: 0)')
parser.add_argument('--use_mean_pool_global_context', type=int, default=0,
                    help='Use mean pooling of node embeddings as global context in decoder (0=off, 1=on, default: 0)')

# SatDINO Global Context: precomputed cls_token embedding from satellite imagery
parser.add_argument('--use_satdino_global', type=int, default=0,
                    help='Use precomputed SatDINO cls_token as global context in decoder (0=off, 1=on, default: 0)')

# SatDINO Precomputed Features (推荐): 使用离线预计算的 SatDINO 特征
# 需要先运行 precompute_satdino_embeddings.py 生成 satdino_emb_*.npy 和 satdino_fmap_*.npy
parser.add_argument('--use_precomputed_satdino', type=int, default=0,
                    help='Use precomputed SatDINO spatial feature map [384, 14, 14] for corridor sampling and three-branch fusion '
                         '(0=off, 1=on, default: 0). Requires running precompute_satdino_embeddings.py first.')

# SatDINO Backbone (实时): 运行 SatDINO backbone 实时提取特征 (需要更多显存)
parser.add_argument('--pretrained_satdino', type=int, default=0,
                    help='Use pretrained SatDINO backbone for real-time image encoding (0=off, 1=on, default: 0). '
                         'NOT recommended - use --use_precomputed_satdino instead for efficiency.')
parser.add_argument('--satdino_ckpt_path', type=str, 
                    default='../../../SatDINO/SatDINO-main/checkpoints/satdino-vit_small-16.pth',
                    help='Path to SatDINO checkpoint (only used when pretrained_satdino=1)')

# Script path for saving the training script to result folder
parser.add_argument('--script_path', type=str, default=None,
                    help='Path to the bash script that launched this training (will be copied to result/src/)')

# ------------------------------------------------------------
# Teacher -> Student Distillation (optional)
# ------------------------------------------------------------
parser.add_argument('--distill_enable', type=int, default=0,
                    help='Enable teacher->student distillation (default: 0)')
parser.add_argument('--distill_teacher_ckpt_path', type=str, default='',
                    help='Teacher checkpoint path (checkpoint_motsp-*.pt). Required when distill_enable=1')
parser.add_argument('--distill_lambda', type=float, default=0.1,
                    help='Weight for distillation loss (default: 0.1)')
parser.add_argument('--distill_loss_type', type=str, default='mse', choices=['mse', 'cosine', 'rel_mse'],
                    help='Distillation loss type: mse | cosine | rel_mse (default: mse)')
parser.add_argument('--distill_scope', type=str, default='node', choices=['node', 'all'],
                    help='Which tokens to distill: node (default) or all (node+img tokens)')
parser.add_argument('--distill_normalize', type=int, default=1,
                    help='L2-normalize embeddings before distillation loss (default: 1)')
parser.add_argument('--distill_apply_in_pretrain', type=int, default=0,
                    help='Apply distillation also in edge-only pretrain stage (default: 0)')
parser.add_argument('--distill_teacher_use_distance_in_encoder', type=int, default=1,
                    help='Force teacher use_distance_in_encoder (default: 1). Set 0 to load a non-distance teacher.')
parser.add_argument('--distill_teacher_distance_use_stats', type=int, default=-1,
                    help='Override teacher distance_use_stats: -1=inherit student, 0/1 to force (default: -1)')

args = parser.parse_args()

##########################################################################################
# Region name to coordinate mapping
# 2024-01 更新: 支持 Gen_dataset_V1 (29个城市)
# 注意: 使用 "all" 会自动扫描数据集目录，推荐使用 "all" 而不是手动指定城市名
REGION_MAPPING = {
    # Gen_dataset_V1 中的 29 个城市 (按纬度从南到北排序)
    'haikou': '19.940688_110.276704',      # 海口
    'nanning': '22.823258_108.374618',     # 南宁
    'guangzhou': '23.203150_113.352068',   # 广州
    'kunming': '24.984335_102.683337',     # 昆明
    'fuzhou': '26.062311_119.304663',      # 福州
    'guiyang': '26.592264_106.671947',     # 贵阳
    'changsha': '28.196750_112.977367',    # 长沙
    'chongqing': '29.558731_106.522964',   # 重庆
    'lasa': '29.657377_91.117333',         # 拉萨
    'hangzhou': '30.256330_120.159448',    # 杭州
    'wuhan': '30.596069_114.297691',       # 武汉
    'chengdu': '30.657398_104.065859',     # 成都
    'shanghai': '31.240186_121.496062',    # 上海
    'hefei': '31.844155_117.280057',       # 合肥
    'xian': '34.269888_108.947180',        # 西安
    'zhengzhou': '34.746600_113.625300',   # 郑州
    'lanzhou': '36.085171_103.709368',     # 兰州
    'xining': '36.628353_101.765799',      # 西宁
    'jinan': '36.675109_117.022236',       # 济南
    'taiyuan': '37.849791_112.548392',     # 太原
    'shijiazhuang': '38.042805_114.514893', # 石家庄
    'yinchuan': '38.484236_106.226103',    # 银川
    'tianjin': '39.132612_117.199202',     # 天津
    'beijing': '39.906357_116.391299',     # 北京
    'hohhot': '40.801862_111.680011',      # 呼和浩特
    'shenyang': '41.796906_123.410659',    # 沈阳
    'urumqi': '43.858585_87.577676',       # 乌鲁木齐
    'changchun': '43.887200_125.320755',   # 长春
    'harbin': '45.750000_126.633331',      # 哈尔滨
    
    # 注意: hegang (鹤岗) 只在旧数据集 Gen_dataset 中存在，新数据集中没有
    # 'hegang': '47.332394_130.278898',    # 鹤岗 (仅旧数据集)
}

# Reverse mapping for display
COORD_TO_NAME = {v: k for k, v in REGION_MAPPING.items()}

def get_all_regions_from_dataset(dataset_root):
    """Scan dataset directory to get all available region coordinates."""
    if not os.path.exists(dataset_root):
        return []
    regions = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        # Check if it's a directory and looks like a coordinate (contains underscore and numbers)
        if os.path.isdir(item_path) and '_' in item and item.replace('.', '').replace('_', '').replace('-', '').isdigit():
            regions.append(item)
    return sorted(regions)

def parse_folder_range(range_str):
    """Parse folder range string like '04-15' to list of folder indices"""
    if '-' in range_str:
        start, end = range_str.split('-')
        return list(range(int(start), int(end) + 1))
    else:
        # Single folder or comma-separated list
        return [int(x) for x in range_str.split(',')]

def get_selected_regions(regions_arg, dataset_root=None):
    """Parse regions argument and return list of region coordinates.
    
    Args:
        regions_arg: Comma-separated region names, coordinates, or 'all'
        dataset_root: Dataset root directory (required when using 'all' to auto-scan)
    
    Returns:
        List of region coordinate strings
    """
    regions_arg = regions_arg.lower().strip()
    
    if regions_arg == 'all':
        # Auto-scan dataset directory for all available regions
        if dataset_root and os.path.exists(dataset_root):
            scanned = get_all_regions_from_dataset(dataset_root)
            if scanned:
                print(f"[INFO] Auto-scanned {len(scanned)} regions from dataset directory")
                return scanned
        # Fallback to REGION_MAPPING if scan fails
        print(f"[INFO] Using REGION_MAPPING ({len(REGION_MAPPING)} regions)")
        return list(REGION_MAPPING.values())
    
    selected = []
    for region in regions_arg.split(','):
        region = region.strip()
        if region in REGION_MAPPING:
            selected.append(REGION_MAPPING[region])
        elif '_' in region and region.replace('.', '').replace('_', '').replace('-', '').isdigit():
            # Looks like a coordinate string (e.g., "30.256330_120.159448")
            selected.append(region)
        else:
            raise ValueError(f"Unknown region: {region}. Available: {list(REGION_MAPPING.keys())} or 'all' or coordinate strings")
    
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
            
            # Find npz files (use npz_suffix to match correct file)
            # Support both old format (distance_dataset_train_*) and new format (distance_dataset_all_*)
            npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_train_*_{npz_suffix}.npz'))
            if not npz_files:
                npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_all_*_{npz_suffix}.npz'))
            
            if not npz_files:
                print(f"Warning: Missing npz files in {subfolder} (looking for *_{npz_suffix}.npz)")
                continue
            
            # Find SatDINO embedding files (optional, for precomputed features)
            # - satdino_emb_*.npy: cls_token [384] - global context
            # - satdino_fmap_*.npy: spatial feature map [384, 14, 14] - corridor sampling
            satdino_emb_files = glob.glob(os.path.join(subfolder, 'satdino_emb_*.npy'))
            satdino_fmap_files = glob.glob(os.path.join(subfolder, 'satdino_fmap_*.npy'))
            if args.costmap_aux_enable and (not satdino_fmap_files):
                print(f"Warning: Missing satdino_fmap_*.npy in {subfolder} (required for costmap_aux_enable=1)")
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
                'basemap_path': None,  # Basemap disabled
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'satdino_fmap_path': satdino_fmap_files[0] if satdino_fmap_files else None,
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
            
            if not npz_files:
                continue
            
            # Find SatDINO embedding files (optional, for precomputed features)
            satdino_emb_files = glob.glob(os.path.join(subfolder, 'satdino_emb_*.npy'))
            satdino_fmap_files = glob.glob(os.path.join(subfolder, 'satdino_fmap_*.npy'))
            if args.costmap_aux_enable and (not satdino_fmap_files):
                continue
            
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
                'basemap_path': None,  # Basemap disabled
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'satdino_fmap_path': satdino_fmap_files[0] if satdino_fmap_files else None,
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
# Note: Always use CUDA if available, even in debug mode
# Debug mode only affects epochs/batch_size, not GPU usage
import torch
USE_CUDA = torch.cuda.is_available()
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
# Dataset structure: MMDataset/Gen_dataset_V1/Gen_dataset/{region_coord}/xx_lat_lon_radius/distance_dataset_*.npz
# 
# Gen_dataset_V1 包含 29 个城市，推荐使用 regions="all" 自动扫描目录
# 可用城市: haikou, nanning, guangzhou, kunming, fuzhou, guiyang, changsha, chongqing,
#           lasa, hangzhou, wuhan, chengdu, shanghai, hefei, xian, zhengzhou, lanzhou,
#           xining, jinan, taiyuan, shijiazhuang, yinchuan, tianjin, beijing, hohhot,
#           shenyang, urumqi, changchun, harbin
#
# Each region has multiple subfolders (00-15), split strategy:
#   - random_per_city: 每个城市随机选1个位置作为测试集 (推荐)
#   - fixed: 使用固定的 train/test_folders 划分

# Parse selected regions (pass dataset_root for auto-scan when using 'all')
selected_regions = get_selected_regions(args.regions, dataset_root=args.dataset_root)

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
    'use_basemap': False,  # Basemap disabled
    
    # Point representation configuration
    'point_style': args.point_style,  # 'white_on_black' or 'black_on_white'
    'point_dilation': args.point_dilation,  # '3x3' or '1x1'
    
    # Multi-dataset configuration
    'use_custom_dataset': True,  # Set to False to use random generated problems (BENCHMARK TEST)
    'datasets': DATASETS,  # List of dataset configurations
    'use_distance_matrix': bool(args.use_distance_matrix),  # Use pre-computed road network distance matrix
    'dataset_switch_interval': 1,  # Batches before switching to next dataset
    
    # Multimodal augmentation: synchronized random transforms on node coordinates and satdino
    'multimodal_augment': bool(args.multimodal_augment),
    
    # SatDINO global context: precomputed cls_token embedding from satellite imagery
    'use_satdino_global': bool(args.use_satdino_global),
    
    # SatDINO precomputed features: use offline satdino_fmap [384, 14, 14] for corridor/three-branch
    'use_precomputed_satdino': bool(args.use_precomputed_satdino or args.costmap_aux_enable),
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
    # Enable auxiliary cost-map head in encoder (required when costmap_aux is enabled in trainer)
    'costmap_aux_enable': bool(args.costmap_aux_enable),
    # Points-only input (basemap disabled)
    'in_channels': 1,
    'patch_size': args.patch_size,
    'pixel_density': args.pixel_density,  # 56 for 256x256, 10 for 48x48  todo: import params  origin: 56
    'fusion_layer_num': args.fusion_layer_num,
    'bn_num': 10,
    'bn_img_num': 10,

    # Edge-aware auxiliary module
    'use_edge_head': bool(args.use_edge_head),
    'use_edge_bias': bool(args.use_edge_bias),  # 禁用edge_bias，避免干扰RL决策
    'use_distance_in_encoder': bool(args.use_distance_in_encoder),  # 方案B: 将距离矩阵注入到encoder embedding
    'distance_use_stats': bool(args.distance_use_stats),  # 使用统计特征(mean/min/max)而非完整距离矩阵
    'edge_head_hidden_dim': 256,
    'edge_head_use_euclid': True,
    'edge_head_use_roi': bool(args.edge_head_use_roi),
    'edge_head_roi_dim': args.edge_head_roi_dim,
    'edge_bias_alpha': 1.0,
    'edge_bias_clip': 5.0,
    
    # NEW: Corridor sampling for edge prediction (captures intermediate road structure)
    'edge_head_use_corridor': bool(args.edge_head_use_corridor),
    'edge_head_corridor_dim': args.edge_head_corridor_dim,
    'edge_head_corridor_samples': args.edge_head_corridor_samples,
    'edge_head_corridor_use_attention': bool(args.edge_head_corridor_use_attention),
    
    # Sparse mode for large-scale problems (N > threshold uses O(N*k) instead of O(N²))
    'edge_sparse_threshold': args.edge_sparse_threshold,  # Use sparse when N > threshold (0 to disable)
    'edge_sparse_k': args.edge_sparse_k,                  # Number of neighbors in sparse mode
    
    # NEW: Three-branch fusion architecture
    'use_three_branch_fusion': bool(args.use_three_branch_fusion),
    'road_channels': args.three_branch_road_channels,
    'node_channels': args.three_branch_node_channels,
    'branch_dim': args.three_branch_dim,
    'fusion_dim': args.three_branch_fusion_dim,
    'three_branch_fusion_resolution': args.three_branch_fusion_resolution,  # Memory optimization (default 56)
    'use_film_fusion': bool(args.use_film_fusion),
    'use_node_branch': bool(args.use_node_branch),  # Disable to ablate node branch
    'satdino_dim': 384,  # SatDINO vit_small feature dimension
    
    # SatDINO precomputed features (推荐)
    # 使用离线预计算的 satdino_fmap [384, 14, 14] 用于 corridor sampling 和 three-branch fusion
    # 需要先运行 precompute_satdino_embeddings.py
    'use_precomputed_satdino': bool(args.use_precomputed_satdino or args.costmap_aux_enable),
    
    # SatDINO pretrained model (实时计算，不推荐)
    # 运行 SatDINO backbone 实时提取特征，需要更多显存
    'pretrained_satdino': bool(args.pretrained_satdino),  # 通过命令行参数控制
    'satdino_ckpt_path': args.satdino_ckpt_path,          # checkpoint 路径
    'satdino_layer_idx': -1,          # 使用最后一层特征
    'satdino_freeze': True,           # 冻结 backbone
    # 2024-01 更新: 基于 Gen_dataset_V1 (29城市, 396张tif) 重新统计
    'satdino_mean': (0.4193955361843109, 0.4326305687427521, 0.33712220191955566),
    'satdino_std': (0.183920755982399, 0.1494770348072052, 0.15480844676494598),
    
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

# Ablation and other configuration
model_params.update({
    # Ablation: No Global Image Mode
    "encoder_drop_img_tokens": bool(args.encoder_drop_img_tokens),  # Drop img tokens from encoder output
    "use_mean_pool_global_context": bool(args.use_mean_pool_global_context),  # Use mean pooling as global context
})


# Consistency checks
assert env_params['num_objectives'] == model_params['num_objectives'], \
    "num_objectives must match in env and model"

num_objectives = model_params['num_objectives']
in_channels = model_params['in_channels']

if num_objectives == 1:
    # Single objective: in_channels=1 (points only)
    assert in_channels == 1, f"Single objective requires in_channels=1, got {in_channels}"
    if args.costmap_aux_enable:
        print(f"Using {in_channels}-channel input: Points only (with costmap auxiliary loss)")
        assert env_params.get('use_precomputed_satdino', False), "costmap_aux_enable=1 requires use_precomputed_satdino=True"
    else:
        print(f"Using {in_channels}-channel input: Points only")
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
    # Symmetry consistency loss
    'edge_sym_loss': {
        'enable': bool(args.edge_sym_enable),
        'weight': args.edge_sym_weight,
        'reduction': 'mean',
    },

    # Teacher -> Student distillation
    'distill': {
        'enable': bool(args.distill_enable),
        'teacher_ckpt_path': args.distill_teacher_ckpt_path,
        'lambda': float(args.distill_lambda),
        'loss_type': args.distill_loss_type,
        'scope': args.distill_scope,
        'normalize': bool(args.distill_normalize),
        'apply_in_pretrain': bool(args.distill_apply_in_pretrain),
        'teacher_use_distance_in_encoder': bool(args.distill_teacher_use_distance_in_encoder),
        # If -1: inherit student; else force bool
        **({} if int(args.distill_teacher_distance_use_stats) < 0 else {
            'teacher_distance_use_stats': bool(int(args.distill_teacher_distance_use_stats))
        }),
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

    # Cost-map auxiliary task (GT=roadnet_*.png)
    'costmap_aux': {
        'enable': bool(args.costmap_aux_enable),
        'lambda_costmap': float(args.lambda_costmap),
        'lambda_decay': args.lambda_decay,
        'lambda_min': float(args.lambda_min),
        'lambda_warmup_epochs': int(args.lambda_warmup_epochs),
    },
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
    
    # Point representation
    point_style = env_params.get('point_style', 'white_on_black')
    point_dilation = env_params.get('point_dilation', '3x3')
    
    # Point style: white_on_black -> blackW, black_on_white -> whiteB
    if point_style == 'white_on_black':
        style_str = "blackW"  # black background, white points
    else:
        style_str = "whiteB"  # white background, black points
    suffix_parts.append(f"{style_str}{point_dilation}")
    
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

