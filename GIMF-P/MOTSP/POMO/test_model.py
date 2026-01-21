#!/usr/bin/env python3
"""
Test trained MOTSP models on optimal solution benchmark.

Usage:
    # 测试单个模型 (自动使用默认参数)
    python test_model.py --checkpoint path/to/checkpoint.pt
    
    # 指定配置测试
    python test_model.py --checkpoint path/to/checkpoint.pt --config basemap
    
    # 指定测试区域
    python test_model.py --checkpoint path/to/checkpoint.pt --regions hangzhou,shanghai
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

from MOTSPEnv import TSPEnv as Env
from MOTSPModel import TSPModel as Model


##########################################################################################
# Default Parameters (from train_n20_single_obj_baseline.sh)
##########################################################################################

# 区域映射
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
COORD_TO_NAME = {v: k for k, v in REGION_MAPPING.items()}

# 默认配置 (从 baseline.sh 提取)
DEFAULT_CONFIG = {
    # 数据集配置
    'dataset_root': '../../../MMDataset/Gen_dataset',
    'regions': 'hangzhou,shanghai,chongqing,chengdu,xian,shenyang',  # 默认6个城市
    'test_folders': '00,05,10,15',  # 对角线测试集
    
    # 环境配置
    'problem_size': 20,
    'pomo_size': 20,
    'num_objectives': 1,
    'use_distance_matrix': True,
    
    # 模型配置
    'embedding_dim': 128,
    'encoder_layer_num': 6,
    'qkv_dim': 16,
    'head_num': 8,
    'logit_clipping': 10,
    'ff_hidden_dim': 512,
    'fusion_layer_num': 3,
    'bn_num': 10,
    'bn_img_num': 10,
    
    # 测试配置
    'batch_size': 64,
    'eval_type': 'argmax',
}

# 模型配置: 只保留最常用的两个
MODEL_CONFIGS = {
    # Baseline: 无 basemap
    'no_basemap': {
        'name': 'No Basemap (黑点白底)',
        'use_basemap': False,
        'in_channels': 1,
        'point_style': 'black_on_white',
        'point_dilation': '1x1',
        'basemap_normalize': 'none',
        'basemap_norm_clip': None,
        'use_edge_head': False,
        'patch_size': 48,
        'pixel_density': 28,  # 从训练日志获取
    },
    # With basemap: 白点黑底 + 3x3膨胀 + zscore
    'basemap': {
        'name': 'Basemap (白点黑底 3x3)',
        'use_basemap': True,
        'in_channels': 2,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
        'use_edge_head': True,
        'patch_size': 48,
        'pixel_density': 56,
    },
}


##########################################################################################
# Helper Functions
##########################################################################################

def parse_folder_range(range_str):
    """解析文件夹范围字符串，如 '04-15' 或 '00,05,10,15'"""
    if '-' in range_str and ',' not in range_str:
        start, end = range_str.split('-')
        return list(range(int(start), int(end) + 1))
    return [int(x) for x in range_str.split(',')]


def get_selected_regions(regions_arg):
    """解析区域参数"""
    regions_arg = regions_arg.lower().strip()
    if regions_arg == 'all':
        return list(REGION_MAPPING.values())
    
    selected = []
    for region in regions_arg.split(','):
        region = region.strip()
        if region in REGION_MAPPING:
            selected.append(REGION_MAPPING[region])
        elif region in REGION_MAPPING.values():
            selected.append(region)
        else:
            raise ValueError(f"Unknown region: {region}")
    return selected


def build_datasets_from_regions(dataset_root, regions, folder_indices):
    """从区域和文件夹构建数据集列表"""
    datasets = []
    
    for region_coord in regions:
        region_path = os.path.join(dataset_root, region_coord)
        if not os.path.exists(region_path):
            print(f"Warning: Region path not found: {region_path}")
            continue
        
        subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*_*')))
        
        for subfolder in subfolders:
            folder_name = os.path.basename(subfolder)
            try:
                folder_idx = int(folder_name.split('_')[0])
            except (ValueError, IndexError):
                continue
            
            if folder_idx not in folder_indices:
                continue
            
            npz_files = glob.glob(os.path.join(subfolder, 'distance_dataset_train_*.npz'))
            basemap_files = glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
            
            if not npz_files or not basemap_files:
                continue
            
            parts = folder_name.split('_')
            loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else folder_name
            region_name = COORD_TO_NAME.get(region_coord, region_coord[:10])
            
            datasets.append({
                'name': f'{region_name}_{loc_name}',
                'npz_path': npz_files[0],
                'basemap_path': basemap_files[0],
                'region': region_coord,
            })
    
    return datasets


def load_test_data(datasets_list):
    """加载测试数据（最优解和源数据）"""
    optimal_data = {}
    source_data = {}
    
    for ds in datasets_list:
        name = ds['name']
        source_path = ds['npz_path']
        
        if not os.path.exists(source_path):
            print(f'Warning: Dataset not found: {source_path}')
            continue
        
        src_data = np.load(source_path, allow_pickle=True)
        
        # 检查是否有单独的最优解文件
        base_name = os.path.basename(source_path).replace('.npz', '')
        optimal_path = os.path.join(os.path.dirname(source_path), 
                                    f'{base_name}_optimal_undirected_exact_dp.npz')
        
        if os.path.exists(optimal_path):
            opt_data = np.load(optimal_path, allow_pickle=True)
            sample_indices = opt_data['sample_indices']
            optimal_data[name] = {
                'sample_indices': sample_indices,
                'optimal_tours': opt_data['optimal_tours'],
                'optimal_distances_norm': opt_data['optimal_distances_norm'],
            }
            print(f'Loaded {len(sample_indices)} samples for {name} (exact DP)')
        else:
            # 使用 OR-Tools 解
            num_samples = len(src_data['tsp_obj_norm'])
            sample_indices = np.arange(num_samples)
            optimal_data[name] = {
                'sample_indices': sample_indices,
                'optimal_tours': src_data['tsp_route_idx'][:, :-1],
                'optimal_distances_norm': src_data['tsp_obj_norm'],
            }
            print(f'Loaded {len(sample_indices)} samples for {name} (OR-Tools)')
        
        source_data[name] = {
            'matched_node_norm': src_data['matched_node_norm'][sample_indices],
            'undirected_dist_norm': src_data['undirected_dist_norm'][sample_indices],
            'basemap_path': ds.get('basemap_path'),
        }
    
    return optimal_data, source_data


def get_params(config):
    """根据配置生成环境和模型参数"""
    problem_size = DEFAULT_CONFIG['problem_size']
    patch_size = config['patch_size']
    pixel_density = config['pixel_density']
    img_size = math.ceil(problem_size ** 0.5 * pixel_density / patch_size) * patch_size
    
    env_params = {
        'problem_size': problem_size,
        'pomo_size': DEFAULT_CONFIG['pomo_size'],
        'num_objectives': DEFAULT_CONFIG['num_objectives'],
        'use_basemap': config['use_basemap'],
        'point_style': config['point_style'],
        'point_dilation': config['point_dilation'],
        'use_custom_dataset': True,
        'use_distance_matrix': DEFAULT_CONFIG['use_distance_matrix'],
        'dataset_switch_interval': 10,
        'img_size': img_size,
        'patch_size': patch_size,
        'in_channels': config['in_channels'],
        'basemap_normalize': config['basemap_normalize'],
        'basemap_norm_clip': config['basemap_norm_clip'],
    }
    
    model_params = {
        'embedding_dim': DEFAULT_CONFIG['embedding_dim'],
        'sqrt_embedding_dim': DEFAULT_CONFIG['embedding_dim'] ** 0.5,
        'encoder_layer_num': DEFAULT_CONFIG['encoder_layer_num'],
        'qkv_dim': DEFAULT_CONFIG['qkv_dim'],
        'head_num': DEFAULT_CONFIG['head_num'],
        'logit_clipping': DEFAULT_CONFIG['logit_clipping'],
        'ff_hidden_dim': DEFAULT_CONFIG['ff_hidden_dim'],
        'eval_type': DEFAULT_CONFIG['eval_type'],
        'hyper_hidden_dim': 256,
        'num_objectives': DEFAULT_CONFIG['num_objectives'],
        'in_channels': config['in_channels'],
        'patch_size': patch_size,
        'pixel_density': pixel_density,
        'fusion_layer_num': DEFAULT_CONFIG['fusion_layer_num'],
        'bn_num': DEFAULT_CONFIG['bn_num'],
        'bn_img_num': DEFAULT_CONFIG['bn_img_num'],
        'img_size': img_size,
        'use_edge_head': config['use_edge_head'],
        'use_edge_bias': False,
        'edge_head_hidden_dim': 256,
        'edge_head_use_euclid': True,
        'edge_bias_alpha': 1.0,
        'edge_bias_clip': 5.0,
    }
    
    return env_params, model_params


##########################################################################################
# Evaluation
##########################################################################################

def evaluate_model(model, env, optimal_data, source_data, batch_size, use_basemap, device):
    """评估模型性能"""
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
            
            pbar = tqdm(range(0, num_samples, batch_size), 
                       desc=f'Testing {dataset_name}', leave=False)
            
            for start_idx in pbar:
                end_idx = min(start_idx + batch_size, num_samples)
                batch_indices = np.arange(start_idx, end_idx)
                actual_batch_size = len(batch_indices)
                
                problems = torch.from_numpy(src['matched_node_norm'][batch_indices]).float().to(device)
                dist_matrix = torch.from_numpy(src['undirected_dist_norm'][batch_indices]).float().to(device)
                opt_dist = opt['optimal_distances_norm'][batch_indices]
                basemap_path = src['basemap_path'] if use_basemap else None
                
                env.load_problems(actual_batch_size, problems=problems, 
                                  distance_matrix=dist_matrix, basemap_path=basemap_path)
                
                pref = torch.tensor([1.0]).float().to(device)
                reset_state, _, _ = env.reset()
                model.decoder.assign(pref)
                model.pre_forward(reset_state)
                
                start_time = time.time()
                state, reward, done = env.pre_step()
                while not done:
                    selected, _ = model(state)
                    state, reward, done = env.step(selected)
                inference_time = time.time() - start_time
                
                tour_distances = -reward[:, :, 0]
                best_distances = tour_distances.min(dim=1).values
                
                batch_model_dist = best_distances.cpu().numpy()
                batch_gaps = (batch_model_dist - opt_dist) / opt_dist * 100
                
                model_distances.extend(batch_model_dist.tolist())
                all_gaps.extend(batch_gaps.tolist())
                inference_times.append(inference_time)
                
                pbar.set_postfix({'Gap': f'{np.mean(batch_gaps):.2f}%'})
            
            model_distances = np.array(model_distances)
            optimal_distances = opt['optimal_distances_norm']
            all_gaps = np.array(all_gaps)
            
            results[dataset_name] = {
                'gap_mean': np.mean(all_gaps),
                'gap_std': np.std(all_gaps),
                'gap_min': np.min(all_gaps),
                'gap_max': np.max(all_gaps),
                'model_dist_mean': np.mean(model_distances),
                'optimal_dist_mean': np.mean(optimal_distances),
                'num_samples': num_samples,
                'time_per_instance': sum(inference_times) / num_samples,
                'gaps': all_gaps,
            }
    
    model.train()
    return results


def print_results(results, model_name):
    """打印评估结果"""
    print(f"\n{'='*60}")
    print(f" {model_name} - Results")
    print(f"{'='*60}")
    
    all_gaps = []
    for name, m in results.items():
        print(f"\n{name}:")
        print(f"  Samples: {m['num_samples']}")
        print(f"  Gap: {m['gap_mean']:.2f}% ± {m['gap_std']:.2f}% [{m['gap_min']:.2f}%, {m['gap_max']:.2f}%]")
        print(f"  Model/Optimal: {m['model_dist_mean']:.4f} / {m['optimal_dist_mean']:.4f}")
        print(f"  Time: {m['time_per_instance']*1000:.2f} ms/instance")
        all_gaps.extend(m['gaps'].tolist())
    
    all_gaps = np.array(all_gaps)
    print(f"\n{'─'*60}")
    print(f"Overall: {np.mean(all_gaps):.2f}% ± {np.std(all_gaps):.2f}%")
    print(f"{'='*60}")
    return np.mean(all_gaps)


##########################################################################################
# Main
##########################################################################################

def main():
    parser = argparse.ArgumentParser(description='Test MOTSP models')
    
    # 核心参数
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--config', type=str, default=None, choices=list(MODEL_CONFIGS.keys()),
                        help='Model config (auto-detect if not specified)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device (-1 for CPU)')
    
    # 数据集参数 (使用默认值)
    parser.add_argument('--regions', type=str, default=DEFAULT_CONFIG['regions'],
                        help='Regions to test')
    parser.add_argument('--test_folders', type=str, default=DEFAULT_CONFIG['test_folders'],
                        help='Test folder indices')
    parser.add_argument('--dataset_root', type=str, default=DEFAULT_CONFIG['dataset_root'],
                        help='Dataset root directory')
    parser.add_argument('--batch_size', type=int, default=DEFAULT_CONFIG['batch_size'],
                        help='Batch size')
    
    args = parser.parse_args()
    
    # 自动检测配置
    config_name = args.config
    if config_name is None:
        checkpoint_lower = args.checkpoint.lower()
        if 'no_basemap' in checkpoint_lower:
            config_name = 'no_basemap'
        else:
            config_name = 'basemap'
        print(f"Auto-detected config: {config_name}")
    
    config = MODEL_CONFIGS[config_name]
    
    # 设置设备
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device('cuda', args.gpu)
        torch.cuda.set_device(args.gpu)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        print(f"Using GPU: {args.gpu}")
    else:
        device = torch.device('cpu')
        torch.set_default_tensor_type('torch.FloatTensor')
        print("Using CPU")
    
    # 打印配置
    print(f"\n{'='*60}")
    print(f"Test Configuration")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Config: {config['name']}")
    print(f"  use_basemap: {config['use_basemap']}")
    print(f"  point_style: {config['point_style']}")
    print(f"  patch_size: {config['patch_size']}, pixel_density: {config['pixel_density']}")
    print(f"Regions: {args.regions}")
    print(f"Test folders: {args.test_folders}")
    
    # 构建数据集
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_root = os.path.normpath(os.path.join(script_dir, args.dataset_root))
    selected_regions = get_selected_regions(args.regions)
    test_folders = parse_folder_range(args.test_folders)
    
    datasets_list = build_datasets_from_regions(dataset_root, selected_regions, test_folders)
    print(f"Test locations: {len(datasets_list)}")
    
    if not datasets_list:
        print("Error: No datasets found!")
        return
    
    # 加载数据
    optimal_data, source_data = load_test_data(datasets_list)
    if not optimal_data:
        print("Error: No test data loaded!")
        return
    
    # 加载模型
    env_params, model_params = get_params(config)
    model = Model(**model_params)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    load_result = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    if load_result.unexpected_keys:
        print(f"Ignoring unexpected keys: {len(load_result.unexpected_keys)}")
    model.to(device)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # 创建环境
    env = Env(**env_params)
    
    # 评估
    print("\nEvaluating...")
    results = evaluate_model(model, env, optimal_data, source_data, 
                             args.batch_size, config['use_basemap'], device)
    
    # 打印结果
    print_results(results, config['name'])


if __name__ == "__main__":
    main()
