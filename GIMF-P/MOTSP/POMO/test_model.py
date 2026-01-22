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

# 模型配置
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
    # With basemap: 白点黑底 + 3x3膨胀 + zscore (旧版本，简单配置)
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
    # Gate消融实验 with_gate: 启用门控机制 (20260122训练的模型)
    'with_gate': {
        'name': 'With Gate (Node Basemap + Global Tokens)',
        'use_basemap': True,
        'in_channels': 2,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
        'use_edge_head': True,
        'use_edge_bias': False,
        'patch_size': 42,  # 从训练日志: img_size=252, 实际使用42
        'pixel_density': 56,
        # Node Basemap (方案A) 参数
        'use_node_basemap': True,
        'basemap_roi_embed': 'cnn',
        'basemap_roi_k': 43,
        'basemap_roi_ds': 16,
        'basemap_scales': (1, 2),
        'basemap_scales_fuse': 'concat_linear',
        'basemap_roi_cnn_pool_size': 4,
        'basemap_node_hidden_dim': 128,
        'use_basemap_gate': True,  # 关键: 启用门控
        # Global Tokens (方案B) 参数
        'use_global_tokens': True,
        'global_pool_hw': (144, 144),
        'global_grid': (3, 3),
        'global_patch_ds': 16,
        'global_pool': 'mean_max',
        'global_roi_embed': 'cnn',
        'global_roi_cnn_pool_size': 4,
        # 通用 basemap 参数
        'basemap_channel_start': 1,
        'basemap_dropout_p': 0.0,
        'basemap_smooth_kernel': 3,
        'global_smooth_kernel': 3,
    },
    # Gate消融实验 without_gate: 禁用门控机制
    'without_gate': {
        'name': 'Without Gate (Direct Addition)',
        'use_basemap': True,
        'in_channels': 2,
        'point_style': 'white_on_black',
        'point_dilation': '3x3',
        'basemap_normalize': 'zscore',
        'basemap_norm_clip': 3.0,
        'use_edge_head': True,
        'use_edge_bias': False,
        'patch_size': 42,
        'pixel_density': 56,
        # Node Basemap (方案A) 参数
        'use_node_basemap': True,
        'basemap_roi_embed': 'cnn',
        'basemap_roi_k': 43,
        'basemap_roi_ds': 16,
        'basemap_scales': (1, 2),
        'basemap_scales_fuse': 'concat_linear',
        'basemap_roi_cnn_pool_size': 4,
        'basemap_node_hidden_dim': 128,
        'use_basemap_gate': False,  # 关键: 禁用门控
        # Global Tokens (方案B) 参数
        'use_global_tokens': True,
        'global_pool_hw': (144, 144),
        'global_grid': (3, 3),
        'global_patch_ds': 16,
        'global_pool': 'mean_max',
        'global_roi_embed': 'cnn',
        'global_roi_cnn_pool_size': 4,
        # 通用 basemap 参数
        'basemap_channel_start': 1,
        'basemap_dropout_p': 0.0,
        'basemap_smooth_kernel': 3,
        'global_smooth_kernel': 3,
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
        'use_edge_head': config.get('use_edge_head', False),
        'use_edge_bias': config.get('use_edge_bias', False),
        'edge_head_hidden_dim': 256,
        'edge_head_use_euclid': True,
        'edge_bias_alpha': 1.0,
        'edge_bias_clip': 5.0,
    }
    
    # ================================================================
    # Node Basemap (方案A) 参数 - 用于 with_gate / without_gate 配置
    # ================================================================
    if config.get('use_node_basemap', False):
        model_params['use_node_basemap'] = True
        model_params['basemap_roi_embed'] = config.get('basemap_roi_embed', 'cnn')
        model_params['basemap_roi_k'] = config.get('basemap_roi_k', 43)
        model_params['basemap_roi_ds'] = config.get('basemap_roi_ds', 16)
        model_params['basemap_scales'] = config.get('basemap_scales', (1, 2))
        model_params['basemap_scales_fuse'] = config.get('basemap_scales_fuse', 'concat_linear')
        model_params['basemap_roi_cnn_pool_size'] = config.get('basemap_roi_cnn_pool_size', 4)
        model_params['basemap_node_hidden_dim'] = config.get('basemap_node_hidden_dim', 128)
        model_params['use_basemap_gate'] = config.get('use_basemap_gate', True)
        model_params['basemap_channel_start'] = config.get('basemap_channel_start', 1)
        model_params['basemap_dropout_p'] = config.get('basemap_dropout_p', 0.0)
        model_params['basemap_smooth_kernel'] = config.get('basemap_smooth_kernel', 3)
    
    # ================================================================
    # Global Tokens (方案B) 参数
    # ================================================================
    if config.get('use_global_tokens', False):
        model_params['use_global_tokens'] = True
        model_params['global_pool_hw'] = config.get('global_pool_hw', (144, 144))
        model_params['global_grid'] = config.get('global_grid', (3, 3))
        model_params['global_patch_ds'] = config.get('global_patch_ds', 16)
        model_params['global_pool'] = config.get('global_pool', 'mean_max')
        model_params['global_roi_embed'] = config.get('global_roi_embed', 'cnn')
        model_params['global_roi_cnn_pool_size'] = config.get('global_roi_cnn_pool_size', 4)
        model_params['global_smooth_kernel'] = config.get('global_smooth_kernel', 3)
    
    return env_params, model_params


##########################################################################################
# Evaluation
##########################################################################################

def compute_euclidean_tour_distance(problems, selected_node_list):
    """
    计算路径的欧式距离
    
    Args:
        problems: (batch, problem, 2) - 节点坐标
        selected_node_list: (batch, pomo, problem) - 选择的节点序列
    
    Returns:
        tour_distances: (batch, pomo) - 每条路径的欧式距离
    """
    batch_size = selected_node_list.size(0)
    pomo_size = selected_node_list.size(1)
    problem_size = selected_node_list.size(2)
    
    # Gather coordinates according to tour order
    # problems: (batch, problem, 2) -> (batch, 1, problem, 2) -> expand to (batch, pomo, problem, 2)
    problems_expanded = problems.unsqueeze(1).expand(batch_size, pomo_size, problem_size, 2)
    
    # selected_node_list: (batch, pomo, problem) -> (batch, pomo, problem, 1) -> expand to (batch, pomo, problem, 2)
    gathering_index = selected_node_list.unsqueeze(3).expand(batch_size, pomo_size, problem_size, 2)
    
    # Gather coordinates in tour order: (batch, pomo, problem, 2)
    ordered_coords = problems_expanded.gather(dim=2, index=gathering_index)
    
    # Roll to get next node coordinates
    rolled_coords = ordered_coords.roll(shifts=-1, dims=2)
    
    # Calculate Euclidean distance: sqrt((x1-x2)^2 + (y1-y2)^2)
    segment_lengths = ((ordered_coords - rolled_coords) ** 2).sum(dim=3).sqrt()
    # shape: (batch, pomo, problem)
    
    # Sum over all segments
    tour_distances = segment_lengths.sum(dim=2)
    # shape: (batch, pomo)
    
    return tour_distances


def compute_euclidean_distance_matrix(problems):
    """
    计算欧式距离矩阵
    
    Args:
        problems: (batch, problem, 2) - 节点坐标
    
    Returns:
        euclid_dist: (batch, problem, problem) - 欧式距离矩阵
    """
    # problems: (batch, N, 2)
    coords = problems[:, :, :2]  # (B, N, 2)
    diff = coords[:, :, None, :] - coords[:, None, :, :]  # (B, N, N, 2)
    euclid_dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # (B, N, N)
    return euclid_dist


def compute_estimated_tour_distance(selected_node_list, edge_pred, euclid_dist_matrix):
    """
    使用辅助预测头估计路径的真实路网距离
    
    原理: edge_pred 预测的是 log-detour = log(d_road / d_euclid)
    因此: d_road_estimated = d_euclid * exp(edge_pred)
    
    Args:
        selected_node_list: (batch, pomo, problem) - 选择的节点序列
        edge_pred: (batch, problem, problem) - 预测的 log-detour 矩阵
        euclid_dist_matrix: (batch, problem, problem) - 欧式距离矩阵
    
    Returns:
        tour_distances: (batch, pomo) - 每条路径的估计真实距离
    """
    batch_size = selected_node_list.size(0)
    pomo_size = selected_node_list.size(1)
    problem_size = selected_node_list.size(2)
    device = selected_node_list.device
    
    # 计算估计的路网距离矩阵: d_road_est = d_euclid * exp(log_detour)
    # edge_pred 已经是 log-detour，clamp 后 >= 0，所以 exp >= 1
    estimated_road_dist = euclid_dist_matrix * torch.exp(edge_pred)  # (B, N, N)
    
    # 获取路径序列和下一个节点序列
    seq = selected_node_list  # (B, pomo, problem)
    seq_next = torch.roll(seq, shifts=-1, dims=2)  # (B, pomo, problem)
    
    # 创建 batch 索引
    batch_idx = torch.arange(batch_size, device=device)[:, None, None].expand(-1, pomo_size, problem_size)
    
    # 查找每条边的估计距离
    edge_distances = estimated_road_dist[batch_idx, seq, seq_next]  # (B, pomo, problem)
    
    # 求和得到总路径距离
    tour_distances = edge_distances.sum(dim=2)  # (B, pomo)
    
    return tour_distances


def evaluate_model(model, env, optimal_data, source_data, batch_size, use_basemap, device, 
                   selection_method='real_distance'):
    """
    评估模型性能
    
    Args:
        model: 模型
        env: 环境
        optimal_data: 最优解数据
        source_data: 源数据
        batch_size: 批次大小
        use_basemap: 是否使用basemap
        device: 设备
        selection_method: POMO解的选择方法
            - 'real_distance': 使用真实路网距离选择最佳解 (默认，需要知道真实距离)
            - 'euclidean': 使用欧式距离选择最佳解 (实际应用场景，不需要知道真实距离)
            - 'estimated': 使用辅助预测头估计的路网距离选择最佳解 (利用模型学习的知识)
    """
    model.eval()
    results = {}
    
    # 检查是否需要 edge_pred
    if selection_method == 'estimated':
        if not hasattr(model, 'edge_head') or model.edge_head is None:
            print("Warning: Model does not have edge_head. Falling back to 'euclidean' selection.")
            selection_method = 'euclidean'
    
    print(f"\n[Selection Method: {selection_method}]")
    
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
                
                # 计算欧式距离矩阵 (用于 estimated 选择方法)
                euclid_dist_matrix = compute_euclidean_distance_matrix(problems) if selection_method == 'estimated' else None
                
                env.load_problems(actual_batch_size, problems=problems, 
                                  distance_matrix=dist_matrix, 
                                  euclid_distance_matrix=euclid_dist_matrix,
                                  basemap_path=basemap_path)
                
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
                
                # reward shape: (batch, pomo, 1)
                # tour_distances (real): (batch, pomo) - 真实路网距离
                tour_distances_real = -reward[:, :, 0]
                
                if selection_method == 'euclidean':
                    # 使用欧式距离选择最佳解
                    # 计算每条路径的欧式距离
                    tour_distances_euclid = compute_euclidean_tour_distance(
                        problems[:, :, :2],  # 只取前2维坐标
                        env.selected_node_list
                    )
                    # 使用欧式距离选择最佳路径的索引
                    best_indices = tour_distances_euclid.argmin(dim=1)  # (batch,)
                    # 用该索引从真实距离中提取对应的距离
                    batch_idx = torch.arange(actual_batch_size, device=device)
                    best_distances = tour_distances_real[batch_idx, best_indices]
                    
                elif selection_method == 'estimated':
                    # 使用辅助预测头估计的路网距离选择最佳解
                    edge_pred = model.get_edge_prediction()  # (B, N, N) or (B, N, k) in sparse mode
                    
                    if edge_pred is None:
                        # Fallback to euclidean if edge_pred not available
                        tour_distances_euclid = compute_euclidean_tour_distance(
                            problems[:, :, :2], env.selected_node_list
                        )
                        best_indices = tour_distances_euclid.argmin(dim=1)
                    else:
                        # 处理稀疏模式：需要重建完整的 edge_pred 矩阵
                        if getattr(model, 'edge_sparse_mode', False) and model.sparse_topk_idx is not None:
                            # 稀疏模式：edge_pred 是 (B, N, k)，需要转换为 (B, N, N)
                            # 对于不在 topk 中的边，使用一个较大的默认值
                            B, N, k = edge_pred.shape
                            # 创建完整矩阵，初始化为较大值（表示较大的 detour）
                            full_edge_pred = torch.zeros(B, N, N, device=device)
                            # 将稀疏预测值填入对应位置
                            sparse_idx = model.sparse_topk_idx  # (B, N, k)
                            batch_idx_sparse = torch.arange(B, device=device)[:, None, None].expand(B, N, k)
                            node_idx_sparse = torch.arange(N, device=device)[None, :, None].expand(B, N, k)
                            full_edge_pred[batch_idx_sparse, node_idx_sparse, sparse_idx] = edge_pred
                            # 对称化
                            full_edge_pred = 0.5 * (full_edge_pred + full_edge_pred.transpose(1, 2))
                            edge_pred = full_edge_pred
                        
                        # 计算估计的路径距离
                        tour_distances_estimated = compute_estimated_tour_distance(
                            env.selected_node_list,
                            edge_pred,
                            euclid_dist_matrix
                        )
                        best_indices = tour_distances_estimated.argmin(dim=1)  # (batch,)
                    
                    # 用该索引从真实距离中提取对应的距离
                    batch_idx = torch.arange(actual_batch_size, device=device)
                    best_distances = tour_distances_real[batch_idx, best_indices]
                    
                else:
                    # 使用真实路网距离选择最佳解 (原始方法)
                    best_distances = tour_distances_real.min(dim=1).values
                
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
    parser.add_argument('--config', type=str, default=None, 
                        choices=['no_basemap', 'basemap', 'with_gate', 'without_gate'],
                        help='Model config (auto-detect if not specified): no_basemap, basemap, with_gate, without_gate')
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
    
    # POMO解选择方法
    parser.add_argument('--selection', type=str, default='real_distance',
                        choices=['real_distance', 'euclidean', 'estimated'],
                        help='Method for selecting best POMO solution: '
                             'real_distance (use ground truth road distance, default), '
                             'euclidean (use Euclidean distance), '
                             'estimated (use edge_head predicted distance, best for real-world deployment)')
    
    args = parser.parse_args()
    
    # 自动检测配置
    config_name = args.config
    if config_name is None:
        checkpoint_lower = args.checkpoint.lower()
        if 'no_basemap' in checkpoint_lower:
            config_name = 'no_basemap'
        elif 'without_gate' in checkpoint_lower:
            config_name = 'without_gate'
        elif 'with_gate' in checkpoint_lower or 'aux_rank' in checkpoint_lower:
            # aux_rank 是 20260122 with_gate 模型的标志
            config_name = 'with_gate'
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
    print(f"POMO Selection: {args.selection}")
    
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
                             args.batch_size, config['use_basemap'], device,
                             selection_method=args.selection)
    
    # 打印结果
    print_results(results, config['name'])


if __name__ == "__main__":
    main()
