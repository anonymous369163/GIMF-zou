#!/usr/bin/env python3
"""
Utility functions for ROI Patch-based Edge Pretraining.

Contains:
- General utilities (seed, logging)
- DDP utilities
- Dataset helpers (region mapping, dataset building)
- Edge processing functions
- Experiment tracking helpers
"""

import os
import glob
import random
import logging

import numpy as np
import torch
import torch.distributed as dist

from roi_patch_modules import find_visible_nodes_in_roi


# ============================================================
# General Utilities
# ============================================================

def compute_log_detour(dist_mat: torch.Tensor, euclid_dist: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute log-detour from distance matrix and Euclidean distance."""
    dist_mat = dist_mat.clamp_min(eps)
    euclid_dist = euclid_dist.clamp_min(eps)
    ratio = dist_mat / euclid_dist
    return torch.log(ratio.clamp_min(1.0))  # log-detour >= 0


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(save_dir):
    """Setup logger with file and console handlers."""
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "train.log")
    
    logger = logging.getLogger("roi_patch_pretrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# ============================================================
# DDP Utilities
# ============================================================

def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' not in os.environ or 'WORLD_SIZE' not in os.environ:
        return None, 1, None, False
    
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    
    dist.init_process_group(backend='nccl', init_method='env://')
    torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank, True


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    """Check if this is the main process."""
    return rank is None or rank == 0


# ============================================================
# Dataset Helpers
# ============================================================

REGION_MAPPING = {
    'haikou': '19.940688_110.276704',
    'nanning': '22.823258_108.374618',
    'guangzhou': '23.203150_113.352068',
    'kunming': '24.984335_102.683337',
    'fuzhou': '26.062311_119.304663',
    'guiyang': '26.592264_106.671947',
    'changsha': '28.196750_112.977367',
    'chongqing': '29.558731_106.522964',
    'lasa': '29.657377_91.117333',
    'hangzhou': '30.256330_120.159448',
    'wuhan': '30.596069_114.297691',
    'chengdu': '30.657398_104.065859',
    'shanghai': '31.240186_121.496062',
    'hefei': '31.844155_117.280057',
    'xian': '34.269888_108.947180',
    'zhengzhou': '34.746600_113.625300',
    'lanzhou': '36.085171_103.709368',
    'xining': '36.628353_101.765799',
    'jinan': '36.675109_117.022236',
    'taiyuan': '37.849791_112.548392',
    'shijiazhuang': '38.042805_114.514893',
    'yinchuan': '38.484236_106.226103',
    'tianjin': '39.132612_117.199202',
    'beijing': '39.906357_116.391299',
    'hohhot': '40.801862_111.680011',
    'shenyang': '41.796906_123.410659',
    'urumqi': '43.858585_87.577676',
    'changchun': '43.887200_125.320755',
    'harbin': '45.750000_126.633331',
}

COORD_TO_NAME = {v: k for k, v in REGION_MAPPING.items()}


def get_all_regions_from_dataset(dataset_root):
    """Scan dataset directory to get all available region coordinates."""
    if not os.path.exists(dataset_root):
        return []
    regions = []
    for item in os.listdir(dataset_root):
        item_path = os.path.join(dataset_root, item)
        if os.path.isdir(item_path) and '_' in item and item.replace('.', '').replace('_', '').replace('-', '').isdigit():
            regions.append(item)
    return sorted(regions)


def get_selected_regions(regions_arg, dataset_root=None):
    """Parse regions argument and return list of region coordinates."""
    if isinstance(regions_arg, list):
        if len(regions_arg) == 1 and regions_arg[0].lower() == 'all':
            regions_arg = 'all'
        else:
            result = []
            for r in regions_arg:
                r = r.strip().lower()
                if r in REGION_MAPPING:
                    result.append(REGION_MAPPING[r])
                elif '_' in r:
                    result.append(r)
            return result if result else list(REGION_MAPPING.values())
    
    regions_arg = regions_arg.lower().strip()
    
    if regions_arg == 'all':
        if dataset_root and os.path.exists(dataset_root):
            scanned = get_all_regions_from_dataset(dataset_root)
            if scanned:
                return scanned
        return list(REGION_MAPPING.values())
    
    selected = []
    for region in regions_arg.split(','):
        region = region.strip()
        if region in REGION_MAPPING:
            selected.append(REGION_MAPPING[region])
        elif '_' in region:
            selected.append(region)
    return selected if selected else list(REGION_MAPPING.values())


def build_datasets_with_random_split(dataset_root, regions, split_seed=None, npz_suffix='p20'):
    """Build train and test datasets with random split per city."""
    import random as rnd
    if split_seed is not None:
        rnd.seed(split_seed)

    train_datasets = []
    test_datasets = []

    for region_coord in regions:
        region_path = os.path.join(dataset_root, region_coord)
        region_name = COORD_TO_NAME.get(region_coord, region_coord[:10])

        if not os.path.exists(region_path):
            continue

        subfolders = sorted(glob.glob(os.path.join(region_path, '*_*_*_*')))
        valid = []
        for subfolder in subfolders:
            folder_name = os.path.basename(subfolder)
            try:
                folder_idx = int(folder_name.split('_')[0])
            except (ValueError, IndexError):
                continue

            npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_train_*_{npz_suffix}.npz'))
            if not npz_files:
                npz_files = glob.glob(os.path.join(subfolder, f'distance_dataset_all_*_{npz_suffix}.npz'))
            # Prefer higher-quality road network mask if available; fallback to mask_prob basemap.
            roadnet_files = glob.glob(os.path.join(subfolder, 'roadnet_*.png'))
            basemap_files = roadnet_files if roadnet_files else glob.glob(os.path.join(subfolder, 'mask_prob_*.tif'))
            if not npz_files or not basemap_files:
                continue

            satdino_emb_files = glob.glob(os.path.join(subfolder, 'satdino_emb_*.npy'))
            satdino_fmap_files = glob.glob(os.path.join(subfolder, 'satdino_fmap_*.npy'))

            valid.append({
                'subfolder': subfolder,
                'folder_name': folder_name,
                'npz_path': npz_files[0],
                'basemap_path': basemap_files[0],
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'satdino_fmap_path': satdino_fmap_files[0] if satdino_fmap_files else None,
                'region': region_coord,
                'folder_idx': folder_idx,
            })

        if len(valid) < 2:
            for it in valid:
                parts = it['folder_name'].split('_')
                loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else it['folder_name']
                it['name'] = f'{region_name}_{loc_name}'
                train_datasets.append(it)
            continue

        rnd.shuffle(valid)
        split = max(1, int(0.8 * len(valid)))
        train_part = valid[:split]
        test_part = valid[split:]

        for it in train_part:
            parts = it['folder_name'].split('_')
            loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else it['folder_name']
            it['name'] = f'{region_name}_{loc_name}'
            train_datasets.append(it)

        for it in test_part:
            parts = it['folder_name'].split('_')
            loc_name = f"loc_{parts[1]}_{parts[2]}" if len(parts) >= 3 else it['folder_name']
            it['name'] = f'{region_name}_{loc_name}'
            test_datasets.append(it)

    return train_datasets, test_datasets


def build_datasets_with_random_split_v2(
    dataset_root: str,
    split_seed: int = 42,
    train_ratio: float = 0.8,
    num_unseen_maps: int = 5,
    val_samples_per_unseen_map: int = 40,
    val_seen_total: int = 200,
):
    """
    Build train/val_seen/val_unseen datasets for V2 dataset with mixed problem sizes (p20/p50).
    
    Data split strategy:
    1. Randomly select `num_unseen_maps` maps as completely unseen (val_unseen)
    2. For remaining maps, randomly shuffle instances within each map:
       - 80% of instances -> training
       - 20% of instances -> val_seen (randomly sampled, not sequential)
    
    This ensures that val_seen uses the same satellite images seen during training,
    but with different TSP problem instances (different node distributions).
    
    Args:
        dataset_root: Path to the V2 dataset root (e.g., .../Gen_dataset_V2/Gen_dataset)
        split_seed: Random seed for reproducible splits
        train_ratio: Ratio of instances used for training (default 0.8)
        num_unseen_maps: Number of maps to hold out completely for unseen validation
        val_samples_per_unseen_map: Number of samples per unseen map for validation
        val_seen_total: Total number of samples for seen validation (across all maps)
    
    Returns:
        dict with keys:
            - 'train_p20': list of dataset configs for 20-node training
            - 'train_p50': list of dataset configs for 50-node training
            - 'val_seen_p20': list of dataset configs for 20-node seen validation
            - 'val_seen_p50': list of dataset configs for 50-node seen validation
            - 'val_unseen_p20': list of dataset configs for 20-node unseen validation
            - 'val_unseen_p50': list of dataset configs for 50-node unseen validation
            - 'unseen_map_names': list of unseen map folder names
    """
    import random as rnd
    rnd.seed(split_seed)
    np.random.seed(split_seed)
    
    # Collect all valid map folders
    all_maps = []
    
    if not os.path.exists(dataset_root):
        raise ValueError(f"Dataset root does not exist: {dataset_root}")
    
    # Iterate through all region folders
    for region_name in os.listdir(dataset_root):
        region_path = os.path.join(dataset_root, region_name)
        if not os.path.isdir(region_path):
            continue
        
        # Check if it's a coordinate folder (e.g., 19.940688_110.276704)
        if '_' not in region_name:
            continue
        
        # Iterate through map subfolders
        for map_folder in os.listdir(region_path):
            map_path = os.path.join(region_path, map_folder)
            if not os.path.isdir(map_path):
                continue
            
            # Check for required files (p20 and p50 NPZ files)
            npz_p20_files = glob.glob(os.path.join(map_path, '*_p20.npz'))
            npz_p50_files = glob.glob(os.path.join(map_path, '*_p50.npz'))
            # Prefer higher-quality road network mask if available; fallback to mask_prob basemap.
            roadnet_files = glob.glob(os.path.join(map_path, 'roadnet_*.png'))
            basemap_files = roadnet_files if roadnet_files else glob.glob(os.path.join(map_path, 'mask_prob_*.tif'))
            satdino_fmap_files = glob.glob(os.path.join(map_path, 'satdino_fmap_*.npy'))
            satdino_emb_files = glob.glob(os.path.join(map_path, 'satdino_emb_*.npy'))
            
            # Must have at least one npz file and basemap
            if not basemap_files:
                continue
            if not npz_p20_files and not npz_p50_files:
                continue
            
            map_info = {
                'map_path': map_path,
                'map_name': f"{region_name}/{map_folder}",
                'region': region_name,
                'basemap_path': basemap_files[0],
                'satdino_fmap_path': satdino_fmap_files[0] if satdino_fmap_files else None,
                'satdino_emb_path': satdino_emb_files[0] if satdino_emb_files else None,
                'npz_p20_path': npz_p20_files[0] if npz_p20_files else None,
                'npz_p50_path': npz_p50_files[0] if npz_p50_files else None,
            }
            all_maps.append(map_info)
    
    print(f"[V2 Dataset] Found {len(all_maps)} valid maps")
    
    if len(all_maps) < num_unseen_maps + 1:
        raise ValueError(f"Not enough maps ({len(all_maps)}) to hold out {num_unseen_maps} for unseen validation")
    
    # Randomly shuffle and split maps
    rnd.shuffle(all_maps)
    unseen_maps = all_maps[:num_unseen_maps]
    train_maps = all_maps[num_unseen_maps:]
    
    unseen_map_names = [m['map_name'] for m in unseen_maps]
    print(f"[V2 Dataset] Unseen maps ({num_unseen_maps}): {unseen_map_names}")
    print(f"[V2 Dataset] Training maps: {len(train_maps)}")
    
    # Helper function to create dataset config
    def create_dataset_config(map_info, npz_path, indices, suffix):
        """Create a dataset configuration dict."""
        return {
            'name': f"{map_info['map_name']}_{suffix}",
            'npz_path': npz_path,
            'basemap_path': map_info['basemap_path'],
            'satdino_fmap_path': map_info['satdino_fmap_path'],
            'satdino_emb_path': map_info['satdino_emb_path'],
            'indices': indices,  # Specific instance indices to use
            'region': map_info['region'],
        }
    
    # Build unseen validation datasets
    val_unseen_p20 = []
    val_unseen_p50 = []
    
    for map_info in unseen_maps:
        # P20
        if map_info['npz_p20_path']:
            data = np.load(map_info['npz_p20_path'], allow_pickle=True)
            total_instances = data['matched_node_norm'].shape[0]
            # Randomly select val_samples_per_unseen_map instances
            all_indices = np.arange(total_instances)
            np.random.shuffle(all_indices)
            selected_indices = all_indices[:min(val_samples_per_unseen_map, total_instances)].tolist()
            val_unseen_p20.append(create_dataset_config(
                map_info, map_info['npz_p20_path'], selected_indices, 'unseen_p20'
            ))
        
        # P50
        if map_info['npz_p50_path']:
            data = np.load(map_info['npz_p50_path'], allow_pickle=True)
            total_instances = data['matched_node_norm'].shape[0]
            all_indices = np.arange(total_instances)
            np.random.shuffle(all_indices)
            selected_indices = all_indices[:min(val_samples_per_unseen_map, total_instances)].tolist()
            val_unseen_p50.append(create_dataset_config(
                map_info, map_info['npz_p50_path'], selected_indices, 'unseen_p50'
            ))
    
    # Build training and seen validation datasets
    train_p20 = []
    train_p50 = []
    val_seen_p20_all = []  # Collect all potential val_seen samples
    val_seen_p50_all = []
    
    for map_info in train_maps:
        # P20
        if map_info['npz_p20_path']:
            data = np.load(map_info['npz_p20_path'], allow_pickle=True)
            total_instances = data['matched_node_norm'].shape[0]
            
            # Randomly shuffle all indices
            all_indices = np.arange(total_instances)
            np.random.shuffle(all_indices)
            
            # Split: 80% train, 20% val_seen
            split_point = int(train_ratio * total_instances)
            train_indices = all_indices[:split_point].tolist()
            val_indices = all_indices[split_point:].tolist()
            
            train_p20.append(create_dataset_config(
                map_info, map_info['npz_p20_path'], train_indices, 'train_p20'
            ))
            
            # Store val_seen candidates with map info
            for idx in val_indices:
                val_seen_p20_all.append({
                    'map_info': map_info,
                    'npz_path': map_info['npz_p20_path'],
                    'index': idx,
                })
        
        # P50
        if map_info['npz_p50_path']:
            data = np.load(map_info['npz_p50_path'], allow_pickle=True)
            total_instances = data['matched_node_norm'].shape[0]
            
            all_indices = np.arange(total_instances)
            np.random.shuffle(all_indices)
            
            split_point = int(train_ratio * total_instances)
            train_indices = all_indices[:split_point].tolist()
            val_indices = all_indices[split_point:].tolist()
            
            train_p50.append(create_dataset_config(
                map_info, map_info['npz_p50_path'], train_indices, 'train_p50'
            ))
            
            for idx in val_indices:
                val_seen_p50_all.append({
                    'map_info': map_info,
                    'npz_path': map_info['npz_p50_path'],
                    'index': idx,
                })
    
    # Randomly sample val_seen_total samples from all val_seen candidates
    rnd.shuffle(val_seen_p20_all)
    rnd.shuffle(val_seen_p50_all)
    
    val_seen_p20_selected = val_seen_p20_all[:min(val_seen_total, len(val_seen_p20_all))]
    val_seen_p50_selected = val_seen_p50_all[:min(val_seen_total, len(val_seen_p50_all))]
    
    # Group selected samples by map for efficient loading
    def group_by_map(samples):
        """Group samples by map and create dataset configs."""
        from collections import defaultdict
        map_to_indices = defaultdict(list)
        map_to_info = {}
        
        for sample in samples:
            key = sample['npz_path']
            map_to_indices[key].append(sample['index'])
            map_to_info[key] = sample['map_info']
        
        result = []
        for npz_path, indices in map_to_indices.items():
            map_info = map_to_info[npz_path]
            suffix = 'seen_p20' if '_p20.npz' in npz_path else 'seen_p50'
            result.append(create_dataset_config(map_info, npz_path, indices, suffix))
        
        return result
    
    val_seen_p20 = group_by_map(val_seen_p20_selected)
    val_seen_p50 = group_by_map(val_seen_p50_selected)
    
    # Print summary
    print(f"\n[V2 Dataset Split Summary]")
    print(f"  Training P20: {len(train_p20)} maps")
    print(f"  Training P50: {len(train_p50)} maps")
    print(f"  Val Seen P20: {len(val_seen_p20)} maps, ~{len(val_seen_p20_selected)} samples")
    print(f"  Val Seen P50: {len(val_seen_p50)} maps, ~{len(val_seen_p50_selected)} samples")
    print(f"  Val Unseen P20: {len(val_unseen_p20)} maps, ~{num_unseen_maps * val_samples_per_unseen_map} samples")
    print(f"  Val Unseen P50: {len(val_unseen_p50)} maps, ~{num_unseen_maps * val_samples_per_unseen_map} samples")
    
    return {
        'train_p20': train_p20,
        'train_p50': train_p50,
        'val_seen_p20': val_seen_p20,
        'val_seen_p50': val_seen_p50,
        'val_unseen_p20': val_unseen_p20,
        'val_unseen_p50': val_unseen_p50,
        'unseen_map_names': unseen_map_names,
    }


# ============================================================
# Edge Processing Functions
# ============================================================

def build_visible_edges_for_batch(
    coords: torch.Tensor,
    euclid_dist: torch.Tensor,
    roi_size: int = 64,
    img_size: int = 128,
    max_edges_per_sample: int = 100,
    require_mutual_visibility: bool = True,
) -> tuple:
    """
    Vectorized version: Build edges only between visible node pairs.
    
    This implementation is ~50-100x faster than the loop version by:
    - Using torch.sort on flattened (B, N*N) distance matrix
    - Using torch.gather for index selection
    - Vectorized mask computation without Python loops
    
    Args:
        coords: (B, N, 2) node coordinates
        euclid_dist: (B, N, N) Euclidean distance matrix
        roi_size: ROI window size
        img_size: full image size
        max_edges_per_sample: max edges to sample per sample
        require_mutual_visibility: If True, only include edges where both nodes
                                   can see each other (symmetric visibility).
                                   This ensures that when predicting edge (i,j),
                                   node i can see j AND node j can see i in their
                                   respective ROIs. Default: True (recommended).
        
    Returns:
        src: (B, E) source indices
        dst: (B, E) destination indices
        edge_valid: (B, E) valid mask
    """
    B, N, _ = coords.shape
    device = coords.device
    E = max_edges_per_sample
    
    # 1. Visibility Mask (B, N, N)
    visible_mask = find_visible_nodes_in_roi(coords, roi_size, img_size)
    
    # CRITICAL FIX: Enforce mutual (symmetric) visibility
    # visible_mask[b,i,j] = True means j is in i's ROI
    # For edge prediction, we need BOTH:
    #   - j in i's ROI (so i can extract features of j)
    #   - i in j's ROI (so j can extract features of i)
    # This ensures both nodes have sufficient context for edge prediction
    if require_mutual_visibility:
        visible_mask = visible_mask & visible_mask.transpose(1, 2)
    
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
    visible_mask = visible_mask & ~eye
    
    # 2. Mask distances: set invisible edges to Infinity
    masked_dist = euclid_dist.clone()
    masked_dist[~visible_mask] = float('inf')
    
    # 3. Flatten to (B, N*N) for global sorting per sample
    flat_dist = masked_dist.view(B, -1)
    
    # 4. Sort all edges by distance (ascending, inf goes to end)
    sorted_vals, sorted_indices = torch.sort(flat_dist, dim=1)
    
    # 5. Determine valid counts per batch
    valid_counts = visible_mask.view(B, -1).sum(dim=1)  # (B,)
    
    # 6. Build selection indices for stratified sampling
    k_near = E // 2
    k_far = E - k_near
    
    # Range [0, 1, ..., E-1]
    range_vec = torch.arange(E, device=device).unsqueeze(0).expand(B, -1)
    
    # Default: take indices 0, 1, 2, ... E-1 (nearest edges)
    gather_idx = range_vec.clone()
    
    # For batches with valid_count > E: stratified sampling (near + far)
    stratify_mask = valid_counts > E
    if stratify_mask.any():
        # Indices k_near to E-1 should come from tail (farthest visible edges)
        tail_starts = valid_counts[stratify_mask] - k_far
        far_offsets = torch.arange(k_far, device=device).unsqueeze(0) + tail_starts.unsqueeze(1)
        gather_idx[stratify_mask, k_near:] = far_offsets
    
    # Clamp to valid range (safety for edge cases)
    gather_idx = gather_idx.clamp(max=flat_dist.size(1) - 1)
    
    # 7. Gather the actual flat indices from sorted list
    final_flat_indices = torch.gather(sorted_indices, 1, gather_idx)
    
    # 8. Convert flat indices back to (src, dst)
    # flat_idx = src * N + dst => src = flat // N, dst = flat % N
    src = torch.div(final_flat_indices, N, rounding_mode='floor')
    dst = final_flat_indices % N
    
    # 9. Compute valid mask (vectorized)
    edge_valid = range_vec < valid_counts.unsqueeze(1)
    
    # Zero out invalid positions for cleanliness
    src = src.masked_fill(~edge_valid, 0)
    dst = dst.masked_fill(~edge_valid, 0)
    
    return src, dst, edge_valid


def gather_edge_values(mat: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Gather mat[b, i, j] for edges (i=src, j=dst)."""
    B, E = src.shape
    b_idx = torch.arange(B, device=mat.device).unsqueeze(1).expand(B, E)
    return mat[b_idx, src, dst]


# ============================================================
# Experiment Tracking Helpers
# ============================================================

def build_roi_experiment_config(args, use_all_args: bool = True) -> dict:
    """
    Build experiment configuration for ROI-based pretraining.
    
    Args:
        args: Argument namespace from argparse
        use_all_args: If True, extract all arguments from args automatically.
                     If False, use the legacy fixed set of parameters.
    
    Returns:
        Dictionary of configuration parameters
    """
    if use_all_args:
        # Automatically extract all arguments from args
        config = {}
        for key, value in vars(args).items():
            # Skip internal/private attributes
            if key.startswith('_'):
                continue
            # Skip local_rank (DDP internal)
            if key == 'local_rank':
                continue
            # Handle list values (like regions)
            if isinstance(value, list):
                value = ','.join(str(v) for v in value)
            # Handle None values
            if value is None:
                value = ""
            config[key] = value
        return config
    else:
        # Legacy fixed parameter set (for backward compatibility)
        return {
            # Training basics
            "distributed": getattr(args, 'distributed', False),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "clip_grad": getattr(args, 'clip_grad', 1.0),
            # Image/ROI parameters
            "img_size": args.img_size,
            "roi_size": args.roi_size,
            "patch_size": args.patch_size,
            # Model architecture
            "embedding_dim": args.embedding_dim,
            "num_img_layers": args.num_img_layers,
            "num_graph_layers": args.num_graph_layers,
            "num_fusion_layers": args.num_fusion_layers,
            "num_heads": args.num_heads,
            "topk_visible": args.topk_visible,
            # Edge prediction
            "num_bins": args.num_bins,
            "max_edges_per_sample": args.max_edges_per_sample,
            # Dataset
            "dataset_root": args.dataset_root,
            "npz_suffix": getattr(args, 'npz_suffix', '_npz'),
            "problem_size": args.problem_size,
            "regions": ','.join(args.regions) if isinstance(args.regions, list) else args.regions,
            "num_batches_per_epoch": getattr(args, 'num_batches_per_epoch', 200),
            # Validation
            "val_interval": args.val_interval,
            "val_batches": getattr(args, 'val_batches', 50),
            "save_dir": args.save_dir,
        }


def build_roi_performance_metrics(
    best_val: float,
    best_val_metrics: dict,
    final_train_metrics: dict,
    best_epoch: int,
    training_duration: float,
    training_status: str
) -> dict:
    """Build performance metrics for ROI-based pretraining."""
    return {
        "best_val_loss": round(best_val, 4) if best_val < 1e9 else "",
        "best_epoch": best_epoch if best_epoch > 0 else "",
        "final_train_loss": round(final_train_metrics.get('loss', 0), 4) if final_train_metrics else "",
        "training_time_hours": round(training_duration, 2),
        "status": training_status,
    }


# ============================================================
# Geometric Transformation for Unsupervised Consistency Loss
# ============================================================

def apply_d8_transform(
    coords: torch.Tensor, 
    fmap: torch.Tensor, 
    transform_id: int
) -> tuple:
    """
    Apply D8 group (dihedral group of square) geometric transformations on GPU tensors.
    
    The D8 group consists of 8 symmetry operations of a square:
        0: Identity (no transformation)
        1: Rot90 CCW (counter-clockwise 90 degrees rotation)
        2: Rot180 (180 degrees rotation)
        3: Rot270 CCW (counter-clockwise 270 degrees = clockwise 90 degrees)
        4: Flip Horizontal (flip along vertical axis, x -> 1-x)
        5: Flip Vertical (flip along horizontal axis, y -> 1-y)
        6: Transpose (flip along main diagonal, swap x and y)
        7: Anti-Transpose (flip along anti-diagonal)
    
    Args:
        coords: (B, N, 2) node coordinates in [0, 1] range
        fmap: (B, C, H, W) feature map (e.g., SatDINO features)
        transform_id: int in [0, 7] specifying which transformation to apply
        
    Returns:
        coords_aug: (B, N, 2) transformed coordinates
        fmap_aug: (B, C, H, W) transformed feature map
        
    Note:
        The transformations are designed so that coords_aug and fmap_aug are
        semantically consistent - i.e., the point at coords_aug[b,i] corresponds
        to the same location in fmap_aug as coords[b,i] did in fmap.
    """
    # Clone to avoid modifying original tensors
    coords_aug = coords.clone()
    fmap_aug = fmap.clone()
    
    x, y = coords_aug[..., 0], coords_aug[..., 1]
    
    if transform_id == 0:
        # Identity - no change
        pass
    
    elif transform_id == 1:
        # Rot90 CCW: (x, y) -> (y, 1-x)
        # Feature map: transpose then flip along H (vertical flip after transpose)
        coords_aug = torch.stack([y, 1.0 - x], dim=-1)
        fmap_aug = fmap_aug.transpose(-1, -2).flip(dims=[-2])
    
    elif transform_id == 2:
        # Rot180: (x, y) -> (1-x, 1-y)
        # Feature map: flip both H and W
        coords_aug = torch.stack([1.0 - x, 1.0 - y], dim=-1)
        fmap_aug = fmap_aug.flip(dims=[-1, -2])
    
    elif transform_id == 3:
        # Rot270 CCW (= Rot90 CW): (x, y) -> (1-y, x)
        # Feature map: transpose then flip along W (horizontal flip after transpose)
        coords_aug = torch.stack([1.0 - y, x], dim=-1)
        fmap_aug = fmap_aug.transpose(-1, -2).flip(dims=[-1])
    
    elif transform_id == 4:
        # Flip Horizontal: (x, y) -> (1-x, y)
        # Feature map: flip along W dimension
        coords_aug = torch.stack([1.0 - x, y], dim=-1)
        fmap_aug = fmap_aug.flip(dims=[-1])
    
    elif transform_id == 5:
        # Flip Vertical: (x, y) -> (x, 1-y)
        # Feature map: flip along H dimension
        coords_aug = torch.stack([x, 1.0 - y], dim=-1)
        fmap_aug = fmap_aug.flip(dims=[-2])
    
    elif transform_id == 6:
        # Transpose (main diagonal): (x, y) -> (y, x)
        # Feature map: transpose H and W
        coords_aug = torch.stack([y, x], dim=-1)
        fmap_aug = fmap_aug.transpose(-1, -2)
    
    elif transform_id == 7:
        # Anti-Transpose (anti-diagonal): (x, y) -> (1-y, 1-x)
        # Feature map: transpose then flip both H and W
        coords_aug = torch.stack([1.0 - y, 1.0 - x], dim=-1)
        fmap_aug = fmap_aug.transpose(-1, -2).flip(dims=[-1, -2])
    
    else:
        raise ValueError(f"Invalid transform_id: {transform_id}. Must be in [0, 7].")
    
    return coords_aug, fmap_aug


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Extract off-diagonal elements of a square matrix."""
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _get_model_raw(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP and torch.compile to get the raw model."""
    if hasattr(model, 'module'):
        # DDP wrapped
        return model.module
    elif hasattr(model, '_orig_mod'):
        # torch.compile wrapped
        if hasattr(model._orig_mod, 'module'):
            # torch.compile wrapping DDP
            return model._orig_mod.module
        else:
            return model._orig_mod
    return model


def calc_consistency_loss(
    model: torch.nn.Module,
    satdino_fmap: torch.Tensor,
    coords: torch.Tensor,
    lambda_inv: float = 1.0,
    lambda_var: float = 1.0,
    lambda_cov: float = 0.04,
    var_threshold: float = 1.0,
) -> tuple:
    """
    Feature-level VICReg consistency loss using geometric transformations.
    
    This loss enforces that the model's visual embeddings (node_embeddings) are
    invariant to geometric transformations. Unlike output-level consistency loss,
    this approach:
    
    1. Prevents "geometric shortcut" - model can't cheat by relying on euclid_dist
       since node_embeddings are pure visual features without edge_geom.
    2. Uses VICReg-style regularization to prevent representation collapse.
    
    VICReg Loss Components:
        - Invariance: MSE between original and augmented node embeddings
        - Variance: Encourage embedding dimensions to have high variance (prevent collapse)
        - Covariance: Decorrelate embedding dimensions (prevent redundancy)
    
    Args:
        model: The edge prediction model (must have get_node_embeddings method)
        satdino_fmap: (B, C, H, W) original SatDINO feature map
        coords: (B, N, 2) original node coordinates in [0, 1]
        lambda_inv: Weight for invariance loss (default: 1.0)
        lambda_var: Weight for variance loss (default: 1.0)
        lambda_cov: Weight for covariance loss (default: 0.04)
        var_threshold: Target std threshold for variance loss (default: 1.0)
                      Embeddings are typically LayerNorm'd, so 1.0 is reasonable.
        
    Returns:
        loss: Total VICReg loss scalar
        loss_dict: Dictionary with individual loss components for logging
        
    Reference:
        Bardes et al., "VICReg: Variance-Invariance-Covariance Regularization
        for Self-Supervised Learning", ICLR 2022
    """
    import torch.nn.functional as F
    
    # Randomly select a non-identity transformation (exclude 0 = identity)
    aug_id = random.randint(1, 7)
    
    # Apply geometric transformation on GPU
    coords_aug, fmap_aug = apply_d8_transform(coords, satdino_fmap, aug_id)
    
    # Get raw model (unwrap DDP/compile)
    model_raw = _get_model_raw(model)
    
    # Extract pure visual features (node embeddings) - NO edge_geom involved
    # This forces the model to learn rotation-invariant visual features
    # Shape: (B, N, D) where D is embedding_dim
    feat_orig = model_raw.get_node_embeddings(satdino_fmap, coords)
    feat_aug = model_raw.get_node_embeddings(fmap_aug, coords_aug)
    
    B, N, D = feat_orig.shape
    
    # Flatten to (B*N, D) for computing statistics
    x = feat_orig.reshape(-1, D)  # (B*N, D)
    y = feat_aug.reshape(-1, D)   # (B*N, D)
    
    # ==========================================
    # 1. Invariance Loss (MSE)
    # ==========================================
    # Visual features should be the same after geometric transformation
    loss_inv = F.mse_loss(x, y)
    
    # ==========================================
    # 2. Variance Loss (prevent collapse to constant)
    # ==========================================
    # Encourage each dimension to have std >= var_threshold
    # This prevents the model from outputting constant values
    std_x = torch.sqrt(x.var(dim=0) + 1e-4)  # (D,)
    std_y = torch.sqrt(y.var(dim=0) + 1e-4)  # (D,)
    loss_var = torch.mean(F.relu(var_threshold - std_x)) + torch.mean(F.relu(var_threshold - std_y))
    
    # ==========================================
    # 3. Covariance Loss (prevent dimension collapse)
    # ==========================================
    # Decorrelate different dimensions to prevent redundancy
    # This encourages the model to use all embedding dimensions effectively
    x_centered = x - x.mean(dim=0)
    y_centered = y - y.mean(dim=0)
    
    cov_x = (x_centered.T @ x_centered) / (x.shape[0] - 1)  # (D, D)
    cov_y = (y_centered.T @ y_centered) / (y.shape[0] - 1)  # (D, D)
    
    # Only penalize off-diagonal elements (correlations between different dimensions)
    loss_cov = _off_diagonal(cov_x).pow_(2).sum().div(D) + \
               _off_diagonal(cov_y).pow_(2).sum().div(D)
    
    # ==========================================
    # Total Loss
    # ==========================================
    loss = lambda_inv * loss_inv + lambda_var * loss_var + lambda_cov * loss_cov
    
    loss_dict = {
        'inv': loss_inv.item(),
        'var': loss_var.item(),
        'cov': loss_cov.item(),
    }
    
    return loss, loss_dict


def calc_edge_consistency_loss(
    model: torch.nn.Module,
    satdino_fmap: torch.Tensor,
    coords: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_valid: torch.Tensor | None = None,
    lambda_inv: float = 1.0,
    lambda_var: float = 1.0,
    lambda_cov: float = 0.04,
    var_threshold: float = 1.0,
) -> tuple:
    """
    Edge-level VICReg consistency loss using geometric transformations (D8).

    This is the edge-version of `calc_consistency_loss()`.
    Instead of enforcing invariance on node embeddings, it enforces invariance on
    **edge/path embeddings** that are actually used by edge classification models
    (e.g., `model_type=compare`).

    Requirements:
        - model must implement `get_edge_embeddings(satdino_fmap, coords, src, dst) -> (B, E, D)`
          returning pure visual edge embeddings (no euclid_dist / edge_geom).

    Args:
        model: Model (DDP/compile wrapped allowed)
        satdino_fmap: (B, C, H, W) SatDINO fmap
        coords: (B, N, 2) node coords in [0,1]
        src/dst: (B, E) edge indices
        edge_valid: (B, E) optional mask (1/0 or bool) to ignore invalid edges
        lambda_inv/lambda_var/lambda_cov/var_threshold: VICReg hyperparameters

    Returns:
        loss: scalar
        loss_dict: {'inv','var','cov'}
    """
    import torch.nn.functional as F

    # Randomly select a non-identity transformation (exclude 0 = identity)
    aug_id = random.randint(1, 7)
    coords_aug, fmap_aug = apply_d8_transform(coords, satdino_fmap, aug_id)

    # Get raw model (unwrap DDP/compile)
    model_raw = _get_model_raw(model)

    # Extract pure visual edge embeddings (B, E, D)
    feat_orig = model_raw.get_edge_embeddings(satdino_fmap, coords, src, dst)
    feat_aug = model_raw.get_edge_embeddings(fmap_aug, coords_aug, src, dst)

    B, E, D = feat_orig.shape

    # Flatten to (B*E, D)
    x = feat_orig.reshape(-1, D)
    y = feat_aug.reshape(-1, D)

    # Optional mask for invalid edges
    if edge_valid is not None:
        m = edge_valid.reshape(-1).bool()
        if m.any():
            x = x[m]
            y = y[m]

    # Not enough samples to compute statistics
    if x.shape[0] < 2:
        loss = torch.tensor(0.0, device=satdino_fmap.device)
        return loss, {'inv': 0.0, 'var': 0.0, 'cov': 0.0}

    # 1) Invariance
    loss_inv = F.mse_loss(x, y)

    # 2) Variance
    std_x = torch.sqrt(x.var(dim=0) + 1e-4)
    std_y = torch.sqrt(y.var(dim=0) + 1e-4)
    loss_var = torch.mean(F.relu(var_threshold - std_x)) + torch.mean(F.relu(var_threshold - std_y))

    # 3) Covariance (off-diagonal)
    x_centered = x - x.mean(dim=0)
    y_centered = y - y.mean(dim=0)
    cov_x = (x_centered.T @ x_centered) / (x.shape[0] - 1)
    cov_y = (y_centered.T @ y_centered) / (y.shape[0] - 1)
    loss_cov = _off_diagonal(cov_x).pow_(2).sum().div(D) + _off_diagonal(cov_y).pow_(2).sum().div(D)

    loss = lambda_inv * loss_inv + lambda_var * loss_var + lambda_cov * loss_cov

    return loss, {'inv': loss_inv.item(), 'var': loss_var.item(), 'cov': loss_cov.item()}
