"""
FMoW Unsupervised Data Loader for Mixed Training

This module provides a data loader for FMoW satellite images that can be mixed
with supervised training data. Since FMoW data lacks path planning labels,
it is used only for unsupervised consistency loss training.

Usage:
    loader = FMoWUnsupervisedLoader(
        fmow_root='../../../MMDataset/fmow_unsupervised_5k',
        device='cuda'
    )
    
    # Get a batch of SatDINO feature maps for consistency loss
    satdino_fmaps = loader.sample_batch(batch_size=32)  # [B, 384, 14, 14]
"""

import os
import numpy as np
import torch
from glob import glob
import random


class FMoWUnsupervisedLoader:
    """
    Loader for FMoW unsupervised SatDINO feature maps.
    
    The FMoW embeddings are organized as:
        fmow_root/
            fmow_{category}/
                satdino_fmap_{idx}_{country}_{lat}_{lon}.npy  # [384, 14, 14]
    
    These feature maps can be used for:
    1. Consistency loss (geometric invariance training)
    2. Feature distribution regularization
    3. Domain adaptation
    """
    
    def __init__(
        self,
        fmow_root: str,
        device: str = 'cuda',
        cache_in_memory: bool = False,
        seed: int = 42,
    ):
        """
        Initialize the FMoW unsupervised loader.
        
        Args:
            fmow_root: Path to fmow_unsupervised_5k directory
            device: Device to load tensors to
            cache_in_memory: If True, load all fmaps into memory (faster but uses ~1.5GB RAM)
            seed: Random seed for reproducibility
        """
        self.fmow_root = fmow_root
        self.device = device
        self.cache_in_memory = cache_in_memory
        
        # Find all fmap files
        self.fmap_files = sorted(glob(os.path.join(fmow_root, '**', 'satdino_fmap_*.npy'), recursive=True))
        
        if len(self.fmap_files) == 0:
            raise ValueError(f"No satdino_fmap_*.npy files found in {fmow_root}")
        
        print(f"[FMoWLoader] Found {len(self.fmap_files)} feature maps")
        
        # Extract metadata from filenames for balanced sampling
        self.file_metadata = []
        for f in self.fmap_files:
            dirname = os.path.basename(os.path.dirname(f))
            category = dirname.replace('fmow_', '')
            basename = os.path.basename(f)
            # Format: satdino_fmap_{idx}_{country}_{lat}_{lon}.npy
            parts = basename.replace('satdino_fmap_', '').replace('.npy', '').split('_')
            if len(parts) >= 2:
                country = parts[1]
            else:
                country = 'UNK'
            self.file_metadata.append({
                'path': f,
                'category': category,
                'country': country,
            })
        
        # Group by category for balanced sampling
        self.category_to_files = {}
        for meta in self.file_metadata:
            cat = meta['category']
            if cat not in self.category_to_files:
                self.category_to_files[cat] = []
            self.category_to_files[cat].append(meta['path'])
        
        self.categories = list(self.category_to_files.keys())
        print(f"[FMoWLoader] {len(self.categories)} categories")
        
        # Optional: cache in memory
        self.memory_cache = None
        if cache_in_memory:
            print("[FMoWLoader] Loading all fmaps into memory...")
            self.memory_cache = {}
            for f in self.fmap_files:
                self.memory_cache[f] = np.load(f)  # [384, 14, 14]
            print(f"[FMoWLoader] Cached {len(self.memory_cache)} fmaps in memory")
        
        # Random state
        self.rng = np.random.default_rng(seed)
    
    def _load_fmap(self, path: str) -> np.ndarray:
        """Load a single feature map."""
        if self.memory_cache is not None:
            return self.memory_cache[path]
        return np.load(path)
    
    def sample_batch(self, batch_size: int, balanced_categories: bool = True) -> torch.Tensor:
        """
        Sample a batch of SatDINO feature maps.
        
        Args:
            batch_size: Number of feature maps to sample
            balanced_categories: If True, sample evenly across categories
            
        Returns:
            fmaps: (B, 384, 14, 14) tensor of SatDINO feature maps
        """
        if balanced_categories:
            # Sample evenly across categories
            samples_per_cat = max(1, batch_size // len(self.categories))
            selected_files = []
            
            # Shuffle categories each time
            shuffled_cats = self.rng.permutation(self.categories)
            
            for cat in shuffled_cats:
                cat_files = self.category_to_files[cat]
                n_select = min(samples_per_cat, len(cat_files))
                selected = self.rng.choice(cat_files, size=n_select, replace=False)
                selected_files.extend(selected)
                if len(selected_files) >= batch_size:
                    break
            
            # Trim to exact batch_size
            selected_files = selected_files[:batch_size]
            
            # If not enough, fill randomly
            if len(selected_files) < batch_size:
                remaining = batch_size - len(selected_files)
                extra = self.rng.choice(self.fmap_files, size=remaining, replace=False)
                selected_files.extend(extra)
        else:
            # Simple random sampling
            selected_files = self.rng.choice(self.fmap_files, size=batch_size, replace=False)
        
        # Load feature maps
        fmaps = np.stack([self._load_fmap(f) for f in selected_files], axis=0)  # [B, 384, 14, 14]
        
        return torch.from_numpy(fmaps).float().to(self.device)
    
    def sample_with_random_coords(
        self, 
        batch_size: int, 
        problem_size: int = 20,
    ) -> tuple:
        """
        Sample feature maps with randomly generated node coordinates.
        
        This is useful for consistency loss training where we don't need
        actual routing labels, just feature maps and random node positions.
        
        Args:
            batch_size: Number of samples
            problem_size: Number of nodes per sample
            
        Returns:
            satdino_fmaps: (B, 384, 14, 14) SatDINO feature maps
            coords: (B, N, 2) random node coordinates in [0, 1]
        """
        fmaps = self.sample_batch(batch_size)  # [B, 384, 14, 14]
        
        # Generate random node coordinates in [0, 1] range
        coords = torch.rand(batch_size, problem_size, 2, device=self.device)
        
        return fmaps, coords
    
    def __len__(self):
        return len(self.fmap_files)
    
    def get_stats(self) -> dict:
        """Get dataset statistics."""
        category_counts = {cat: len(files) for cat, files in self.category_to_files.items()}
        return {
            'total_files': len(self.fmap_files),
            'num_categories': len(self.categories),
            'category_counts': category_counts,
            'cached_in_memory': self.memory_cache is not None,
        }


def calc_fmow_consistency_loss(
    model: torch.nn.Module,
    fmow_loader: FMoWUnsupervisedLoader,
    batch_size: int,
    problem_size: int = 20,
    device: str = 'cuda',
    lambda_inv: float = 1.0,
    lambda_var: float = 1.0,
    lambda_cov: float = 0.04,
    var_threshold: float = 1.0,
) -> tuple:
    """
    Feature-level VICReg consistency loss using FMoW unsupervised data.
    
    This function samples FMoW feature maps and random coordinates,
    then computes VICReg consistency loss on node embeddings (pure visual features).
    
    Unlike output-level consistency, this approach:
    1. Forces the visual encoder to learn rotation-invariant features
    2. Cannot be "cheated" by geometric shortcuts (euclid_dist)
    3. Uses VICReg regularization to prevent representation collapse
    
    Args:
        model: The edge prediction model (must have get_node_embeddings method)
        fmow_loader: FMoW data loader
        batch_size: Number of samples
        problem_size: Number of nodes per sample
        device: Compute device
        lambda_inv: Weight for invariance loss (default: 1.0)
        lambda_var: Weight for variance loss (default: 1.0)
        lambda_cov: Weight for covariance loss (default: 0.04)
        var_threshold: Target std threshold for variance loss (default: 1.0)
        
    Returns:
        loss: Total VICReg loss scalar
        loss_dict: Dictionary with individual loss components for logging
    """
    import torch.nn.functional as F
    from utils_pretrain import apply_d8_transform, _get_model_raw, _off_diagonal
    
    # Sample FMoW feature maps with random coordinates
    satdino_fmap, coords = fmow_loader.sample_with_random_coords(
        batch_size, problem_size
    )
    
    # Random geometric transformation
    aug_id = np.random.randint(1, 8)  # 1-7 (exclude identity)
    coords_aug, fmap_aug = apply_d8_transform(coords, satdino_fmap, aug_id)
    
    # Get raw model (unwrap DDP/compile)
    model_raw = _get_model_raw(model)
    
    # Extract pure visual features (node embeddings) - NO edge_geom involved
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
    loss_inv = F.mse_loss(x, y)
    
    # ==========================================
    # 2. Variance Loss (prevent collapse to constant)
    # ==========================================
    std_x = torch.sqrt(x.var(dim=0) + 1e-4)  # (D,)
    std_y = torch.sqrt(y.var(dim=0) + 1e-4)  # (D,)
    loss_var = torch.mean(F.relu(var_threshold - std_x)) + torch.mean(F.relu(var_threshold - std_y))
    
    # ==========================================
    # 3. Covariance Loss (prevent dimension collapse)
    # ==========================================
    x_centered = x - x.mean(dim=0)
    y_centered = y - y.mean(dim=0)
    
    cov_x = (x_centered.T @ x_centered) / (x.shape[0] - 1)  # (D, D)
    cov_y = (y_centered.T @ y_centered) / (y.shape[0] - 1)  # (D, D)
    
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


def calc_fmow_edge_consistency_loss(
    model: torch.nn.Module,
    fmow_loader: FMoWUnsupervisedLoader,
    batch_size: int,
    problem_size: int = 20,
    num_edges: int = 100,
    device: str = 'cuda',
    lambda_inv: float = 1.0,
    lambda_var: float = 1.0,
    lambda_cov: float = 0.04,
    var_threshold: float = 1.0,
) -> tuple:
    """
    Edge-level VICReg consistency loss using FMoW unsupervised data.

    This is the edge-version of `calc_fmow_consistency_loss()`.
    It samples FMoW feature maps + random node coords, then builds random edges (src,dst),
    and applies VICReg on **edge/path embeddings** via `utils_pretrain.calc_edge_consistency_loss`.

    Requirements:
        - model must implement `get_edge_embeddings(satdino_fmap, coords, src, dst) -> (B, E, D)`

    Returns:
        loss: scalar
        loss_dict: {'inv','var','cov'}
    """
    from utils_pretrain import calc_edge_consistency_loss

    # Sample FMoW feature maps with random coordinates
    satdino_fmap, coords = fmow_loader.sample_with_random_coords(batch_size, problem_size)

    # Random edges
    E = int(num_edges)
    src = torch.randint(0, problem_size, (batch_size, E), device=satdino_fmap.device)
    dst = torch.randint(0, problem_size, (batch_size, E), device=satdino_fmap.device)
    # Ensure src != dst (simple resample where equal)
    same = src.eq(dst)
    if same.any():
        dst = torch.where(same, (dst + 1) % problem_size, dst)

    edge_valid = torch.ones(batch_size, E, device=satdino_fmap.device, dtype=torch.bool)

    loss, loss_dict = calc_edge_consistency_loss(
        model=model,
        satdino_fmap=satdino_fmap,
        coords=coords,
        src=src,
        dst=dst,
        edge_valid=edge_valid,
        lambda_inv=lambda_inv,
        lambda_var=lambda_var,
        lambda_cov=lambda_cov,
        var_threshold=var_threshold,
    )

    return loss, loss_dict


# Test code
if __name__ == '__main__':
    # Quick test
    fmow_root = '../../../MMDataset/fmow_unsupervised_5k'
    
    if os.path.exists(fmow_root):
        loader = FMoWUnsupervisedLoader(fmow_root, device='cuda', cache_in_memory=False)
        print("\nStats:", loader.get_stats())
        
        # Test sampling
        fmaps = loader.sample_batch(32)
        print(f"\nSampled batch shape: {fmaps.shape}")  # Should be [32, 384, 14, 14]
        
        fmaps, coords = loader.sample_with_random_coords(16, problem_size=20)
        print(f"FMaps shape: {fmaps.shape}, Coords shape: {coords.shape}")
    else:
        print(f"FMoW root not found: {fmow_root}")
