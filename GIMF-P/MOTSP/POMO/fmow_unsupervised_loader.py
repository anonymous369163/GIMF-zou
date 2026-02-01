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
    max_edges_per_sample: int = 50,  # Reduced from 100 to save memory
    device: str = 'cuda',
) -> torch.Tensor:
    """
    Calculate consistency loss using FMoW unsupervised data.
    
    This function samples FMoW feature maps and random coordinates,
    then computes consistency loss by comparing predictions under
    different geometric transformations.
    
    Memory-optimized: Uses no_grad for teacher prediction to reduce VRAM usage.
    
    Args:
        model: The edge prediction model
        fmow_loader: FMoW data loader
        batch_size: Number of samples
        problem_size: Number of nodes per sample
        max_edges_per_sample: Maximum edges for edge prediction (reduced for memory)
        device: Compute device
        
    Returns:
        loss: Consistency loss scalar
    """
    import torch.nn.functional as F
    from utils_pretrain import apply_d8_transform
    from roi_patch_modules import make_edge_geom_features, pairwise_euclidean
    
    # Sample FMoW feature maps with random coordinates
    satdino_fmap, coords = fmow_loader.sample_with_random_coords(
        batch_size, problem_size
    )
    
    # Build random edges (sample a subset of all possible edges)
    B, N = coords.shape[:2]
    all_edges = []
    for i in range(N):
        for j in range(N):
            if i != j:
                all_edges.append((i, j))
    
    # Sample random edges per batch
    num_edges = min(max_edges_per_sample, len(all_edges))
    sampled_edge_indices = np.random.choice(len(all_edges), size=num_edges, replace=False)
    sampled_edges = [all_edges[i] for i in sampled_edge_indices]
    
    src = torch.tensor([e[0] for e in sampled_edges], device=device).unsqueeze(0).expand(B, -1)
    dst = torch.tensor([e[1] for e in sampled_edges], device=device).unsqueeze(0).expand(B, -1)
    
    # Compute Euclidean distances
    euclid_dist = pairwise_euclidean(coords)  # [B, N, N]
    
    # Edge geometry features
    edge_geom = make_edge_geom_features(coords, src, dst, euclid_dist)
    
    # Random geometric transformation (prepare augmented inputs first)
    aug_id = np.random.randint(1, 8)  # 1-7 (exclude identity)
    coords_aug, fmap_aug = apply_d8_transform(coords, satdino_fmap, aug_id)
    edge_geom_aug = make_edge_geom_features(coords_aug, src, dst, euclid_dist)
    
    # Teacher prediction (original view) - no gradient needed
    # This saves significant VRAM by not storing activations for backward
    with torch.no_grad():
        pred_orig = model(satdino_fmap, coords, src, dst, edge_geom)
        target = pred_orig['reg'].clone()  # Clone to ensure it's detached
    
    # Clear some memory before student forward
    # Note: del is sufficient - PyTorch's caching allocator will reuse the memory
    # Do NOT use torch.cuda.empty_cache() here as it forces CUDA sync and hurts performance
    del satdino_fmap, coords, edge_geom, pred_orig
    
    # Student prediction (augmented view) - needs gradient for learning
    # This goes through model (including DDP wrapper) for proper gradient sync
    pred_aug = model(fmap_aug, coords_aug, src, dst, edge_geom_aug)
    pred_aug_reg = pred_aug['reg']
    
    # Consistency loss: student should match teacher
    loss = F.mse_loss(pred_aug_reg, target)
    
    return loss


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
