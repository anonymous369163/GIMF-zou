#!/usr/bin/env python3
"""
Training Logger Utilities
Encapsulates TensorBoard and Excel logging functionality for cleaner main training code.
"""

from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional, Any
import logging


class TrainingLogger:
    """
    Unified training logger that handles both TensorBoard and Excel logging.
    """
    
    def __init__(self, 
                 tb_dir: Optional[str] = None,
                 run_name: str = "experiment",
                 logger: Optional[logging.Logger] = None):
        """
        Initialize training logger.
        
        Args:
            tb_dir: TensorBoard log directory
            run_name: Experiment name for Excel tracking
            logger: Python logger for console output
        """
        self.run_name = run_name
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize TensorBoard writer
        self.tb_writer = None
        if tb_dir is not None:
            try:
                self.tb_writer = SummaryWriter(log_dir=tb_dir)
                self.logger.info(f"TensorBoard logging to: {tb_dir}")
            except Exception as e:
                self.logger.warning(f"Failed to create TensorBoard writer: {e}")
    
    def log_train_metrics(self, metrics: Dict[str, float], epoch: int):
        """
        Log training metrics to TensorBoard.
        
        Args:
            metrics: Dictionary of training metrics
            epoch: Current epoch number
        """
        if self.tb_writer is None:
            return
        
        try:
            # Total loss
            self.tb_writer.add_scalar('Train/Loss', metrics.get('loss', 0), epoch)
            
            # Individual loss components (unweighted, for analysis)
            self.tb_writer.add_scalar('Train/Loss_Reg', metrics.get('loss_reg', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_Cls', metrics.get('loss_cls', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_Rank', metrics.get('loss_rank', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_Pairwise', metrics.get('loss_pairwise', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_Cons', metrics.get('loss_cons', 0), epoch)
            if 'seg_loss' in metrics:
                self.tb_writer.add_scalar('Train/Loss_Seg', metrics.get('seg_loss', 0), epoch)

            # Pairwise classification accuracy (compare/contrastive)
            if 'compare_accuracy' in metrics:
                self.tb_writer.add_scalar('Train/Compare_Accuracy', metrics['compare_accuracy'], epoch)
            if 'compare_pairs' in metrics:
                self.tb_writer.add_scalar('Train/Compare_NumPairs', metrics['compare_pairs'], epoch)
            
        except Exception as e:
            self.logger.warning(f"Failed to log training metrics to TensorBoard: {e}")
    
    def log_val_metrics(self, metrics: Dict[str, float], epoch: int, prefix: str = "Val"):
        """
        Log validation metrics to TensorBoard.
        
        Args:
            metrics: Dictionary of validation metrics
            epoch: Current epoch number
            prefix: Prefix for TensorBoard tags (default: "Val", can be "Val/seen_p20", etc.)
        """
        if self.tb_writer is None:
            return
        
        try:
            # Total loss
            self.tb_writer.add_scalar(f'{prefix}/Loss', metrics.get('loss', 0), epoch)
            
            # Individual loss components (if provided)
            if 'loss_reg' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Loss_Reg', metrics['loss_reg'], epoch)
            if 'loss_cls' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Loss_Cls', metrics['loss_cls'], epoch)
            if 'loss_rank' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Loss_Rank', metrics['loss_rank'], epoch)
            if 'loss_pairwise' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Loss_Pairwise', metrics['loss_pairwise'], epoch)
            if 'seg_loss' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Loss_Seg', metrics['seg_loss'], epoch)
            
            # Ranking metrics: Model vs Euclidean comparison
            if 'spearman_model' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Spearman_Model', metrics['spearman_model'], epoch)
            if 'spearman_euclidean' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Spearman_Euclidean', metrics['spearman_euclidean'], epoch)
            if 'topk5_model' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/TopK5_Model', metrics['topk5_model'], epoch)
            if 'topk5_euclidean' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/TopK5_Euclidean', metrics['topk5_euclidean'], epoch)

            # Pairwise classification accuracy (compare/contrastive)
            if 'compare_accuracy' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Compare_Accuracy', metrics['compare_accuracy'], epoch)
            if 'compare_pairs' in metrics:
                self.tb_writer.add_scalar(f'{prefix}/Compare_NumPairs', metrics['compare_pairs'], epoch)
            
        except Exception as e:
            self.logger.warning(f"Failed to log validation metrics to TensorBoard: {e}")
    
    def log_learning_rate(self, lr: float, epoch: int):
        """
        Log learning rate to TensorBoard.
        
        Args:
            lr: Current learning rate
            epoch: Current epoch number
        """
        if self.tb_writer is not None:
            try:
                self.tb_writer.add_scalar('Train/LR', lr, epoch)
            except Exception as e:
                self.logger.warning(f"Failed to log learning rate: {e}")
    
    def close(self):
        """Close TensorBoard writer."""
        if self.tb_writer is not None:
            try:
                self.tb_writer.close()
                self.logger.info("TensorBoard writer closed.")
            except Exception as e:
                self.logger.warning(f"Failed to close TensorBoard writer: {e}")


class ExperimentTracker:
    """
    Handles experiment tracking in Excel format.
    """
    
    def __init__(self, run_name: str, logger: Optional[logging.Logger] = None):
        """
        Initialize experiment tracker.
        
        Args:
            run_name: Experiment name
            logger: Python logger for console output
        """
        self.run_name = run_name
        self.logger = logger or logging.getLogger(__name__)
    
    def add_experiment(self, config: Dict[str, Any], script_path: str = None):
        """
        Add a new experiment to Excel tracking.
        
        Args:
            config: Dictionary containing experiment configuration
            script_path: Optional path to bash script for automatic parameter extraction.
                        If provided, parameters will be extracted from the script and
                        merged with the config (config takes precedence).
        """
        try:
            from experiment_manager import add_experiment
            add_experiment(self.run_name, config, script_path=script_path)
            self.logger.info(f"Added experiment '{self.run_name}' to experiment_tracking.xlsx")
        except Exception as e:
            self.logger.warning(f"Failed to add experiment to Excel: {e}")
    
    def update_metrics(self, metrics: Dict[str, Any]):
        """
        Update experiment performance metrics in Excel.
        
        Args:
            metrics: Dictionary containing performance metrics
        """
        try:
            from experiment_manager import update_experiment_metrics
            update_experiment_metrics(self.run_name, metrics)
            self.logger.info(f"Updated experiment '{self.run_name}' metrics in experiment_tracking.xlsx")
        except Exception as e:
            self.logger.warning(f"Failed to update experiment metrics in Excel: {e}")


def build_experiment_config(args) -> Dict[str, Any]:
    """
    Build experiment configuration dictionary from arguments.
    NOTE: This is a legacy function for ALBEF-style pretraining.
    For ROI-based pretraining, use build_roi_experiment_config in roi_patch_pretrain.py.
    
    Args:
        args: Training arguments
        
    Returns:
        Dictionary with experiment configuration
    """
    return {
        # Training basics
        "distributed": getattr(args, 'distributed', False),
        "epochs": getattr(args, 'epochs', 50),
        "batch_size": getattr(args, 'batch_size', 64),
        "lr": getattr(args, 'lr', 1e-4),
        "weight_decay": getattr(args, 'weight_decay', 1e-6),
        "clip_grad": getattr(args, 'clip_grad', 1.0),
        # Dataset
        "dataset_root": getattr(args, 'dataset_root', ''),
        "npz_suffix": getattr(args, 'npz_suffix', '_npz'),
        "problem_size": getattr(args, 'problem_size', 20),
        "regions": ','.join(args.regions) if hasattr(args, 'regions') and isinstance(args.regions, list) else getattr(args, 'regions', ''),
        "num_batches_per_epoch": getattr(args, 'num_batches_per_epoch', 200),
        # Validation and saving
        "val_interval": getattr(args, 'val_interval', 5),
        "val_batches": getattr(args, 'val_batches', 50),
        "save_dir": getattr(args, 'save_dir', ''),
    }


def build_performance_metrics(best_val: float,
                              best_val_metrics: Dict[str, float],
                              final_train_metrics: Dict[str, float],
                              best_epoch: int,
                              training_duration: float,
                              training_status: str) -> Dict[str, Any]:
    """
    Build performance metrics dictionary for Excel tracking.
    NOTE: This is a legacy function for ALBEF-style pretraining.
    For ROI-based pretraining, use build_roi_performance_metrics in roi_patch_pretrain.py.
    
    Args:
        best_val: Best validation loss
        best_val_metrics: Dictionary of best validation metrics
        final_train_metrics: Dictionary of final training metrics
        best_epoch: Epoch number of best validation
        training_duration: Training time in hours
        training_status: Training status (completed/interrupted/failed)
        
    Returns:
        Dictionary with performance metrics
    """
    return {
        "best_val_loss": round(best_val, 4) if best_val < 1e9 else "",
        "best_val_spearman_model": round(best_val_metrics.get('spearman_model', 0), 4) if best_val_metrics else "",
        "best_val_spearman_euclidean": round(best_val_metrics.get('spearman_euclidean', 0), 4) if best_val_metrics else "",
        "best_val_topk5_model": round(best_val_metrics.get('topk5_model', 0), 2) if best_val_metrics else "",
        "best_epoch": best_epoch if best_epoch > 0 else "",
        "final_train_loss": round(final_train_metrics.get('loss', 0), 4) if final_train_metrics else "",
        "training_time_hours": round(training_duration, 2),
        "status": training_status,
    }
