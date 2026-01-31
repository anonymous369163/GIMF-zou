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
            # Core losses
            self.tb_writer.add_scalar('Train/Loss', metrics.get('loss', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_ITC', metrics.get('loss_itc', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_MEM', metrics.get('loss_mem', 0), epoch)
            
            # MEM component losses
            self.tb_writer.add_scalar('Train/Loss_MEM_Reg', metrics.get('loss_mem_reg', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_MEM_Cls', metrics.get('loss_mem_cls', 0), epoch)
            self.tb_writer.add_scalar('Train/Loss_MEM_Rank', metrics.get('loss_mem_rank', 0), epoch)
            
            # MEM accuracies
            self.tb_writer.add_scalar('Train/MEM_Cls_Acc', metrics.get('mem_cls_acc', 0), epoch)
            self.tb_writer.add_scalar('Train/MEM_Rank_Acc', metrics.get('mem_rank_acc', 0), epoch)
            
            # Ranking metrics
            self.tb_writer.add_scalar('Train/MEM_Spearman', metrics.get('mem_spearman', 0), epoch)
            self.tb_writer.add_scalar('Train/MEM_Pearson', metrics.get('mem_pearson', 0), epoch)
            self.tb_writer.add_scalar('Train/MEM_Spearman_Euclid', metrics.get('mem_spearman_euclid', 0), epoch)
            self.tb_writer.add_scalar('Train/MEM_Pearson_Euclid', metrics.get('mem_pearson_euclid', 0), epoch)
            self.tb_writer.add_scalar('Train/MEM_Pairwise_Acc', metrics.get('mem_pairwise_acc', 0), epoch)
            self.tb_writer.add_scalar('Train/MEM_Top10_Acc', metrics.get('mem_top10_acc', 0), epoch)
            
        except Exception as e:
            self.logger.warning(f"Failed to log training metrics to TensorBoard: {e}")
    
    def log_val_metrics(self, metrics: Dict[str, float], epoch: int):
        """
        Log validation metrics to TensorBoard.
        
        Args:
            metrics: Dictionary of validation metrics
            epoch: Current epoch number
        """
        if self.tb_writer is None:
            return
        
        try:
            # Core losses
            self.tb_writer.add_scalar('Val/Loss', metrics.get('loss', 0), epoch)
            self.tb_writer.add_scalar('Val/Loss_ITC', metrics.get('loss_itc', 0), epoch)
            self.tb_writer.add_scalar('Val/Loss_MEM', metrics.get('loss_mem', 0), epoch)
            
            # MEM component losses
            self.tb_writer.add_scalar('Val/Loss_MEM_Reg', metrics.get('loss_mem_reg', 0), epoch)
            self.tb_writer.add_scalar('Val/Loss_MEM_Cls', metrics.get('loss_mem_cls', 0), epoch)
            self.tb_writer.add_scalar('Val/Loss_MEM_Rank', metrics.get('loss_mem_rank', 0), epoch)
            
            # MEM accuracies
            self.tb_writer.add_scalar('Val/MEM_Cls_Acc', metrics.get('mem_cls_acc', 0), epoch)
            self.tb_writer.add_scalar('Val/MEM_Rank_Acc', metrics.get('mem_rank_acc', 0), epoch)
            
            # Ranking metrics (legacy)
            self.tb_writer.add_scalar('Val/MEM_Spearman', metrics.get('mem_spearman', 0), epoch)
            self.tb_writer.add_scalar('Val/MEM_Pearson', metrics.get('mem_pearson', 0), epoch)
            self.tb_writer.add_scalar('Val/MEM_Spearman_Euclid', metrics.get('mem_spearman_euclid', 0), epoch)
            self.tb_writer.add_scalar('Val/MEM_Pearson_Euclid', metrics.get('mem_pearson_euclid', 0), epoch)
            self.tb_writer.add_scalar('Val/MEM_Pairwise_Acc', metrics.get('mem_pairwise_acc', 0), epoch)
            self.tb_writer.add_scalar('Val/MEM_Top10_Acc', metrics.get('mem_top10_acc', 0), epoch)
            
            # New ranking metrics: Model vs Euclidean comparison
            if 'spearman_model' in metrics:
                self.tb_writer.add_scalar('Val/Spearman_Model', metrics['spearman_model'], epoch)
            if 'spearman_euclidean' in metrics:
                self.tb_writer.add_scalar('Val/Spearman_Euclidean', metrics['spearman_euclidean'], epoch)
            if 'topk5_model' in metrics:
                self.tb_writer.add_scalar('Val/TopK5_Model', metrics['topk5_model'], epoch)
            if 'topk5_euclidean' in metrics:
                self.tb_writer.add_scalar('Val/TopK5_Euclidean', metrics['topk5_euclidean'], epoch)
            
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
    
    def add_experiment(self, config: Dict[str, Any]):
        """
        Add a new experiment to Excel tracking.
        
        Args:
            config: Dictionary containing experiment configuration
        """
        try:
            from experiment_manager import add_experiment
            add_experiment(self.run_name, config)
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
    
    Args:
        args: Training arguments
        
    Returns:
        Dictionary with experiment configuration
    """
    return {
        # Training basics
        "distributed": getattr(args, 'distributed', False),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "clip_grad": getattr(args, 'clip_grad', 1.0),
        # Graph structure
        "graph_k": getattr(args, 'graph_k', 20),
        "itc_tau": getattr(args, 'itc_tau', 0.07),
        # Memory curriculum
        "mem_p_start": getattr(args, 'mem_p_start', 0.5),
        "mem_p_end": getattr(args, 'mem_p_end', 0.15),
        "mem_final_ratio": getattr(args, 'mem_final_ratio', 0.3),
        "mem_warmup_epochs": getattr(args, 'mem_warmup_epochs', 5),
        "mem_bins": getattr(args, 'mem_bins', 10),
        # Loss weights
        "lambda_itc": args.lambda_itc,
        "lambda_mem": args.lambda_mem,
        # Model architecture
        "fusion_layers": args.fusion_layers,
        "fusion_heads": args.fusion_heads,
        "pure_img_layers": args.pure_img_layers,
        # Image processing
        "img_size": args.img_size,
        "basemap_roi_k": args.basemap_roi_k,
        "basemap_roi_embed": args.basemap_roi_embed,
        "basemap_roi_cnn_hidden": args.basemap_roi_cnn_hidden,
        "basemap_roi_cnn_pool_size": args.basemap_roi_cnn_pool_size,
        # Contrastive sampling
        "k_near": getattr(args, 'k_near', 5),
        "k_far": getattr(args, 'k_far', 50),
        "k_hard": getattr(args, 'k_hard', 20),
        # Memory classification/ranking
        "use_mem_reg": getattr(args, 'use_mem_reg', True),
        "use_mem_cls": getattr(args, 'use_mem_cls', False),
        "lambda_mem_cls": getattr(args, 'lambda_mem_cls', 1.0),
        "use_mem_ranking": getattr(args, 'use_mem_ranking', False),
        "lambda_mem_ranking": getattr(args, 'lambda_mem_ranking', 1.0),
        "ranking_margin": getattr(args, 'ranking_margin', 0.5),
        "ranking_pairs": getattr(args, 'ranking_pairs', 100),
        # Dataset
        "dataset_root": args.dataset_root,
        "npz_suffix": getattr(args, 'npz_suffix', '_npz'),
        "problem_size": args.problem_size,
        "regions": ','.join(args.regions) if isinstance(args.regions, list) else args.regions,
        "num_batches_per_epoch": getattr(args, 'num_batches_per_epoch', 200),
        # Validation and saving
        "val_interval": args.val_interval,
        "val_batches": getattr(args, 'val_batches', 50),
        "save_dir": args.save_dir,
    }


def build_performance_metrics(best_val: float,
                              best_val_metrics: Dict[str, float],
                              final_train_metrics: Dict[str, float],
                              best_epoch: int,
                              training_duration: float,
                              training_status: str) -> Dict[str, Any]:
    """
    Build performance metrics dictionary for Excel tracking.
    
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
        "best_val_itc_loss": round(best_val_metrics.get('loss_itc', 0), 4) if best_val_metrics else "",
        "best_val_mem_loss": round(best_val_metrics.get('loss_mem', 0), 4) if best_val_metrics else "",
        "best_val_mem_rank_acc": round(best_val_metrics.get('mem_rank_acc', 0), 4) if best_val_metrics else "",
        "best_val_spearman": round(best_val_metrics.get('mem_spearman', 0), 4) if best_val_metrics else "",
        "best_val_pairwise_acc": round(best_val_metrics.get('mem_pairwise_acc', 0), 4) if best_val_metrics else "",
        "best_val_top10_acc": round(best_val_metrics.get('mem_top10_acc', 0), 4) if best_val_metrics else "",
        "best_epoch": best_epoch if best_epoch > 0 else "",
        "final_train_loss": round(final_train_metrics.get('loss', 0), 4) if final_train_metrics else "",
        "final_train_mem_rank_acc": round(final_train_metrics.get('mem_rank_acc', 0), 4) if final_train_metrics else "",
        "final_train_spearman": round(final_train_metrics.get('mem_spearman', 0), 4) if final_train_metrics else "",
        "training_time_hours": round(training_duration, 2),
        "status": training_status,
    }
