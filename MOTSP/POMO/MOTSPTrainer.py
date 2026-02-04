import torch
from logging import getLogger
from tqdm import tqdm
import time
import os

from MOTSPEnv import TSPEnv as Env
from MOTSPModel import TSPModel as Model

from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

from utils.utils import *

import numpy as np

# Cost-map auxiliary loss
import torch.nn.functional as F

# Distillation
import copy

# TensorBoard support
from torch.utils.tensorboard import SummaryWriter


class OptimalSolutionValidator:
    """
    Validator for computing optimality gap using pre-computed optimal solutions.
    
    Uses OR-Tools/Gurobi solutions embedded in the dataset NPZ files.
    """
    def __init__(self, datasets_config, script_dir, logger):
        """
        Args:
            datasets_config: List of dataset configurations with 'name' and 'npz_path'
            script_dir: Directory of the training script (for resolving relative paths)
            logger: Logger instance
        """
        self.logger = logger
        self.optimal_data = {}  # {dataset_name: {sample_indices, optimal_tours, optimal_distances_norm, ...}}
        self.source_data = {}   # {dataset_name: {matched_node_norm, distance matrices, ...}}
        
        for ds_config in datasets_config:
            name = ds_config['name']
            npz_path = ds_config['npz_path']
            basemap_path = ds_config.get('basemap_path', None)
            
            # Resolve paths
            source_path = os.path.normpath(os.path.join(script_dir, npz_path))
            
            if not os.path.exists(source_path):
                logger.warning(f'Source dataset not found for {name}: {source_path}')
                continue
            
            # Load source data
            src_data = np.load(source_path, allow_pickle=True)
            
            # Use OR-Tools/Gurobi solutions embedded in dataset NPZ files
            if 'tsp_obj_norm_undirected' in src_data.files:
                num_samples = len(src_data['tsp_obj_norm_undirected'])
                sample_indices = np.arange(num_samples)
                self.optimal_data[name] = {
                    'sample_indices': sample_indices,
                    'optimal_tours': src_data['tsp_route_idx_undirected'][:, :-1] if 'tsp_route_idx_undirected' in src_data.files else None,
                    'optimal_distances_norm': src_data['tsp_obj_norm_undirected'],
                }
                logger.info(f'Loaded {num_samples} optimal solutions for {name}')
            else:
                logger.warning(f'No optimal solution available for {name}, skipping')
                continue
            
            # Load Euclidean distance matrix if available
            # IMPORTANT: Prefer 'euclid_dist_norm' (from precompute_euclid_distance.py) over 'euclidean_dist_norm' (from data generation)
            # because euclid_dist_norm uses the same normalization as road distance (meta_distance_ref_m),
            # while euclidean_dist_norm may use a different normalization (meta_distance_ref_3857).
            euclid_dist_norm = None
            if 'euclid_dist_norm' in src_data.files:
                euclid_dist_norm = src_data['euclid_dist_norm'][sample_indices]
            elif 'euclidean_dist_norm' in src_data.files:
                euclid_dist_norm = src_data['euclidean_dist_norm'][sample_indices]
                self.logger.warning(f"Using euclidean_dist_norm for {name} (may have different normalization)")
            
            # Get satdino_fmap_path if available (for corridor sampling and three-branch fusion)
            satdino_fmap_path = ds_config.get('satdino_fmap_path', None)
            
            self.source_data[name] = {
                'matched_node_norm': src_data['matched_node_norm'][sample_indices],  # (num_samples, problem_size, 2)
                'undirected_dist_norm': src_data['undirected_dist_norm'][sample_indices],  # (num_samples, problem_size, problem_size)
                'euclid_dist_norm': euclid_dist_norm,  # (num_samples, problem_size, problem_size) or None
                'basemap_path': os.path.normpath(os.path.join(script_dir, basemap_path)) if basemap_path else None,
                'satdino_fmap_path': os.path.normpath(os.path.join(script_dir, satdino_fmap_path)) if satdino_fmap_path else None,
            }
        
        self.dataset_names = list(self.optimal_data.keys())
        logger.info(f'OptimalSolutionValidator initialized with {len(self.dataset_names)} datasets')
    
    def get_validation_batch(self, dataset_name, batch_indices):
        """
        Get a batch of validation problems.
        
        Args:
            dataset_name: Name of the dataset
            batch_indices: Indices within the optimal solution set (0 to num_samples-1)
        
        Returns:
            problems: (batch_size, problem_size, 2)
            distance_matrix: (batch_size, problem_size, problem_size)
            euclid_distance_matrix: (batch_size, problem_size, problem_size) or None
            optimal_distances: (batch_size,)
            basemap_path: Path to basemap file or None
            satdino_fmap_path: Path to precomputed SatDINO feature map or None
        """
        src = self.source_data[dataset_name]
        opt = self.optimal_data[dataset_name]
        
        problems = torch.from_numpy(src['matched_node_norm'][batch_indices]).float()  # 使用匹配到路网的节点坐标
        distance_matrix = torch.from_numpy(src['undirected_dist_norm'][batch_indices]).float()
        
        # Load Euclidean distance matrix if available
        euclid_distance_matrix = None
        if src['euclid_dist_norm'] is not None:
            euclid_distance_matrix = torch.from_numpy(src['euclid_dist_norm'][batch_indices]).float()
        
        optimal_distances = opt['optimal_distances_norm'][batch_indices]
        basemap_path = src['basemap_path']
        satdino_fmap_path = src.get('satdino_fmap_path', None)
        
        return problems, distance_matrix, euclid_distance_matrix, optimal_distances, basemap_path, satdino_fmap_path
    
    def get_num_samples(self, dataset_name):
        """Get number of samples for a dataset."""
        return len(self.optimal_data[dataset_name]['sample_indices'])

class TSPTrainer:
    def __init__(self,
                 env_params,
                 model_params,
                 optimizer_params,
                 trainer_params):

        # save arguments
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        # result folder, logger
        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()
        self.result_log = LogData()

        # cuda
        USE_CUDA = self.trainer_params['use_cuda']
        if USE_CUDA:
            cuda_device_num = self.trainer_params['cuda_device_num']
            torch.cuda.set_device(cuda_device_num)
            device = torch.device('cuda', cuda_device_num)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            device = torch.device('cpu')
            torch.set_default_tensor_type('torch.FloatTensor')

        # Main Components
        self.model = Model(**self.model_params)
        
        self.env = Env(**self.env_params)
        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])

        # ------------------------------------------------------------
        # Teacher -> Student distillation (optional)
        # Teacher: typically trained with use_distance_in_encoder=True (has GT road distances)
        # Student: typically trained with use_distance_in_encoder=False (no GT distances)
        # ------------------------------------------------------------
        self.distill_cfg = trainer_params.get('distill', {})
        self.distill_enable = bool(self.distill_cfg.get('enable', False))
        self.teacher_model = None
        if self.distill_enable:
            teacher_ckpt_path = self.distill_cfg.get('teacher_ckpt_path', None)
            if teacher_ckpt_path is None or str(teacher_ckpt_path).strip() == "":
                raise ValueError("distill.enable=True but distill.teacher_ckpt_path is empty.")

            # Build teacher model params from student params (minimal divergence)
            teacher_params = copy.deepcopy(self.model_params)
            # Force-enable distance injection for teacher by default (can still load a student ckpt if desired)
            teacher_params['use_distance_in_encoder'] = bool(self.distill_cfg.get('teacher_use_distance_in_encoder', True))
            # Optionally override teacher distance feature mode (defaults to student's setting)
            if 'teacher_distance_use_stats' in self.distill_cfg:
                teacher_params['distance_use_stats'] = bool(self.distill_cfg.get('teacher_distance_use_stats', True))

            self.teacher_model = Model(**teacher_params)

            # Load teacher checkpoint
            checkpoint = torch.load(teacher_ckpt_path, map_location=device)
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            incompatible = self.teacher_model.load_state_dict(state_dict, strict=False)
            if len(incompatible.missing_keys) > 0 or len(incompatible.unexpected_keys) > 0:
                self.logger.warning(
                    f"[Distill] Teacher load_state_dict strict=False. "
                    f"missing_keys={len(incompatible.missing_keys)}, unexpected_keys={len(incompatible.unexpected_keys)}"
                )

            # Freeze teacher
            self.teacher_model.eval()
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)

            self.logger.info(
                f"[Distill] Enabled. teacher_ckpt_path={teacher_ckpt_path} "
                f"lambda={float(self.distill_cfg.get('lambda', 0.0))} "
                f"loss={self.distill_cfg.get('loss_type', 'mse')} "
                f"scope={self.distill_cfg.get('scope', 'node')}"
            )

        # Restore
        self.start_epoch = 1
        model_load = trainer_params['model_load']
        if model_load['enable']:
            checkpoint_fullname = '{path}/checkpoint_motsp-{epoch}.pt'.format(**model_load)
            checkpoint = torch.load(checkpoint_fullname, map_location=device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.start_epoch = 1 + model_load['epoch']
            self.result_log.set_raw_data(checkpoint['result_log'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.last_epoch = model_load['epoch']-1
            self.logger.info('Saved Model Loaded !!')

        # utility
        self.time_estimator = TimeEstimator()
        
        # TensorBoard writer
        tensorboard_log_dir = f'{self.result_folder}/tensorboard'
        self.tb_writer = SummaryWriter(log_dir=tensorboard_log_dir)
        self.logger.info(f'TensorBoard logs will be saved to: {tensorboard_log_dir}')
        
        # TensorBoard logging settings
        self.tb_batch_log_interval = 100  # Log batch-level metrics every N batches
        self.global_step = 0  # Global step counter for batch-level logging
        
        # Log all configurations to TensorBoard
        self._log_config_to_tensorboard()

    @staticmethod
    def _compute_distill_loss(
        student_tokens: torch.Tensor,
        teacher_tokens: torch.Tensor,
        loss_type: str = 'mse',
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Compute distillation loss between student and teacher token embeddings.

        Args:
            student_tokens: (B, T, E)
            teacher_tokens: (B, T, E)
            loss_type: 'mse' | 'cosine' | 'rel_mse'
            normalize: If True, L2-normalize embeddings before loss
        """
        if student_tokens.shape != teacher_tokens.shape:
            raise ValueError(
                f"Distill token shape mismatch: student={tuple(student_tokens.shape)} teacher={tuple(teacher_tokens.shape)}"
            )

        s = student_tokens
        t = teacher_tokens
        if normalize:
            s = F.normalize(s, p=2, dim=-1)
            t = F.normalize(t, p=2, dim=-1)

        loss_type = str(loss_type).lower()
        if loss_type == 'mse':
            return F.mse_loss(s, t)
        if loss_type == 'cosine':
            # 1 - cosine similarity averaged over (B,T)
            return (1.0 - F.cosine_similarity(s, t, dim=-1)).mean()
        if loss_type == 'rel_mse':
            # Relation distillation: match pairwise similarity matrices (B,T,T)
            # Complexity O(B*T^2), OK for T<=50.
            sim_s = torch.matmul(s, s.transpose(1, 2))
            sim_t = torch.matmul(t, t.transpose(1, 2))
            return F.mse_loss(sim_s, sim_t)

        raise ValueError(f"Unknown distill loss_type={loss_type}. Expected one of: mse, cosine, rel_mse")

        # Custom dataset management
        self.use_custom_dataset = env_params.get('use_custom_dataset', False)
        
        # Multimodal synchronized augmentation (transform coords + satdino together)
        self.multimodal_augment = env_params.get('multimodal_augment', False)
        if self.multimodal_augment:
            self.logger.info('Multimodal augmentation ENABLED: will apply synchronized random transforms to coords and satdino')
        
        if self.use_custom_dataset:
            datasets = env_params.get('datasets', [])
            if datasets:
                # Multi-dataset mode
                from MOTSP.MOTSProblemDef import MultiDatasetLoader
                switch_interval = env_params.get('dataset_switch_interval', 50)
                self.multi_dataset_loader = MultiDatasetLoader(datasets, switch_interval=switch_interval)
                self.logger.info(f'Using {len(datasets)} datasets (switch every {switch_interval} batches):')
                for ds in self.multi_dataset_loader.get_dataset_info():
                    self.logger.info(f'  - {ds["name"]}: {ds["total_instances"]} instances')
            else:
                # Legacy single dataset mode (backward compatibility)
                self.multi_dataset_loader = None
                self.dataset_path = env_params.get('dataset_path', '')
                self.dataset_idx = 0
                self.logger.info(f'Using single dataset: {self.dataset_path}')
        
        # Optimal solution validator for computing optimality gap
        self.optimal_validator = None
        self.validation_interval = trainer_params.get('validation_interval', 10)  # Validate every N epochs
        self.validation_batch_size = trainer_params.get('validation_batch_size', 64)
        
        # Early stopping and best model saving
        self.early_stop_patience = trainer_params.get('early_stop_patience', 5)  # 0 to disable
        self.save_best_model = trainer_params.get('save_best_model', True)
        self.best_val_gap = float('inf')  # Track best validation gap
        self.patience_counter = 0  # Counter for early stopping
        self.best_epoch = 0  # Track which epoch had the best performance
        
        # Get validation datasets: prefer dedicated test set, fallback to training set
        validation_datasets = trainer_params.get('validation_datasets', None)
        if validation_datasets is None or len(validation_datasets) == 0:
            # Fallback to training datasets if no dedicated test set
            validation_datasets = env_params.get('datasets', [])
            validation_source = 'training'
        else:
            validation_source = 'held-out test'
        
        if self.use_custom_dataset and validation_datasets:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            try:
                self.optimal_validator = OptimalSolutionValidator(
                    datasets_config=validation_datasets,
                    script_dir=script_dir,
                    logger=self.logger
                )
                if not self.optimal_validator.dataset_names:
                    self.logger.warning('No optimal solution files found. Validation disabled.')
                    self.optimal_validator = None
                else:
                    self.logger.info(f'Optimality gap validation enabled (every {self.validation_interval} epochs)')
                    self.logger.info(f'  Using {len(validation_datasets)} {validation_source} datasets for validation:')
                    for ds in validation_datasets:
                        self.logger.info(f'    - {ds["name"]}')
            except Exception as e:
                self.logger.warning(f'Failed to initialize OptimalSolutionValidator: {e}')
                self.optimal_validator = None

    def _log_config_to_tensorboard(self):
        """Log all configuration parameters to TensorBoard for experiment tracking."""
        import json
        from datetime import datetime
        
        # 1. Log command-line arguments (if available)
        cli_args = self.trainer_params.get('cli_args', {})
        if cli_args:
            # Format as readable text
            cli_args_text = "## Command-Line Arguments\n\n"
            cli_args_text += "| Parameter | Value |\n|---|---|\n"
            for key, value in sorted(cli_args.items()):
                cli_args_text += f"| {key} | {value} |\n"
            self.tb_writer.add_text('Config/CLI_Args', cli_args_text, 0)
            
            # Also save as JSON for easy parsing
            cli_args_json = json.dumps(cli_args, indent=2, default=str)
            self.tb_writer.add_text('Config/CLI_Args_JSON', f"```json\n{cli_args_json}\n```", 0)
        
        # 2. Log env_params
        env_params_text = "## Environment Parameters\n\n"
        env_params_text += "| Parameter | Value |\n|---|---|\n"
        for key, value in sorted(self.env_params.items()):
            if key == 'datasets':
                # Summarize datasets instead of full list
                env_params_text += f"| {key} | {len(value)} datasets |\n"
            else:
                env_params_text += f"| {key} | {value} |\n"
        self.tb_writer.add_text('Config/Env_Params', env_params_text, 0)
        
        # 3. Log model_params
        model_params_text = "## Model Parameters\n\n"
        model_params_text += "| Parameter | Value |\n|---|---|\n"
        for key, value in sorted(self.model_params.items()):
            model_params_text += f"| {key} | {value} |\n"
        self.tb_writer.add_text('Config/Model_Params', model_params_text, 0)
        
        # 4. Log optimizer_params
        optimizer_params_text = "## Optimizer Parameters\n\n"
        optimizer_params_text += "| Parameter | Value |\n|---|---|\n"
        for section, params in self.optimizer_params.items():
            optimizer_params_text += f"| **{section}** | |\n"
            if isinstance(params, dict):
                for key, value in params.items():
                    optimizer_params_text += f"| {key} | {value} |\n"
            else:
                optimizer_params_text += f"| value | {params} |\n"
        self.tb_writer.add_text('Config/Optimizer_Params', optimizer_params_text, 0)
        
        # 5. Log trainer_params (excluding cli_args to avoid duplication)
        trainer_params_text = "## Trainer Parameters\n\n"
        trainer_params_text += "| Parameter | Value |\n|---|---|\n"
        for key, value in sorted(self.trainer_params.items()):
            if key == 'cli_args':
                continue  # Already logged separately
            if isinstance(value, dict):
                trainer_params_text += f"| **{key}** | |\n"
                for sub_key, sub_value in value.items():
                    trainer_params_text += f"| {sub_key} | {sub_value} |\n"
            else:
                trainer_params_text += f"| {key} | {value} |\n"
        self.tb_writer.add_text('Config/Trainer_Params', trainer_params_text, 0)
        
        # 6. Log complete config as JSON for easy export
        complete_config = {
            'timestamp': datetime.now().isoformat(),
            'cli_args': cli_args,
            'env_params': {k: v for k, v in self.env_params.items() if k != 'datasets'},
            'env_params_datasets_count': len(self.env_params.get('datasets', [])),
            'model_params': self.model_params,
            'optimizer_params': self.optimizer_params,
            'trainer_params': {k: v for k, v in self.trainer_params.items() if k != 'cli_args'},
        }
        config_json = json.dumps(complete_config, indent=2, default=str)
        self.tb_writer.add_text('Config/Complete_Config_JSON', f"```json\n{config_json}\n```", 0)
        
        # 7. Log hyperparameters for TensorBoard HPARAMS tab (optional, requires final metrics)
        # We'll use add_hparams at the end of training with final metrics
        # For now, store the hparams dict for later use
        self._hparams_dict = {}
        if cli_args:
            # Select important hyperparameters for HPARAMS tab
            important_keys = [
                'epochs', 'batch_size', 'lr', 'seed',
                'use_basemap', 'use_distance_matrix',
                'edge_sup_enable', 'edge_sup_weight',
                'patch_size', 'pixel_density',
            ]
            for key in important_keys:
                if key in cli_args:
                    value = cli_args[key]
                    # Convert to TensorBoard-compatible types
                    if isinstance(value, (list, tuple)):
                        self._hparams_dict[key] = str(value)
                    elif isinstance(value, bool):
                        self._hparams_dict[key] = int(value)
                    else:
                        self._hparams_dict[key] = value
        
        self.logger.info('Configuration logged to TensorBoard')

    def _log_final_hparams(self, final_epoch, final_score, final_loss):
        """Log hyperparameters with final metrics to TensorBoard HPARAMS tab."""
        if not hasattr(self, '_hparams_dict') or not self._hparams_dict:
            return
        
        # Collect final metrics
        metric_dict = {
            'hparam/final_epoch': final_epoch,
            'hparam/final_score': final_score,
            'hparam/final_loss': final_loss,
        }
        
        # Add validation gap if available
        if hasattr(self, 'result_log'):
            # Try to get the last validation gap
            try:
                val_gaps = self.result_log.get_raw_data().get('validation_avg_gap', [])
                if val_gaps:
                    metric_dict['hparam/final_val_gap'] = val_gaps[-1][1]  # (epoch, value) tuple
            except Exception:
                pass
        
        try:
            self.tb_writer.add_hparams(self._hparams_dict, metric_dict)
            self.logger.info('Final hyperparameters logged to TensorBoard HPARAMS tab')
        except Exception as e:
            self.logger.warning(f'Failed to log hparams: {e}')

    def run(self):
        self.time_estimator.reset(self.start_epoch)
        
        # Create epoch-level progress bar
        total_epochs = self.trainer_params['epochs']
        epoch_pbar = tqdm(range(self.start_epoch, total_epochs + 1), 
                          desc='Training', unit='epoch',
                          bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
        for epoch in epoch_pbar:
            self.logger.info('=================================================================')

            # Train
            epoch_start_time = time.time()
            train_score_obj1, train_score_obj2, train_loss, epoch_metrics = self._train_one_epoch(epoch)
            epoch_time = time.time() - epoch_start_time
            
            # Update epoch progress bar with current metrics
            epoch_pbar.set_postfix({
                'Loss': f'{train_loss:.4f}', 
                'Score': f'{train_score_obj1:.4f}',
                'Time': f'{epoch_time:.1f}s'
            })
            
            # LR Decay (after optimizer.step())
            self.scheduler.step()
            self.result_log.append('train_score_obj1', epoch, train_score_obj1)
            self.result_log.append('train_score_obj2', epoch, train_score_obj2)
            self.result_log.append('train_loss', epoch, train_loss)
            
            # TensorBoard logging - Epoch level
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Main metrics
            self.tb_writer.add_scalar('Train/Loss', train_loss, epoch)
            self.tb_writer.add_scalar('Train/Score_Obj1', train_score_obj1, epoch)
            self.tb_writer.add_scalar('Train/Score_Obj2', train_score_obj2, epoch)
            
            # Learning rate and timing
            self.tb_writer.add_scalar('Train/Learning_Rate', current_lr, epoch)
            self.tb_writer.add_scalar('Train/Epoch_Time_Sec', epoch_time, epoch)
            
            # Gradient and advantage statistics (from epoch_metrics)
            if 'grad_norm_avg' in epoch_metrics:
                self.tb_writer.add_scalar('Train/Gradient_Norm_Avg', epoch_metrics['grad_norm_avg'], epoch)
                self.tb_writer.add_scalar('Train/Gradient_Norm_Max', epoch_metrics['grad_norm_max'], epoch)
            if 'advantage_std_avg' in epoch_metrics:
                self.tb_writer.add_scalar('Train/Advantage_Std_Avg', epoch_metrics['advantage_std_avg'], epoch)
                self.tb_writer.add_scalar('Train/Advantage_Mean_Avg', epoch_metrics['advantage_mean_avg'], epoch)
            
            # Edge-aware auxiliary losses (epoch-level)
            if 'edge_sup_loss_avg' in epoch_metrics:
                self.tb_writer.add_scalar('Train/Edge_Supervised_Loss', epoch_metrics['edge_sup_loss_avg'], epoch)
            if 'edge_sym_loss_avg' in epoch_metrics:
                self.tb_writer.add_scalar('Train/Edge_Symmetry_Loss', epoch_metrics['edge_sym_loss_avg'], epoch)
            if 'costmap_loss_avg' in epoch_metrics:
                self.tb_writer.add_scalar('Train/Costmap_Loss', epoch_metrics['costmap_loss_avg'], epoch)
            if epoch_metrics.get('in_pretrain', False):
                self.tb_writer.add_scalar('Train/In_Pretrain', 1.0, epoch)
            else:
                self.tb_writer.add_scalar('Train/In_Pretrain', 0.0, epoch)
            
            # Gate statistics (epoch-level) - monitors basemap injection behavior
            if epoch_metrics.get('gate_mean_avg') is not None:
                self.tb_writer.add_scalar('Train/Gate_Mean', epoch_metrics['gate_mean_avg'], epoch)
                self.tb_writer.add_scalar('Train/Gate_Std', epoch_metrics['gate_std_avg'], epoch)
            
            ############################
            # Logs & Checkpoint
            ############################
            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(epoch, self.trainer_params['epochs'])
            self.logger.info("Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]".format(
                epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str))

            all_done = (epoch == self.trainer_params['epochs'])
            
            # Optimality gap validation (every N epochs or at the end)
            if self.optimal_validator is not None and (epoch % self.validation_interval == 0 or all_done):
                self.logger.info(f'Running optimality gap validation at epoch {epoch}...')
                val_start_time = time.time()
                gap_results = self._validate_with_optimal()
                val_time = time.time() - val_start_time
                
                # Log to TensorBoard
                for dataset_name, metrics in gap_results.items():
                    safe_name = dataset_name.replace(' ', '_')  # TensorBoard doesn't like spaces
                    self.tb_writer.add_scalar(f'Validation/{safe_name}/Gap_Percent', metrics['gap_percent'], epoch)
                    self.tb_writer.add_scalar(f'Validation/{safe_name}/Model_Distance', metrics['model_distance'], epoch)
                    self.tb_writer.add_scalar(f'Validation/{safe_name}/Optimal_Distance', metrics['optimal_distance'], epoch)
                    
                    self.logger.info(f'  {dataset_name}: Gap={metrics["gap_percent"]:.2f}%, '
                                   f'Model={metrics["model_distance"]:.4f}, Optimal={metrics["optimal_distance"]:.4f}')
                
                # Log average gap across all datasets
                if gap_results:
                    avg_gap = np.mean([m['gap_percent'] for m in gap_results.values()])
                    self.tb_writer.add_scalar('Validation/Average_Gap_Percent', avg_gap, epoch)
                    self.logger.info(f'  Average Gap: {avg_gap:.2f}%')
                    self.tb_writer.add_scalar('Validation/Time_Sec', val_time, epoch)
                    
                    # Best model saving based on validation gap
                    if self.save_best_model and avg_gap < self.best_val_gap:
                        self.best_val_gap = avg_gap
                        self.best_epoch = epoch
                        self.patience_counter = 0
                        
                        # Save best model
                        best_checkpoint_dict = {
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'scheduler_state_dict': self.scheduler.state_dict(),
                            'result_log': self.result_log.get_raw_data(),
                            'best_val_gap': self.best_val_gap,
                        }
                        torch.save(best_checkpoint_dict, '{}/checkpoint_motsp_best.pt'.format(self.result_folder))
                        self.logger.info(f'  *** New best model saved! Gap: {avg_gap:.2f}% (epoch {epoch}) ***')
                        self.tb_writer.add_scalar('Validation/Best_Gap_Percent', avg_gap, epoch)
                    else:
                        self.patience_counter += 1
                        if self.early_stop_patience > 0:
                            self.logger.info(f'  No improvement. Patience: {self.patience_counter}/{self.early_stop_patience} '
                                           f'(best: {self.best_val_gap:.2f}% at epoch {self.best_epoch})')
                        else:
                            # Early stopping disabled, just report best model info
                            self.logger.info(f'  No improvement. Best so far: {self.best_val_gap:.2f}% at epoch {self.best_epoch}')
                    
                    # Early stopping check (only if enabled)
                    if self.early_stop_patience > 0 and self.patience_counter >= self.early_stop_patience:
                        self.logger.info(f'  *** Early stopping triggered! No improvement for {self.early_stop_patience} validations. ***')
                        self.logger.info(f'  Best model: epoch {self.best_epoch} with gap {self.best_val_gap:.2f}%')
                        self.tb_writer.add_scalar('Training/Early_Stopped_Epoch', epoch, epoch)
                        
                        # Log final hyperparameters before early stop
                        self._log_final_hparams(epoch, train_score_obj1, train_loss)
                        self.tb_writer.close()
                        self.logger.info("TensorBoard writer closed (early stop).")
                        return  # Exit training loop
                        
            model_save_interval = self.trainer_params['logging']['model_save_interval']
       
            if epoch == self.start_epoch or all_done or (epoch % model_save_interval) == 0:
                self.logger.info("Saving trained_model")
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': self.result_log.get_raw_data()
                }
                torch.save(checkpoint_dict, '{}/checkpoint_motsp-{}.pt'.format(self.result_folder, epoch))

            if all_done:
                self.logger.info(" *** Training Done *** ")
                
                # Report best model info
                if self.save_best_model and self.best_epoch > 0:
                    self.logger.info(f" *** Best model: epoch {self.best_epoch} with validation gap {self.best_val_gap:.2f}% ***")
                    self.logger.info(f" *** Best model saved at: {self.result_folder}/checkpoint_motsp_best.pt ***")
                
                self.logger.info("Now, printing log array...")
                util_print_log_array(self.logger, self.result_log)
                
                # Log final hyperparameters with metrics to TensorBoard HPARAMS tab
                self._log_final_hparams(epoch, train_score_obj1, train_loss)
                
                # Close TensorBoard writer
                self.tb_writer.close()
                self.logger.info("TensorBoard writer closed.")

    def _train_one_epoch(self, epoch):

        score_AM_obj1 = AverageMeter()
        score_AM_obj2 = AverageMeter()
    
        loss_AM = AverageMeter()
        
        # Additional metrics for TensorBoard
        grad_norm_AM = AverageMeter()
        grad_norm_max = 0.0
        advantage_std_AM = AverageMeter()
        advantage_mean_AM = AverageMeter()
        
        # Edge-aware auxiliary loss metrics
        edge_sup_loss_AM = AverageMeter()
        edge_sym_loss_AM = AverageMeter()
        costmap_loss_AM = AverageMeter()
        in_pretrain_count = 0
        
        # Gate statistics for monitoring basemap injection
        gate_mean_AM = AverageMeter()
        gate_std_AM = AverageMeter()

        train_num_episode = self.trainer_params['train_episodes']
        episode = 0
        loop_cnt = 0
        batch_cnt = 0
        
        while episode < train_num_episode:

            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)

            avg_score_obj1, avg_score_obj2, avg_loss, batch_metrics = self._train_one_batch(batch_size, epoch)
            score_AM_obj1.update(avg_score_obj1, batch_size)
            score_AM_obj2.update(avg_score_obj2, batch_size)
            loss_AM.update(avg_loss, batch_size)
            
            # Update gradient and advantage metrics
            if 'grad_norm' in batch_metrics:
                grad_norm_AM.update(batch_metrics['grad_norm'], 1)
                grad_norm_max = max(grad_norm_max, batch_metrics['grad_norm'])
            if 'advantage_std' in batch_metrics:
                advantage_std_AM.update(batch_metrics['advantage_std'], batch_size)
                advantage_mean_AM.update(batch_metrics['advantage_mean'], batch_size)
            
            # Update edge-aware auxiliary loss metrics
            if 'edge_sup_loss' in batch_metrics:
                edge_sup_loss_AM.update(batch_metrics['edge_sup_loss'], batch_size)
            if 'edge_sym_loss' in batch_metrics:
                edge_sym_loss_AM.update(batch_metrics['edge_sym_loss'], batch_size)
            if 'costmap_loss' in batch_metrics:
                costmap_loss_AM.update(batch_metrics['costmap_loss'], batch_size)
            if batch_metrics.get('in_pretrain', 0) > 0:
                in_pretrain_count += 1
            
            # Update gate statistics
            if 'gate_mean' in batch_metrics:
                gate_mean_AM.update(batch_metrics['gate_mean'], batch_size)
                gate_std_AM.update(batch_metrics['gate_std'], batch_size)

            episode += batch_size
            batch_cnt += 1
            self.global_step += 1
            
            # TensorBoard batch-level logging (every N batches)
            if batch_cnt % self.tb_batch_log_interval == 0:
                self.tb_writer.add_scalar('Batch/Loss', avg_loss, self.global_step)
                self.tb_writer.add_scalar('Batch/Score_Obj1', avg_score_obj1, self.global_step)
                if 'grad_norm' in batch_metrics:
                    self.tb_writer.add_scalar('Batch/Gradient_Norm', batch_metrics['grad_norm'], self.global_step)
                # Edge-aware auxiliary losses
                if 'edge_sup_loss' in batch_metrics:
                    self.tb_writer.add_scalar('Batch/Edge_Supervised_Loss', batch_metrics['edge_sup_loss'], self.global_step)
                if 'edge_sym_loss' in batch_metrics:
                    self.tb_writer.add_scalar('Batch/Edge_Symmetry_Loss', batch_metrics['edge_sym_loss'], self.global_step)
                if 'costmap_loss' in batch_metrics:
                    self.tb_writer.add_scalar('Batch/Costmap_Loss', batch_metrics['costmap_loss'], self.global_step)
                # Gate statistics for monitoring basemap injection
                if 'gate_mean' in batch_metrics:
                    self.tb_writer.add_scalar('Batch/Gate_Mean', batch_metrics['gate_mean'], self.global_step)
                    self.tb_writer.add_scalar('Batch/Gate_Std', batch_metrics['gate_std'], self.global_step)
                    self.tb_writer.add_scalar('Batch/Gate_Min', batch_metrics['gate_min'], self.global_step)
                    self.tb_writer.add_scalar('Batch/Gate_Max', batch_metrics['gate_max'], self.global_step)

            # Log First 10 Batch, only at the first epoch
            if epoch == self.start_epoch:
                loop_cnt += 1
                if loop_cnt <= 10:
                    self.logger.info('Epoch {:3d}: Train {:3d}/{:3d}({:1.1f}%)  Obj1 Score: {:.4f}, Obj2 Score: {:.4f},  Loss: {:.4f}'
                                     .format(epoch, episode, train_num_episode, 100. * episode / train_num_episode,
                                             score_AM_obj1.avg, score_AM_obj2.avg, loss_AM.avg))

        # Log Once, for each epoch
        self.logger.info('Epoch {:3d}: Train ({:3.0f}%)  Obj1 Score: {:.4f}, Obj2 Score: {:.4f},  Loss: {:.4f}'
                         .format(epoch, 100. * episode / train_num_episode,
                                 score_AM_obj1.avg, score_AM_obj2.avg, loss_AM.avg))

        # Prepare epoch metrics for TensorBoard
        epoch_metrics = {
            'grad_norm_avg': grad_norm_AM.avg if grad_norm_AM.count > 0 else 0.0,
            'grad_norm_max': grad_norm_max,
            'advantage_std_avg': advantage_std_AM.avg if advantage_std_AM.count > 0 else 0.0,
            'advantage_mean_avg': advantage_mean_AM.avg if advantage_mean_AM.count > 0 else 0.0,
            # Edge-aware auxiliary losses
            'edge_sup_loss_avg': edge_sup_loss_AM.avg if edge_sup_loss_AM.count > 0 else 0.0,
            'edge_sym_loss_avg': edge_sym_loss_AM.avg if edge_sym_loss_AM.count > 0 else 0.0,
            'costmap_loss_avg': costmap_loss_AM.avg if costmap_loss_AM.count > 0 else 0.0,
            'in_pretrain': in_pretrain_count > 0,
            # Gate statistics for monitoring basemap injection
            'gate_mean_avg': gate_mean_AM.avg if gate_mean_AM.count > 0 else None,
            'gate_std_avg': gate_std_AM.avg if gate_std_AM.count > 0 else None,
        }

        return score_AM_obj1.avg, score_AM_obj2.avg, loss_AM.avg, epoch_metrics

    def _get_lambda_costmap_decayed(self, lambda_base: float, epoch: int, costmap_cfg: dict) -> float:
        """
        Apply decay schedule to lambda_costmap.
        
        Supported decay types:
        - 'none' or not specified: no decay, return lambda_base
        - 'cosine': cosine annealing from lambda_base to lambda_min
        - 'linear': linear decay from lambda_base to lambda_min
        - 'exponential': exponential decay
        - 'step': step decay at specific epochs
        
        Args:
            lambda_base: Base lambda value from config
            epoch: Current epoch (1-indexed)
            costmap_cfg: Costmap config dict
        
        Returns:
            Decayed lambda value
        """
        if lambda_base <= 0:
            return lambda_base
        
        decay_type = costmap_cfg.get('lambda_decay', 'none')
        if decay_type == 'none' or not decay_type:
            return lambda_base
        
        total_epochs = self.trainer_params.get('epochs', 200)
        lambda_min = float(costmap_cfg.get('lambda_min', 0.0))
        warmup_epochs = int(costmap_cfg.get('lambda_warmup_epochs', 0))
        
        # Warmup phase: gradually increase from 0 to lambda_base
        if epoch <= warmup_epochs and warmup_epochs > 0:
            return lambda_base * (epoch / warmup_epochs)
        
        # Adjust epoch for decay calculation (after warmup)
        decay_start_epoch = max(1, warmup_epochs + 1)
        if epoch < decay_start_epoch:
            return lambda_base
        
        # Calculate progress in decay phase [0, 1]
        decay_epochs = total_epochs - decay_start_epoch + 1
        progress = (epoch - decay_start_epoch + 1) / decay_epochs
        progress = min(1.0, max(0.0, progress))
        
        if decay_type == 'cosine':
            # Cosine annealing: smooth decay
            lambda_current = lambda_min + (lambda_base - lambda_min) * (1 + np.cos(np.pi * progress)) / 2
        elif decay_type == 'linear':
            # Linear decay
            lambda_current = lambda_base - (lambda_base - lambda_min) * progress
        elif decay_type == 'exponential':
            # Exponential decay: lambda = lambda_base * decay_rate^progress
            decay_rate = float(costmap_cfg.get('lambda_decay_rate', 0.95))
            lambda_current = lambda_base * (decay_rate ** (progress * decay_epochs))
            lambda_current = max(lambda_min, lambda_current)
        elif decay_type == 'step':
            # Step decay at specific epochs
            step_epochs = costmap_cfg.get('lambda_step_epochs', [50, 100, 150])
            step_factors = costmap_cfg.get('lambda_step_factors', [0.5, 0.25, 0.1])
            lambda_current = lambda_base
            for step_epoch, factor in zip(step_epochs, step_factors):
                if epoch >= step_epoch:
                    lambda_current = lambda_base * factor
            lambda_current = max(lambda_min, lambda_current)
        else:
            # Unknown decay type, return base value
            return lambda_base
        
        return float(lambda_current)

    def _train_one_batch(self, batch_size, epoch: int):

        # Prep
        ###############################################
        self.model.train()
        
        # Load problems: either from custom dataset or randomly generated
        if self.use_custom_dataset:
            if hasattr(self, 'multi_dataset_loader') and self.multi_dataset_loader is not None:
                # Multi-dataset mode: sample from multiple datasets with basemap
                # Returns: problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name
                problems, dist_matrix, euclid_dist, basemap_path, satdino_emb_path, satdino_fmap_path, dataset_name = self.multi_dataset_loader.sample_batch(batch_size)
                self.env.load_problems(batch_size, problems=problems, distance_matrix=dist_matrix, 
                                       euclid_distance_matrix=euclid_dist, basemap_path=basemap_path,
                                       satdino_emb_path=satdino_emb_path,
                                       satdino_fmap_path=satdino_fmap_path,
                                       multimodal_augment=self.multimodal_augment)
            else:
                # Legacy single dataset mode
                from MOTSP.MOTSProblemDef import load_problems_from_npz
                problems, dist_matrix, self.dataset_idx = load_problems_from_npz(
                    self.dataset_path, batch_size, self.dataset_idx
                )
                self.env.load_problems(batch_size, problems=problems, distance_matrix=dist_matrix,
                                       multimodal_augment=self.multimodal_augment)
        else:
            self.env.load_problems(batch_size)

        # Generate preference vector
        num_objectives = self.env.num_objectives
        if num_objectives == 1:
            # For single objective, use [1.0]
            pref = torch.tensor([1.0]).float()
        else:
            # For multi-objective, sample from Dirichlet distribution
            alpha = 1
            alpha_vec = tuple([alpha] * num_objectives)
            pref = np.random.dirichlet(alpha_vec, None)
            pref = torch.tensor(pref).float()


        reset_state, _, _ = self.env.reset()
        
        self.model.decoder.assign(pref)
        self.model.pre_forward(reset_state)

        # ------------------------------------------------------------
        # Teacher forward (frozen) for distillation (optional)
        # ------------------------------------------------------------
        loss_distill = torch.tensor(0.0, device=reset_state.problems.device)
        if self.distill_enable and self.teacher_model is not None:
            # By default, skip distillation during edge-only pretrain stage (can be overridden)
            apply_in_pretrain = bool(self.distill_cfg.get('apply_in_pretrain', False))
            # We compute teacher encoding now (before RL rollout) to avoid interfering with student sampling
            with torch.no_grad():
                self.teacher_model.pre_forward(reset_state)

            scope = str(self.distill_cfg.get('scope', 'node')).lower()  # 'node' or 'all'
            node_size = int(reset_state.problems.size(1))
            if scope == 'all':
                s_tok = self.model.encoded_nodes
                t_tok = self.teacher_model.encoded_nodes
            else:
                # Default: distill only node tokens (exclude image/global tokens)
                s_tok = self.model.encoded_nodes[:, :node_size, :]
                t_tok = self.teacher_model.encoded_nodes[:, :node_size, :]

            loss_distill = self._compute_distill_loss(
                s_tok,
                t_tok,
                loss_type=self.distill_cfg.get('loss_type', 'mse'),
                normalize=bool(self.distill_cfg.get('normalize', True)),
            )

        # ------------------------------------------------------------
        # Cost-map auxiliary loss (optional, GT=roadnet_*.png)
        # ------------------------------------------------------------
        costmap_cfg = self.trainer_params.get('costmap_aux', {})
        costmap_enable = bool(costmap_cfg.get('enable', False))
        lambda_costmap_base = float(costmap_cfg.get('lambda_costmap', 0.0))
        
        # Apply decay schedule if configured
        lambda_costmap = self._get_lambda_costmap_decayed(
            lambda_costmap_base, epoch, costmap_cfg
        )
        
        loss_costmap = torch.tensor(0.0, device=reset_state.problems.device)

        if costmap_enable and lambda_costmap > 0:
            seg_logits = None
            if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'get_seg_logits'):
                seg_logits = self.model.encoder.get_seg_logits()
            if seg_logits is None:
                raise RuntimeError("costmap_aux enabled but model did not produce seg_logits. "
                                   "Ensure encoder received satdino_fmap and costmap head is enabled.")

            roadnet_gt = getattr(reset_state, 'roadnet_gt', None)
            if roadnet_gt is None:
                raise RuntimeError("costmap_aux enabled but reset_state.roadnet_gt is None. "
                                   "Ensure env loads roadnet PNG and returns it via Reset_State.")
            # roadnet_gt expected as (H,W) or (1,H,W) or (B,H,W); convert to (B,1,H,W)
            if roadnet_gt.dim() == 2:
                gt = roadnet_gt.unsqueeze(0).unsqueeze(0)
            elif roadnet_gt.dim() == 3:
                gt = roadnet_gt.unsqueeze(1)
            else:
                gt = roadnet_gt
            gt = gt.to(device=seg_logits.device, dtype=seg_logits.dtype)

            # Match batch dimension: GT may be a single map shared by the whole batch
            if gt.size(0) == 1 and seg_logits.size(0) > 1:
                gt = gt.expand(seg_logits.size(0), -1, -1, -1).contiguous()
            elif gt.size(0) != seg_logits.size(0):
                raise ValueError(
                    f"roadnet_gt batch mismatch: gt={tuple(gt.shape)} seg_logits={tuple(seg_logits.shape)}"
                )

            # Ensure shapes match
            if tuple(gt.shape[-2:]) != tuple(seg_logits.shape[-2:]):
                gt = F.interpolate(gt, size=seg_logits.shape[-2:], mode='area')
            gt = torch.clamp(gt, 0.0, 1.0)
            gt_cost = 1.0 - gt
            loss_costmap = F.binary_cross_entropy_with_logits(seg_logits, gt_cost)

        # ------------------------------------------------------------
        # Edge-aware auxiliary losses (optional)
        # ------------------------------------------------------------
        edge_sup_cfg = self.trainer_params.get('edge_supervised', {})
        pretrain_cfg = self.trainer_params.get('edge_pretrain', {})

        # Default: disabled unless explicitly enabled
        edge_sup_enable = bool(edge_sup_cfg.get('enable', False))

        # Compute edge losses only if we have a distance matrix (roadnet supervision)
        loss_edge_sup = torch.tensor(0.0, device=reset_state.problems.device)
        loss_edge_sym = torch.tensor(0.0, device=reset_state.problems.device)
        
        # Get symmetry loss config
        edge_sym_cfg = self.trainer_params.get('edge_sym_loss', {})
        edge_sym_enable = bool(edge_sym_cfg.get('enable', False))

        if (edge_sup_enable or edge_sym_enable) and getattr(self.env, 'distance_matrix', None) is not None:
            dist_mat = self.env.distance_matrix
            euclid_dist_mat = getattr(self.env, 'euclid_distance_matrix', None)  # Precomputed Euclidean distance
            
            if edge_sup_enable and hasattr(self.model, 'compute_edge_supervised_loss'):
                loss_edge_sup = self.model.compute_edge_supervised_loss(
                    problems=reset_state.problems,
                    distance_matrix=dist_mat,
                    euclid_distance_matrix=euclid_dist_mat,  # Pass precomputed Euclidean distance
                    unreachable_threshold=edge_sup_cfg.get('unreachable_threshold', None),
                    eps=float(edge_sup_cfg.get('eps', 1e-6)),
                )
            
            # Compute symmetry loss
            if edge_sym_enable and hasattr(self.model, 'compute_edge_symmetry_loss'):
                loss_edge_sym = self.model.compute_edge_symmetry_loss(
                    reduction=edge_sym_cfg.get('reduction', 'mean'),
                )

        # Optional pretrain stage: for first K epochs, train only edge losses (no RL rollout)
        pretrain_enable = bool(pretrain_cfg.get('enable', False))
        pretrain_epochs = int(pretrain_cfg.get('epochs', 0))
        in_pretrain = pretrain_enable and (epoch <= pretrain_epochs)

        if in_pretrain:
            lam_sup = float(edge_sup_cfg.get('weight', 1.0))
            lam_sym = float(edge_sym_cfg.get('weight', 0.1))
            loss_mean = lam_sup * loss_edge_sup + lam_sym * loss_edge_sym
            if costmap_enable and lambda_costmap > 0:
                loss_mean = loss_mean + lambda_costmap * loss_costmap
            # Optional: allow distillation during pretrain stage
            if self.distill_enable and bool(self.distill_cfg.get('apply_in_pretrain', False)):
                lam_kd = float(self.distill_cfg.get('lambda', 0.0))
                if lam_kd > 0:
                    loss_mean = loss_mean + lam_kd * loss_distill

            # Backward & step
            self.model.zero_grad()
            loss_mean.backward()

            total_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            grad_norm = total_norm ** 0.5

            self.optimizer.step()

            batch_metrics = {
                'grad_norm': grad_norm,
                'advantage_std': 0.0,
                'advantage_mean': 0.0,
                'edge_sup_loss': float(loss_edge_sup.item()),
                'edge_sym_loss': float(loss_edge_sym.item()),
                'costmap_loss': float(loss_costmap.item()) if (costmap_enable and lambda_costmap > 0) else 0.0,
                'distill_loss': float(loss_distill.item()) if self.distill_enable else 0.0,
                'in_pretrain': 1.0,
            }

            # No RL score in this stage
            return 0.0, 0.0, loss_mean.item(), batch_metrics
        
        prob_list = torch.zeros(size=(batch_size, self.env.pomo_size, 0))
      
        # POMO Rollout
        ###############################################
        state, reward, done = self.env.pre_step()
        
        while not done:
            selected, prob = self.model(state)
            # shape: (batch, pomo)
            state, reward, done = self.env.step(selected)
            prob_list = torch.cat((prob_list, prob[:, :, None]), dim=2)
            
        # Loss
        ###############################################
        # reward was negative, here we set it to positive to calculate TCH
        reward = - reward
        if self.trainer_params['dec_method'] == "WS":
            tch_reward = (pref * reward).sum(dim=2)
        elif self.trainer_params['dec_method'] == "TCH":
            z = torch.zeros_like(reward)  # Device-agnostic: automatically uses same device as reward
            tch_reward = pref * (reward - z)
            tch_reward, _ = tch_reward.max(dim=2)
        else:
            return NotImplementedError
        
        # set back reward to negative
        reward = -reward
        tch_reward = -tch_reward

        log_prob = prob_list.log().sum(dim=2)

        # shape = (batch, group)
    
        tch_advantage = tch_reward - tch_reward.mean(dim=1, keepdim=True)
    
        tch_loss = -tch_advantage * log_prob # Minus Sign
        # shape = (batch, group)
        loss_mean = tch_loss.mean()

        # Add edge-aware auxiliary losses (multi-task)
        if (edge_sup_enable or edge_sym_enable):
            lam_sup = float(edge_sup_cfg.get('weight', 0.0))
            lam_sym = float(edge_sym_cfg.get('weight', 0.0))
            loss_mean = loss_mean + lam_sup * loss_edge_sup + lam_sym * loss_edge_sym

        # Add cost-map auxiliary loss
        if costmap_enable and lambda_costmap > 0:
            loss_mean = loss_mean + lambda_costmap * loss_costmap

        # Add distillation loss (teacher -> student)
        if self.distill_enable and self.teacher_model is not None:
            lam_kd = float(self.distill_cfg.get('lambda', 0.0))
            if lam_kd > 0:
                loss_mean = loss_mean + lam_kd * loss_distill
        
        # Collect advantage statistics for TensorBoard
        advantage_std = tch_advantage.std().item()
        advantage_mean = tch_advantage.mean().item()
        
        # Score
        ###############################################
        _ , max_idx = tch_reward.max(dim=1)
        max_idx = max_idx.reshape(max_idx.shape[0],1)
        
        # Extract best reward for each objective
        num_objectives = self.env.num_objectives
        score_means = []
        for obj_idx in range(num_objectives):
            max_reward_obj = reward[:,:,obj_idx].gather(1, max_idx)
            score_mean_obj = - max_reward_obj.float().mean()
            score_means.append(score_mean_obj)
        
        # For backward compatibility, keep obj1 and obj2 names
        score_mean_obj1 = score_means[0]
        score_mean_obj2 = score_means[1] if num_objectives > 1 else score_means[0]
    
        #Step & Return
        ################################################
        self.model.zero_grad()
        loss_mean.backward()
        
        # Calculate gradient norm before optimizer step
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        grad_norm = total_norm ** 0.5
        
        self.optimizer.step()
        
        # Prepare batch metrics for TensorBoard
        batch_metrics = {
            'grad_norm': grad_norm,
            'advantage_std': advantage_std,
            'advantage_mean': advantage_mean,
            'edge_sup_loss': float(loss_edge_sup.item()),
            'edge_sym_loss': float(loss_edge_sym.item()),
            'costmap_loss': float(loss_costmap.item()) if (costmap_enable and lambda_costmap > 0) else 0.0,
            'distill_loss': float(loss_distill.item()) if self.distill_enable else 0.0,
            'in_pretrain': 0.0,
        }
        
        # Record gate statistics if available (for monitoring basemap gate behavior)
        if hasattr(self.model.encoder, 'gate_stats'):
            gate_stats = self.model.encoder.gate_stats
            batch_metrics['gate_mean'] = gate_stats.get('mean', 0.0)
            batch_metrics['gate_std'] = gate_stats.get('std', 0.0)
            batch_metrics['gate_min'] = gate_stats.get('min', 0.0)
            batch_metrics['gate_max'] = gate_stats.get('max', 0.0)
        
        return score_mean_obj1.item(), score_mean_obj2.item(), loss_mean.item(), batch_metrics

    def _validate_with_optimal(self):
        """
        Validate model performance against optimal solutions.
        
        Returns:
            dict: {dataset_name: {'gap_percent': float, 'model_distance': float, 'optimal_distance': float}}
        """
        self.model.eval()
        results = {}
        
        with torch.no_grad():
            for dataset_name in self.optimal_validator.dataset_names:
                num_samples = self.optimal_validator.get_num_samples(dataset_name)
                batch_size = min(self.validation_batch_size, num_samples)
                
                model_distances = []
                optimal_distances = []
                
                # Process all samples in batches
                for start_idx in range(0, num_samples, batch_size):
                    end_idx = min(start_idx + batch_size, num_samples)
                    batch_indices = np.arange(start_idx, end_idx)
                    actual_batch_size = len(batch_indices)
                    
                    # Get validation batch
                    problems, dist_matrix, euclid_dist, opt_dist, basemap_path, satdino_fmap_path = \
                        self.optimal_validator.get_validation_batch(dataset_name, batch_indices)
                    
                    # Load problems into environment
                    self.env.load_problems(
                        actual_batch_size, 
                        problems=problems, 
                        distance_matrix=dist_matrix,
                        euclid_distance_matrix=euclid_dist,
                        basemap_path=basemap_path,
                        satdino_fmap_path=satdino_fmap_path
                    )
                    
                    # Generate preference vector (single objective)
                    pref = torch.tensor([1.0]).float()
                    
                    # Reset environment
                    reset_state, _, _ = self.env.reset()
                    
                    # Model forward
                    self.model.decoder.assign(pref)
                    self.model.pre_forward(reset_state)
                    
                    # POMO Rollout (greedy)
                    state, reward, done = self.env.pre_step()
                    while not done:
                        selected, _ = self.model(state)
                        state, reward, done = self.env.step(selected)
                    
                    # reward shape: (batch, pomo, num_objectives)
                    # For single objective, get the best among POMO
                    # reward is negative distance, so we negate and take min
                    tour_distances = -reward[:, :, 0]  # (batch, pomo)
                    best_distances = tour_distances.min(dim=1).values  # (batch,)
                    
                    model_distances.extend(best_distances.cpu().numpy().tolist())
                    optimal_distances.extend(opt_dist.tolist())
                
                # Calculate gap: (model - optimal) / optimal * 100%
                model_distances = np.array(model_distances)
                optimal_distances = np.array(optimal_distances)
                
                gap_percent = np.mean((model_distances - optimal_distances) / optimal_distances * 100)
                
                results[dataset_name] = {
                    'gap_percent': gap_percent,
                    'model_distance': np.mean(model_distances),
                    'optimal_distance': np.mean(optimal_distances),
                }
        
        self.model.train()
        return results