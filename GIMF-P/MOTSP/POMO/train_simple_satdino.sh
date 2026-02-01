#!/bin/bash
# Simplified SatDINO Edge Prediction Model with Feature-level VICReg
# 
# This is a minimal configuration with only:
# - Regression Loss (Smooth L1): Predicts log(detour_ratio)
# - Feature-level VICReg Loss: Enforces rotation-invariant visual feature learning
#
# No other losses are used (no classification, ranking, or pairwise losses).
# No external unsupervised data (FMoW) is used.
#
# =============================================================================
# Loss Configuration:
# =============================================================================
# L_total = lambda_reg * L_reg + lambda_cons * L_vicreg
#
# L_reg: Smooth L1 loss on log(road_dist / euclid_dist)
# L_vicreg: Feature-level VICReg on node_embeddings (pure visual features)
#   - Invariance: Features should match after geometric transformation
#   - Variance: Prevent representation collapse (each dim has std >= 1)
#   - Covariance: Decorrelate embedding dimensions
#
# =============================================================================
# VICReg Parameters:
# =============================================================================
# - vicreg_lambda_inv: Weight for invariance loss (default: 1.0)
# - vicreg_lambda_var: Weight for variance loss (default: 1.0)
# - vicreg_lambda_cov: Weight for covariance loss (default: 0.04)
# - vicreg_var_threshold: Target std threshold (default: 1.0)
#
# =============================================================================
# Anti-Overfitting Features:
# =============================================================================
# - Instance Normalization: Removes global style/lighting fingerprints
# - High Feature Dropout (0.4): Prevents fingerprint dimension reliance
# - VICReg: Forces rotation-invariant visual features (no geometric shortcuts)

cd /home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate satdino

# Set GPU devices (use all 8 GPUs: 0-7)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# NCCL settings to avoid communication errors on H20 GPUs
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG=WARN

# Random port to avoid conflicts when running multiple experiments
MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using master port: $MASTER_PORT"

# Run with 8 GPUs
torchrun --nproc_per_node=8 --master_port=$MASTER_PORT \
roi_patch_pretrain.py \
    --distributed 1 \
    --seed 1234 \
    --epochs 200 \
    --batch_size 128 \
    --lr 1e-4 \
    --weight_decay 1e-3 \
    --clip_grad 1.0 \
    --model_type simple \
    --img_size 128 \
    --roi_size 64 \
    --patch_size 16 \
    --fmap_size 14 \
    --roi_grid_size 7 \
    --embedding_dim 128 \
    --num_attn_layers 2 \
    --num_heads 8 \
    --dropout 0.1 \
    --num_bins 0 \
    --max_edges_per_sample 100 \
    --use_directional_head 1 \
    --directional_num_heads 4 \
    --feature_mode relative \
    --use_instance_norm 1 \
    --feature_dropout 0.4 \
    --lambda_reg 1.0 \
    --lambda_cls 0.0 \
    --ranking_loss_weight 0.0 \
    --pairwise_loss_weight 0.0 \
    --lambda_cons 1.0 \
    --vicreg_lambda_inv 1.0 \
    --vicreg_lambda_var 1.0 \
    --vicreg_lambda_cov 0.04 \
    --vicreg_var_threshold 1.0 \
    --satdino_only 1 \
    --satdino_dim 384 \
    --dataset_root ../../../MMDataset/Gen_dataset_V2/Gen_dataset \
    --use_v2_dataset 1 \
    --num_unseen_maps 5 \
    --val_samples_per_unseen_map 40 \
    --val_seen_total 200 \
    --problem_size 20 \
    --regions all \
    --num_batches_per_epoch 200 \
    --val_interval 10 \
    --val_batches 50 \
    --save_dir ./runs_simple_satdino \
    --script_path "$0"
