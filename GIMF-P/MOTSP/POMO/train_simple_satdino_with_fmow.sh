#!/bin/bash
# Simplified SatDINO Edge Prediction Model with Feature-level VICReg
# 
# This script uses Feature-level VICReg consistency loss for learning 
# rotation-invariant visual features. Unlike output-level consistency,
# VICReg works on node embeddings (pure visual features) which prevents
# the model from taking "geometric shortcuts" via Euclidean distance.
#
# Key features:
# - Feature-level VICReg: Works on node_embeddings, not final predictions
# - Variance regularization: Prevents representation collapse
# - Covariance regularization: Decorrelates embedding dimensions
# - FMoW data: Additional visual variance from diverse satellite imagery
#
# VICReg parameters:
# - vicreg_lambda_inv: Invariance loss weight (features match after rotation)
# - vicreg_lambda_var: Variance loss weight (prevent collapse to constant)
# - vicreg_lambda_cov: Covariance loss weight (decorrelate dimensions)
# - vicreg_var_threshold: Target std threshold (1.0 for LayerNorm'd features)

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
    --dropout 0.15 \
    --num_bins 16 \
    --max_edges_per_sample 100 \
    --use_directional_head 1 \
    --directional_num_heads 4 \
    --feature_mode relative \
    --use_instance_norm 1 \
    --feature_dropout 0.2 \
    --lambda_reg 0.1 \
    --lambda_cls 0.0 \
    --ranking_loss_weight 5.0 \
    --ranking_temperature 0.1 \
    --pairwise_loss_weight 0.0 \
    --pairwise_margin 0.10 \
    --pairwise_epsilon 0.10 \
    --pairwise_delta 0.15 \
    --pairwise_easy_ratio 0.0 \
    --pairwise_easy_delta 0.3 \
    --lambda_cons 1.0 \
    --vicreg_lambda_inv 1.0 \
    --vicreg_lambda_var 1.0 \
    --vicreg_lambda_cov 0.04 \
    --vicreg_var_threshold 1.0 \
    --lambda_fmow 0.5 \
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
    --save_dir ./runs_simple_satdino_fmow \
    --fmow_root ../../../MMDataset/fmow_unsupervised_5k \
    --fmow_batch_size 32 \
    --fmow_cache_memory 1 \
    --script_path "$0"
