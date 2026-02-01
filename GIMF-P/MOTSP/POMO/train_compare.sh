#!/bin/bash
# =============================================================================
# Simple Pairwise Compare Model: Binary Classification
# =============================================================================
# 
# Core idea: Given two edges with SIMILAR Euclidean distance,
# predict which one has a larger detour.
#
# Why this is the simplest and most fair task:
# 1. Controls for Euclidean distance - model MUST learn from visual features
# 2. Binary classification is simpler than regression
# 3. Cannot "cheat" using distance information
# 4. Directly measures "obstacle detection" ability
#
# Architecture:
# 1. Sample features along each edge path (5 points)
# 2. Encode path -> edge embedding (64 dim)
# 3. Compare two embeddings -> binary prediction
#
# Key parameters:
#   --pairwise_epsilon 0.05   # EU distance must be within 5% to be "similar"
#   --pairwise_num_pairs 100  # Number of pairs to sample per batch
#
# ~62K params (very lightweight!)
#

cd /home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate satdino

# Set GPU devices (use all 8 GPUs: 0-7)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# NCCL settings
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG=WARN

# Random port
MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using master port: $MASTER_PORT"

# Run with 8 GPUs
torchrun --nproc_per_node=8 --master_port=$MASTER_PORT \
roi_patch_pretrain.py \
    --distributed 1 \
    --seed 1234 \
    --epochs 200 \
    --batch_size 64 \
    --lr 1e-4 \
    --weight_decay 1e-3 \
    --clip_grad 1.0 \
    --model_type compare \
    --img_size 128 \
    --roi_size 64 \
    --patch_size 16 \
    --fmap_size 14 \
    --embedding_dim 64 \
    --dropout 0.2 \
    --max_edges_per_sample 1000 \
    --use_instance_norm 1 \
    --pairwise_epsilon 0.05 \
    --pairwise_num_pairs 100 \
    --min_detour_diff 0.15 \
    --lambda_cons 0.0 \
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
    --save_dir ./runs_compare \
    --script_path "$0" \
    --lambda_seg 1 \
    --lambda_fmow 0
