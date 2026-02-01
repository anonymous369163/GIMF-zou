#!/bin/bash
# Simplified SatDINO Edge Prediction Model - 8 GPU DDP version
# Effective batch size: 128 * 8 = 1024
# 
# Architecture (Simplified):
# - SatDINO feature map (14x14, 384d) -> Extract ROI patches per node (4x4=16 patches)
# - Self-attention within each ROI's patches (2 layers)
# - Either:
#   a) Bilinear sample at node center -> node feature (default)
#   b) Direction-aware cross-attention -> dynamic feature (use_directional_head=1)
# - MLP predicts edge log-detour from [hi, hj, |hi-hj|, edge_geom]
#
# Key differences from full model:
# - NO graph encoder (coordinate-based self-attention)
# - NO cross-modal fusion layers
# - ONLY local ROI self-attention + MLP/DirectionalHead
# - Much fewer parameters, faster training, lower overfitting risk
#
# DirectionalEdgeHead (use_directional_head=1):
# - Instead of mean pooling or bilinear sampling at node center,
#   uses edge direction (dx, dy, dir_sin, dir_cos) as Query to
#   attend to relevant patches in source and destination ROIs.
# - Preserves spatial structure: "look towards the target to find obstacles"
# - Key insight: when predicting edge i->j, focus on patches in i's ROI
#   that are in the direction of j (potential obstacles on the path)
#
# Anti-Overfitting Features:
# - Instance Normalization (use_instance_norm=1): Normalizes each sample's features
#   independently, removing global style/lighting fingerprints that could leak map identity.
#   The model learns relative patterns, not absolute values like "this map is brighter".
# - Feature Dropout (feature_dropout=0.4): High dropout (30-50%) on input features prevents
#   the model from relying on specific "fingerprint dimensions" in SatDINO features.
# - Unsupervised Consistency Loss (lambda_cons=0.5): Enforces geometric invariance by
#   requiring consistent predictions when the map is rotated or flipped. This prevents
#   the model from memorizing absolute coordinates and improves generalization to unseen maps.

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
    --embedding_dim 128 \
    --num_attn_layers 2 \
    --num_heads 8 \
    --dropout 0.1 \
    --num_bins 16 \
    --max_edges_per_sample 100 \
    --use_directional_head 1 \
    --directional_num_heads 4 \
    --feature_mode relative \
    --use_instance_norm 1 \
    --feature_dropout 0.4 \
    --lambda_reg 1.0 \
    --lambda_cls 0.0 \
    --ranking_loss_weight 0.5 \
    --ranking_temperature 0.1 \
    --pairwise_loss_weight 2.0 \
    --pairwise_margin 0.1 \
    --pairwise_epsilon 0.10 \
    --pairwise_delta 0.15 \
    --pairwise_easy_ratio 0.0    \
    --pairwise_easy_delta 0.3 \
    --lambda_cons 30 \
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
