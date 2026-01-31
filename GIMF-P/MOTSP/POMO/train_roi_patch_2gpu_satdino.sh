#!/bin/bash
# ROI Patch-based Edge Pretraining - 2 GPU DDP version with SatDINO Features
# Effective batch size: 64 * 2 = 128
# 
# This version enables SatDINO feature integration for semantic enrichment.
# SatDINO provides pretrained satellite image features that complement the
# geometric information from basemap probability maps.
#
# Architecture:
# - 64x64 basemap -> 32x32 ROI per node -> 4 patches (2x2 grid of 16x16)
# - SatDINO: 14x14 spatial features -> ROI sampling -> fused with basemap tokens
# - Fusion: image patches attend to K nearest visible graph nodes
# - Edge prediction: only within visible node pairs

cd /home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate satdino

# Set GPU devices (modify as needed)
export CUDA_VISIBLE_DEVICES=5,6

# Random port to avoid conflicts when running multiple experiments
MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using master port: $MASTER_PORT"

# Run with 2 GPUs
torchrun --nproc_per_node=2 --master_port=$MASTER_PORT \
roi_patch_pretrain.py \
    --distributed 1 \
    --seed 1234 \
    --epochs 400 \
    --batch_size 128 \
    --lr 1e-4 \
    --weight_decay 1e-6 \
    --clip_grad 1.0 \
    --img_size 128 \
    --roi_size 64 \
    --patch_size 16 \
    --in_channels 2 \
    --use_point_channel \
    --embedding_dim 128 \
    --num_img_layers 3 \
    --num_graph_layers 3 \
    --num_fusion_layers 2 \
    --num_heads 8 \
    --dropout 0.15 \
    --topk_visible 10 \
    --num_bins 16 \
    --max_edges_per_sample 100 \
    --lambda_reg 0.1 \
    --lambda_cls 0.0 \
    --ranking_loss_weight 0.0 \
    --ranking_temperature 0.1 \
    --pairwise_loss_weight 1.0 \
    --pairwise_margin 0.1 \
    --pairwise_epsilon 0.10 \
    --pairwise_delta 0.15 \
    --pairwise_easy_ratio 0.25 \
    --pairwise_easy_delta 0.3 \
    --use_satdino 1 \
    --satdino_dim 384 \
    --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset \
    --npz_suffix p20 \
    --problem_size 20 \
    --regions all \
    --num_batches_per_epoch 250 \
    --val_interval 5 \
    --val_batches 50 \
    --save_dir ./runs_roi_patch_satdino \
    --script_path "$0"
