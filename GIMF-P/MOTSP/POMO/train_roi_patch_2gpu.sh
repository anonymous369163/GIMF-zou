#!/bin/bash
# ROI Patch-based Edge Pretraining - 2 GPU DDP version
# Effective batch size: 64 * 2 = 128
# 
# Architecture:
# - 128x128 basemap -> 64x64 ROI per node -> 16 patches (4x4 grid of 16x16)
# - Fusion: image patches attend to K nearest visible graph nodes
# - Edge prediction: only within visible node pairs
# - Loss: Regression (Smooth L1) + ListNet Ranking Loss

cd /home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate satdino

# Set GPU devices (modify as needed)
export CUDA_VISIBLE_DEVICES=2,3

# Random port to avoid conflicts when running multiple experiments
MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using master port: $MASTER_PORT"

# Run with 2 GPUs
torchrun --nproc_per_node=2 --master_port=$MASTER_PORT \
roi_patch_pretrain.py \
    --distributed 1 \
    --seed 1234 \
    --epochs 200 \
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
    --dropout 0.1 \
    --topk_visible 10 \
    --num_bins 16 \
    --max_edges_per_sample 100 \
    --ranking_loss_weight 1.0 \
    --ranking_temperature 0.1 \
    --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset \
    --npz_suffix p20 \
    --problem_size 20 \
    --regions all \
    --num_batches_per_epoch 500 \
    --val_interval 5 \
    --val_batches 50 \
    --save_dir ./runs_roi_patch \
    --script_path "$0"
