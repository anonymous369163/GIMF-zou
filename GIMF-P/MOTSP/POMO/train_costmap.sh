#!/bin/bash
# =============================================================================
# Cost-map only training (SatDINO -> cost map)
# =============================================================================
#
# This script trains ONLY the cost-map prediction head.
# Requirements:
# - --lambda_seg > 0
# - --lambda_cons == 0
# - --lambda_fmow == 0
#
# Outputs are saved to --save_dir (default: ./runs_costmap)
#

set -euo pipefail

cd /home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate satdino

# GPU devices (edit as needed)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# NCCL settings (same as previous script)
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG=WARN

# Random port
MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using master port: $MASTER_PORT"

torchrun --nproc_per_node=8 --master_port=$MASTER_PORT \
roi_patch_pretrain.py \
  --distributed 1 \
  --seed 1234 \
  --epochs 500 \
  --batch_size 64 \
  --lr 1e-4 \
  --weight_decay 1e-3 \
  --clip_grad 1.0 \
  --img_size 128 \
  --roi_size 64 \
  --patch_size 16 \
  --fmap_size 14 \
  --use_instance_norm 1 \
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
  --save_dir ./runs_costmap \
  --script_path "$0" \
  --lambda_seg 1 \
  --lambda_cons 0 \
  --lambda_fmow 0

