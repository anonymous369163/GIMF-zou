#!/bin/bash
# =============================================================================
# MOTSP N20 Single Objective - SatDINO Fusion + Costmap Auxiliary (V2)
# =============================================================================
#
# This script runs the new training configuration:
# - Dataset: Gen_dataset_V2/Gen_dataset
# - Input to model: points-only (in_channels will be forced to 1 by costmap_aux_enable)
# - Vision stream: precomputed satdino_fmap_*.npy (required)
# - Auxiliary task: cost-map (GT = roadnet_*.png preferred, fallback mask_prob_*.tif)
# - IMPORTANT: GT basemap/roadnet is used ONLY for auxiliary loss, NOT fed into xy_img channels.
#
# Usage:
#   ./train_n20_single_obj_costmap_aux.sh           # GPU 0
#   ./train_n20_single_obj_costmap_aux.sh 1         # GPU 1
#   ./train_n20_single_obj_costmap_aux.sh 0 debug   # debug mode
#

set -euo pipefail

# Absolute path of this script (saved into result/src/)
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

# Activate conda env (for Git Bash on Windows)
# Try multiple possible conda installation paths
CONDA_PATHS=(
  "/d/Users/yuepeng/anaconda3"
  "/c/Users/yuepeng/anaconda3"
  "/c/Users/yuepeng/miniconda3"
  "/c/ProgramData/anaconda3"
  "/c/ProgramData/miniconda3"
  "/c/Anaconda3"
  "/c/Miniconda3"
  "$HOME/anaconda3"
  "$HOME/miniconda3"
)

CONDA_FOUND=0
for CONDA_BASE in "${CONDA_PATHS[@]}"; do
  if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    echo "Found conda at: $CONDA_BASE"
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate torch_cuda_r
    CONDA_FOUND=1
    break
  fi
done

if [ $CONDA_FOUND -eq 0 ]; then
  echo "ERROR: Could not find conda installation!"
  echo "Please run 'where conda' in PowerShell and update the CONDA_PATHS in this script."
  exit 1
fi

GPU=${1:-0}
DEBUG_FLAG=""
if [ "${2:-}" == "debug" ]; then
  DEBUG_FLAG="--debug"
fi

# -------------------------
# Core config (new pipeline)
# -------------------------
DATASET_ROOT="../../../MMDataset/Gen_dataset_V2/Gen_dataset"
REGIONS="all"
SPLIT_STRATEGY="random_per_city"
SPLIT_SEED="42"

EPOCHS=200
BATCH_SIZE=128
LEARNING_RATE=1e-4
RANDOM_SEED=1234
VALIDATION_INTERVAL=5

# Environment / supervision
USE_DISTANCE_MATRIX=1
MULTIMODAL_AUGMENT=1

# SatDINO (required)
USE_PRECOMPUTED_SATDINO=1
USE_SATDINO_GLOBAL=0

# Costmap auxiliary
COSTMAP_AUX_ENABLE=0
LAMBDA_COSTMAP=1.0

# Disable edge modules for a clean ablation (optional; set to 1 if you want)
USE_EDGE_HEAD=0
USE_EDGE_BIAS=0
EDGE_PRETRAIN_ENABLE=0
EDGE_SUP_ENABLE=0
EDGE_SYM_ENABLE=0

# 方案B: 将距离矩阵注入到encoder
USE_DISTANCE_IN_ENCODER=1  # 关闭embedding注入
DISTANCE_USE_STATS=0

cd "$(dirname "$0")"

SPLIT_ARGS="--split_strategy $SPLIT_STRATEGY --split_seed $SPLIT_SEED"

CMD="python train_motsp_n20_single_obj.py \
  --gpu $GPU \
  --dataset_root $DATASET_ROOT \
  --regions $REGIONS \
  $SPLIT_ARGS \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --lr $LEARNING_RATE \
  --seed $RANDOM_SEED \
  --validation_interval $VALIDATION_INTERVAL \
  --use_distance_matrix $USE_DISTANCE_MATRIX \
  --multimodal_augment $MULTIMODAL_AUGMENT \
  --use_precomputed_satdino $USE_PRECOMPUTED_SATDINO \
  --use_satdino_global $USE_SATDINO_GLOBAL \
  --costmap_aux_enable $COSTMAP_AUX_ENABLE \
  --lambda_costmap $LAMBDA_COSTMAP \
  --use_edge_head $USE_EDGE_HEAD \
  --use_edge_bias $USE_EDGE_BIAS \
  --use_distance_in_encoder $USE_DISTANCE_IN_ENCODER \
  --distance_use_stats $DISTANCE_USE_STATS \
  --edge_pretrain_enable $EDGE_PRETRAIN_ENABLE \
  --edge_sup_enable $EDGE_SUP_ENABLE \
  --edge_sym_enable $EDGE_SYM_ENABLE \
  --script_path \"$SCRIPT_PATH\" \
  $DEBUG_FLAG"

echo "Command:"
echo "$CMD"
echo ""
eval $CMD

