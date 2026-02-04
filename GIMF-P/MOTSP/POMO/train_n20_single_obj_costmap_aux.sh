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

# Activate conda env
# if [ -f "$(conda info --base)/etc/profile.d/conda.sh" ]; then
#   source "$(conda info --base)/etc/profile.d/conda.sh"
# fi
# conda activate satdino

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

# IMPORTANT: basemap_normalize must be none for roadnet GT (0~1 mask)
BASEMAP_NORMALIZE="none"
BASEMAP_NORM_CLIP=0

# We can pass --use_basemap 0; the python script will still load roadnet GT
# when costmap_aux_enable=1 (no GT leakage into input).
USE_BASEMAP=1

# SatDINO (required)
USE_PRECOMPUTED_SATDINO=1
USE_SATDINO_GLOBAL=0

# Costmap auxiliary
COSTMAP_AUX_ENABLE=0
LAMBDA_COSTMAP=1.0

# Disable basemap-ROI/global-token pipelines (they require in_channels>1 and would leak GT)
USE_NODE_BASEMAP=0
USE_GLOBAL_TOKENS=0
LOCAL_ROI_AS_IMG_TOKENS=0
LOCAL_ROI_IN_FUSION=0
ROI_NODE_FUSION_MODE="none"

# Disable edge modules for a clean ablation (optional; set to 1 if you want)
USE_EDGE_HEAD=0
USE_EDGE_BIAS=0
EDGE_PRETRAIN_ENABLE=0
EDGE_SUP_ENABLE=0
EDGE_RANK_ENABLE=0
EDGE_SYM_ENABLE=0
EDGE_HUBER_ENABLE=0

# 方案B: 将距离矩阵注入到encoder
USE_DISTANCE_IN_ENCODER=1  # 关闭embedding注入
DISTANCE_USE_STATS=0

# 方案B变体: 在attention score中加距离bias（方式1，推荐）
USE_DISTANCE_IN_ATTENTION=0
DISTANCE_ATTENTION_BETA=2.0  # 建议范围1~5，从2.0开始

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
  --use_basemap $USE_BASEMAP \
  --basemap_normalize $BASEMAP_NORMALIZE \
  --basemap_norm_clip $BASEMAP_NORM_CLIP \
  --use_precomputed_satdino $USE_PRECOMPUTED_SATDINO \
  --use_satdino_global $USE_SATDINO_GLOBAL \
  --costmap_aux_enable $COSTMAP_AUX_ENABLE \
  --lambda_costmap $LAMBDA_COSTMAP \
  --use_node_basemap $USE_NODE_BASEMAP \
  --use_global_tokens $USE_GLOBAL_TOKENS \
  --local_roi_as_img_tokens $LOCAL_ROI_AS_IMG_TOKENS \
  --local_roi_in_fusion $LOCAL_ROI_IN_FUSION \
  --roi_node_fusion_mode $ROI_NODE_FUSION_MODE \
  --use_edge_head $USE_EDGE_HEAD \
  --use_edge_bias $USE_EDGE_BIAS \
  --use_distance_in_encoder $USE_DISTANCE_IN_ENCODER \
  --distance_use_stats $DISTANCE_USE_STATS \
  --use_distance_in_attention $USE_DISTANCE_IN_ATTENTION \
  --distance_attention_beta $DISTANCE_ATTENTION_BETA \
  --edge_pretrain_enable $EDGE_PRETRAIN_ENABLE \
  --edge_sup_enable $EDGE_SUP_ENABLE \
  --edge_rank_enable $EDGE_RANK_ENABLE \
  --edge_sym_enable $EDGE_SYM_ENABLE \
  --edge_huber_enable $EDGE_HUBER_ENABLE \
  --script_path \"$SCRIPT_PATH\" \
  $DEBUG_FLAG"

echo "Command:"
echo "$CMD"
echo ""
eval $CMD

