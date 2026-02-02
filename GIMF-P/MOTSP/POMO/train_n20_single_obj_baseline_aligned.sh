#!/bin/bash
# =============================================================================
# MOTSP N20 Single Objective - Baseline (Aligned)
# =============================================================================
#
# Goal: Provide a fair baseline for comparison with:
#   train_n20_single_obj_costmap_aux.sh
#
# Baseline definition:
# - NO SatDINO vision stream (no satdino_fmap, no satdino_global)
# - NO costmap auxiliary task (costmap_aux_enable=0)
# - NO basemap ROI / global tokens (so no GT map leakage)
# - Input to model: points-only (black/white point canvas)
#
# Everything else (dataset, regions, split, epochs, batch_size, lr, validation_interval)
# is aligned with the costmap-aux run script for fair comparison.
#
# Usage:
#   ./train_n20_single_obj_baseline_aligned.sh           # GPU 0
#   ./train_n20_single_obj_baseline_aligned.sh 1         # GPU 1
#   ./train_n20_single_obj_baseline_aligned.sh 0 debug   # debug mode
#

set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

# Activate conda env (same as main runs)
if [ -f "$(conda info --base)/etc/profile.d/conda.sh" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate satdino

GPU=${1:-0}
DEBUG_FLAG=""
if [ "${2:-}" == "debug" ]; then
  DEBUG_FLAG="--debug"
fi

# -------------------------
# Aligned common settings
# -------------------------
DATASET_ROOT="../../../MMDataset/Gen_dataset_V2/Gen_dataset"
REGIONS="all"
SPLIT_STRATEGY="random_per_city"
SPLIT_SEED="42"

EPOCHS=200
BATCH_SIZE=128
LEARNING_RATE=1e-4
RANDOM_SEED=1234
VALIDATION_INTERVAL=10

USE_DISTANCE_MATRIX=1
MULTIMODAL_AUGMENT=1

# -------------------------
# Baseline-only switches
# -------------------------
USE_BASEMAP=0
BASEMAP_NORMALIZE="none"
BASEMAP_NORM_CLIP=0

# Explicitly disable any SatDINO usage
USE_PRECOMPUTED_SATDINO=0
USE_SATDINO_GLOBAL=0
PRETRAINED_SATDINO=0

# Explicitly disable costmap auxiliary
COSTMAP_AUX_ENABLE=0
LAMBDA_COSTMAP=0.0

# Explicitly disable basemap fusion modules
USE_NODE_BASEMAP=0
USE_GLOBAL_TOKENS=0
LOCAL_ROI_AS_IMG_TOKENS=0
LOCAL_ROI_IN_FUSION=0
ROI_NODE_FUSION_MODE="none"

# Disable edge modules for a clean baseline
USE_EDGE_HEAD=0
USE_EDGE_BIAS=0
EDGE_PRETRAIN_ENABLE=0
EDGE_SUP_ENABLE=0
EDGE_RANK_ENABLE=0
EDGE_SYM_ENABLE=0
EDGE_HUBER_ENABLE=0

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
  --pretrained_satdino $PRETRAINED_SATDINO \
  --costmap_aux_enable $COSTMAP_AUX_ENABLE \
  --lambda_costmap $LAMBDA_COSTMAP \
  --use_node_basemap $USE_NODE_BASEMAP \
  --use_global_tokens $USE_GLOBAL_TOKENS \
  --local_roi_as_img_tokens $LOCAL_ROI_AS_IMG_TOKENS \
  --local_roi_in_fusion $LOCAL_ROI_IN_FUSION \
  --roi_node_fusion_mode $ROI_NODE_FUSION_MODE \
  --use_edge_head $USE_EDGE_HEAD \
  --use_edge_bias $USE_EDGE_BIAS \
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

