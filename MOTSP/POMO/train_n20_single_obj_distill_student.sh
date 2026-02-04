#!/bin/bash
# =============================================================================
# MOTSP N20 Single Objective - Student Training with Teacher Distillation
# =============================================================================
#
# Student:
# - use_distance_in_encoder = 0 (NO GT distance injection)
# Teacher:
# - loaded from checkpoint, typically trained with use_distance_in_encoder = 1
# - frozen; provides token-level supervision (default: node tokens only)
#
# Usage:
#   ./train_n20_single_obj_distill_student.sh <gpu> [debug]
#
# Examples:
#   ./train_n20_single_obj_distill_student.sh 0
#   ./train_n20_single_obj_distill_student.sh 1 debug
#
# Notes:
# - This script expects the teacher checkpoint to be compatible with MOTSPModel/TSPModel.
# - Distillation loss is implemented in MOTSPTrainer.py (distill.* config).
#

set -euo pipefail

# Absolute path of this script (saved into result/src/)
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

# Activate conda env (for Git Bash on Windows)
source "/d/Users/yuepeng/anaconda3/etc/profile.d/conda.sh"
conda activate torch_cuda_r

GPU=${1:-0}

# Default teacher checkpoint path (update here if you switch teacher)
TEACHER_CKPT_PATH="result/20260204_170540_train__tsp_n20_single_obj_402loc_28.67340+32.03966+beijing+28more_blackW3x3_roadnet_aux_bias_off/checkpoint_motsp-90.pt"

# Optional override via env var:
#   TEACHER_CKPT_PATH="..." ./train_n20_single_obj_distill_student.sh 0
TEACHER_CKPT_PATH="${TEACHER_CKPT_PATH_OVERRIDE:-$TEACHER_CKPT_PATH}"

if [ ! -f "${TEACHER_CKPT_PATH}" ]; then
  echo "Error: teacher checkpoint not found:"
  echo "  ${TEACHER_CKPT_PATH}"
  echo ""
  echo "Fix it by either:"
  echo "  - editing TEACHER_CKPT_PATH in this script, or"
  echo "  - setting TEACHER_CKPT_PATH_OVERRIDE to an existing file"
  exit 2
fi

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
BATCH_SIZE=256
LEARNING_RATE=1e-4
RANDOM_SEED=1234
VALIDATION_INTERVAL=5

# Environment / supervision
USE_DISTANCE_MATRIX=1
MULTIMODAL_AUGMENT=1

# SatDINO (recommended in your current pipeline)
USE_PRECOMPUTED_SATDINO=1
USE_SATDINO_GLOBAL=0

# Costmap auxiliary (optional)
COSTMAP_AUX_ENABLE=0
LAMBDA_COSTMAP=1.0

# Disable edge modules for a clean ablation (optional; set to 1 if you want)
USE_EDGE_HEAD=0
USE_EDGE_BIAS=0
EDGE_PRETRAIN_ENABLE=0
EDGE_SUP_ENABLE=0
EDGE_SYM_ENABLE=0

# -------------------------
# Student model config
# -------------------------
# Student MUST NOT use GT distance injection
USE_DISTANCE_IN_ENCODER=0
DISTANCE_USE_STATS=1

# -------------------------
# Distillation config
# -------------------------
DISTILL_ENABLE=1
DISTILL_LAMBDA=0.1
DISTILL_LOSS_TYPE="mse"     # mse | cosine | rel_mse
DISTILL_SCOPE="node"        # node | all
DISTILL_NORMALIZE=1
DISTILL_APPLY_IN_PRETRAIN=0

# Teacher behavior overrides (default: teacher uses distance injection)
DISTILL_TEACHER_USE_DISTANCE_IN_ENCODER=1
# -1: inherit student distance_use_stats; 0/1: force teacher distance_use_stats
DISTILL_TEACHER_DISTANCE_USE_STATS=-1

cd "$(dirname "$0")"

echo "Command:"
echo "python train_motsp_n20_single_obj.py [args...]"
echo ""

python train_motsp_n20_single_obj.py \
  --gpu "$GPU" \
  --dataset_root "$DATASET_ROOT" \
  --regions "$REGIONS" \
  --split_strategy "$SPLIT_STRATEGY" \
  --split_seed "$SPLIT_SEED" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LEARNING_RATE" \
  --seed "$RANDOM_SEED" \
  --validation_interval "$VALIDATION_INTERVAL" \
  --use_distance_matrix "$USE_DISTANCE_MATRIX" \
  --multimodal_augment "$MULTIMODAL_AUGMENT" \
  --use_precomputed_satdino "$USE_PRECOMPUTED_SATDINO" \
  --use_satdino_global "$USE_SATDINO_GLOBAL" \
  --costmap_aux_enable "$COSTMAP_AUX_ENABLE" \
  --lambda_costmap "$LAMBDA_COSTMAP" \
  --use_edge_head "$USE_EDGE_HEAD" \
  --use_edge_bias "$USE_EDGE_BIAS" \
  --use_distance_in_encoder "$USE_DISTANCE_IN_ENCODER" \
  --distance_use_stats "$DISTANCE_USE_STATS" \
  --edge_pretrain_enable "$EDGE_PRETRAIN_ENABLE" \
  --edge_sup_enable "$EDGE_SUP_ENABLE" \
  --edge_sym_enable "$EDGE_SYM_ENABLE" \
  --distill_enable "$DISTILL_ENABLE" \
  --distill_teacher_ckpt_path "$TEACHER_CKPT_PATH" \
  --distill_lambda "$DISTILL_LAMBDA" \
  --distill_loss_type "$DISTILL_LOSS_TYPE" \
  --distill_scope "$DISTILL_SCOPE" \
  --distill_normalize "$DISTILL_NORMALIZE" \
  --distill_apply_in_pretrain "$DISTILL_APPLY_IN_PRETRAIN" \
  --distill_teacher_use_distance_in_encoder "$DISTILL_TEACHER_USE_DISTANCE_IN_ENCODER" \
  --distill_teacher_distance_use_stats "$DISTILL_TEACHER_DISTANCE_USE_STATS" \
  --script_path "$SCRIPT_PATH" \
  $DEBUG_FLAG

