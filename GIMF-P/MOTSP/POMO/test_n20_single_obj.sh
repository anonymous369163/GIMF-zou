#!/bin/bash
##########################################################################################
# Test Script for MOTSP N20 Single Objective Models
# 
# 20260120 版本: 使用对角线划分 (test=00,05,10,15)
# 
# This script tests trained models on the held-out test set.
# - 20260120 models: diagonal split (test folders: 00,05,10,15)
# - 20260118 models: old split (test folders: 00-03)
#
# Model configurations (与 train_n20_single_obj.sh 参数一致):
# - Basemap model: patch_size=48, white_on_black, 3x3 dilation, zscore normalization
#                  + Node ROI (cnn, k=43, scales=1,2) + Global Tokens (3x3 grid, 144x144)
#                  + Basemap Gate + Edge Head (rank loss only)
# - Baseline model: patch_size=48, black_on_white, 1x1, no basemap
#
# Usage:
#   ./test_n20_single_obj.sh                    # Test both models with default settings
#   ./test_n20_single_obj.sh 1                  # Use GPU 1
#   ./test_n20_single_obj.sh 0 basemap          # Test only basemap model
#   ./test_n20_single_obj.sh 0 baseline         # Test only baseline model
#   ./test_n20_single_obj.sh 0 compare          # Compare both models
#   ./test_n20_single_obj.sh 0 compare test diagonal  # Test on diagonal split (default)
#   ./test_n20_single_obj.sh 0 compare test old       # Test on old split (00-03)
##########################################################################################

#=============================================================================
# Environment Setup (环境激活)
#=============================================================================
# 激活 conda 环境 torch_cuda
if [ -f "$(conda info --base)/etc/profile.d/conda.sh" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate torch_cuda
    echo "Activated conda environment: torch_cuda"
else
    echo "Warning: conda.sh not found. Trying direct activation..."
    conda activate torch_cuda || {
        echo "Error: Failed to activate torch_cuda environment"
        echo "Please ensure conda is initialized and torch_cuda environment exists"
        exit 1
    }
fi

# 验证 Python 环境
PYTHON_ENV=$(python -c "import sys; print(sys.executable)" 2>/dev/null)
if [ $? -eq 0 ]; then
    echo "Using Python: $PYTHON_ENV"
else
    echo "Error: Failed to verify Python environment"
    exit 1
fi

#=============================================================================
# Configurable Parameters
#=============================================================================

# Basic settings
GPU=${1:-0}                     # GPU device number
MODE=${2:-compare}              # Test mode: basemap, baseline, compare, train_set
DATASET_TYPE=${3:-test}         # Dataset type: test (00-03) or train (04-15)

# Dataset settings - same as training
REGIONS="hangzhou,shanghai,chongqing,chengdu,xian,shenyang"

# =========================================================================
# Train/Test Split Strategy: Choose one of the following
# =========================================================================
# 
# OLD SPLIT (used by models trained before 2026-01-19):
#   test=00-03 (北部一排), train=04-15
#
# NEW SPLIT - Diagonal (recommended for new models):
#   test=00,05,10,15 (对角线), train=01,02,03,04,06,07,08,09,11,12,13,14
#   这样测试集覆盖所有纬度，避免域偏移
#
# =========================================================================

# 选择划分策略: "old" 或 "diagonal"
# 20260120 新模型使用 diagonal 划分
SPLIT_STRATEGY=${4:-diagonal}  # 默认使用对角线划分（20260120模型）

if [ "$SPLIT_STRATEGY" == "diagonal" ]; then
    # 新对角线划分
    if [ "$DATASET_TYPE" == "train" ]; then
        EVAL_FOLDERS="01,02,03,04,06,07,08,09,11,12,13,14"
        DATASET_DESC="训练集 (对角线划分 - 12个位置) - 见过的卫星图"
    else
        EVAL_FOLDERS="00,05,10,15"
        DATASET_DESC="测试集 (对角线划分 - 4个位置) - 未见过的卫星图"
    fi
else
    # 旧划分（兼容已训练模型）
    if [ "$DATASET_TYPE" == "train" ]; then
        EVAL_FOLDERS="04-15"
        DATASET_DESC="训练集 (旧划分 04-15) - 见过的卫星图"
    else
        EVAL_FOLDERS="00-03"
        DATASET_DESC="测试集 (旧划分 00-03) - 未见过的卫星图"
    fi
fi
BATCH_SIZE=64                   # Evaluation batch size

# Output settings
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Model paths - 20260120 trained models (对角线划分)
# Model 1: With basemap, white_on_black, 3x3, zscore, edge head, aux supervision
# 完整参数配置 (与 train_n20_single_obj.sh 一致):
#   - patch_size=48, pixel_density=56, img_size=288
#   - use_node_basemap=1, basemap_roi_embed=cnn, basemap_roi_k=43
#   - use_global_tokens=1, global_pool_hw=144x144, global_grid=3x3
#   - use_basemap_gate=1, use_edge_head=1, use_edge_bias=0
#   - basemap_scales=1,2, basemap_scales_fuse=concat_linear
MODEL_BASEMAP_DIR="result/20260120_173031_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_ch2_blackW3x3_roadnet_aux_sup1.0_rank0.1_bias_off"
MODEL_BASEMAP_EPOCH=200
MODEL_BASEMAP_CONFIG="basemap"  # 对应 test_model.py 中的完整配置

# Model 2: No basemap (baseline), black_on_white, 1x1
# 完整参数配置:
#   - patch_size=48, pixel_density=28, img_size=144
#   - use_basemap=0, point_style=black_on_white, point_dilation=1x1
#   - use_edge_head=0 (无 edge 辅助头)
MODEL_BASELINE_DIR="result/20260120_165712_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_no_basemap_whiteB1px_roadnet_aux_bias_off"
MODEL_BASELINE_EPOCH=200
MODEL_BASELINE_CONFIG="no_basemap"  # 对应 test_model.py 中的 baseline 配置

# Construct checkpoint paths
CKPT_BASEMAP="${MODEL_BASEMAP_DIR}/checkpoint_motsp-${MODEL_BASEMAP_EPOCH}.pt"
CKPT_BASELINE="${MODEL_BASELINE_DIR}/checkpoint_motsp-${MODEL_BASELINE_EPOCH}.pt"

#=============================================================================
# Verify checkpoints exist
#=============================================================================
cd "$(dirname "$0")"

echo "=============================================="
echo "MOTSP N20 Single Objective - Model Testing"
echo "=============================================="
echo "GPU Device: $GPU"
echo "Test Mode: $MODE"
echo "Dataset Type: $DATASET_TYPE"
echo ""
echo "Dataset Configuration:"
echo "  - description: $DATASET_DESC"
echo "  - regions: $REGIONS"
echo "  - eval_folders: $EVAL_FOLDERS"
echo "  - batch_size: $BATCH_SIZE"
echo ""

# Check basemap model
if [ -f "$CKPT_BASEMAP" ]; then
    echo "Basemap model checkpoint: $CKPT_BASEMAP (FOUND)"
else
    echo "Warning: Basemap model checkpoint NOT FOUND: $CKPT_BASEMAP"
    if [ "$MODE" = "basemap" ] || [ "$MODE" = "compare" ]; then
        echo "Error: Required checkpoint not found"
        exit 1
    fi
fi

# Check baseline model
if [ -f "$CKPT_BASELINE" ]; then
    echo "Baseline model checkpoint: $CKPT_BASELINE (FOUND)"
else
    echo "Warning: Baseline model checkpoint NOT FOUND: $CKPT_BASELINE"
    if [ "$MODE" = "baseline" ] || [ "$MODE" = "compare" ]; then
        echo "Error: Required checkpoint not found"
        exit 1
    fi
fi
echo "=============================================="
echo ""

#=============================================================================
# Run tests based on mode
#=============================================================================

case $MODE in
    basemap)
        echo "Testing Basemap Model..."
        echo "On: $DATASET_DESC"
        echo ""
        python test_model.py \
            --checkpoint "$CKPT_BASEMAP" \
            --config $MODEL_BASEMAP_CONFIG \
            --regions $REGIONS \
            --test_folders $EVAL_FOLDERS \
            --gpu $GPU \
            --batch_size $BATCH_SIZE
        ;;
    
    baseline)
        echo "Testing Baseline Model (no basemap)..."
        echo "On: $DATASET_DESC"
        echo ""
        python test_model.py \
            --checkpoint "$CKPT_BASELINE" \
            --config $MODEL_BASELINE_CONFIG \
            --regions $REGIONS \
            --test_folders $EVAL_FOLDERS \
            --gpu $GPU \
            --batch_size $BATCH_SIZE
        ;;
    
    compare)
        echo "Comparing Both Models..."
        echo "On: $DATASET_DESC"
        echo ""
        # Test basemap model first
        echo "=== Testing Basemap Model ==="
        python test_model.py \
            --checkpoint "$CKPT_BASEMAP" \
            --config $MODEL_BASEMAP_CONFIG \
            --regions $REGIONS \
            --test_folders $EVAL_FOLDERS \
            --gpu $GPU \
            --batch_size $BATCH_SIZE
        
        echo ""
        echo "=== Testing Baseline Model ==="
        # Then test baseline model
        python test_model.py \
            --checkpoint "$CKPT_BASELINE" \
            --config $MODEL_BASELINE_CONFIG \
            --regions $REGIONS \
            --test_folders $EVAL_FOLDERS \
            --gpu $GPU \
            --batch_size $BATCH_SIZE      
        ;;
    
    *)
        echo "Error: Unknown mode '$MODE'"
        echo "Available modes: basemap, baseline, compare"
        echo "Dataset types: test (default, folders 00-03), train (folders 04-15)"
        echo ""
        echo "Usage examples:"
        echo "  ./test_n20_single_obj.sh 0 compare test    # Test on unseen test set"
        echo "  ./test_n20_single_obj.sh 0 compare train   # Test on training set (for validation)"
        exit 1
        ;;
esac

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================="
    echo "Testing completed successfully!"
    echo "=============================================="
else
    echo ""
    echo "=============================================="
    echo "Testing failed with exit code $?"
    echo "=============================================="
    exit 1
fi
