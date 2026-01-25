#!/bin/bash
##########################################################################################
# SEEN vs UNSEEN Comparison Test Script
# 
# 比较 Baseline 和 Our Method 在 SEEN (训练集) 和 UNSEEN (测试集) 位置上的性能
#
# 20260123 模型训练时的划分 (random_per_city策略, seed=42):
#   杭州: test=[03], train=[0,1,2,4,5,6,7,8,9,10,11,12,13,14,15]
#   上海: test=[00], train=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
#   重庆: test=[08], train=[0,1,2,3,4,5,6,7,9,10,11,12,13,14,15]
#   成都: test=[07], train=[0,1,2,3,4,5,6,8,9,10,11,12,13,14,15]
#   西安: test=[07], train=[0,1,2,3,4,5,6,8,9,10,11,12,13,14,15]
#   沈阳: test=[04], train=[0,1,2,3,5,6,7,8,9,10,11,12,13,14,15]
#
# 模型配置:
#   - Basemap scales: (2, 4)
#   - Edge pretrain: 50 epochs
#   - Edge ranking loss weight: 10.0
#   - ROI inject each layer: enabled
#
# Usage:
#   ./test_seen_unseen_comparison.sh           # 使用默认GPU 0
#   ./test_seen_unseen_comparison.sh 1         # 使用GPU 1
##########################################################################################

#=============================================================================
# Environment Setup
#=============================================================================
if [ -f "$(conda info --base)/etc/profile.d/conda.sh" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate torch_cuda
    echo "Activated conda environment: torch_cuda"
else
    echo "Warning: conda.sh not found. Trying direct activation..."
    conda activate torch_cuda || {
        echo "Error: Failed to activate torch_cuda environment"
        exit 1
    }
fi

#=============================================================================
# Configurable Parameters
#=============================================================================
GPU=${1:-0}

# 模型路径 - 20260123 训练的模型
# 注意: checkpoint 文件会在训练完成后生成，命名格式为 checkpoint_motsp-{epoch}.pt
MODEL_DIR="result/20260123_174641_train__tsp_n20_single_obj_90loc_chengdu+chongqing+hangzhou+3more_ch2_blackW3x3_roadnet_aux_pretrain50ep_rank10.0_bias_off"
OURS_CHECKPOINT="${MODEL_DIR}/checkpoint_motsp-200.pt"

# Baseline checkpoint (无 basemap 模型)
# 需要确保有一个对应的 baseline 模型，使用相同的数据划分 (seed=42)
# 如果没有，可以先只测试 Our Method
BASELINE_CHECKPOINT="result/20260122_122304_train__tsp_n20_single_obj_90loc_chengdu+chongqing+hangzhou+3more_no_basemap_whiteB1px_roadnet_aux_bias_off/checkpoint_motsp-200.pt"

# 测试区域
REGIONS="hangzhou,shanghai,chongqing,chengdu,xian,shenyang"

# 输出目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="seen_unseen_comparison_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"

cd "$(dirname "$0")"

echo "=============================================="
echo "SEEN vs UNSEEN Comparison Test"
echo "=============================================="
echo "GPU: $GPU"
echo "Regions: $REGIONS"
echo "Output: $OUTPUT_DIR"
echo ""
echo "Model Configuration (20260123):"
echo "  - Basemap scales: (2, 4)"
echo "  - Edge pretrain: 50 epochs"
echo "  - Edge ranking loss weight: 10.0"
echo "  - ROI inject each layer: enabled"
echo ""
echo "Test Split (20260123 random_per_city, seed=42):"
echo "  杭州 UNSEEN: 03"
echo "  上海 UNSEEN: 00"
echo "  重庆 UNSEEN: 08"
echo "  成都 UNSEEN: 07"
echo "  西安 UNSEEN: 07"
echo "  沈阳 UNSEEN: 04"
echo "=============================================="
echo ""

# 检查 Our Method checkpoint 是否存在
if [ ! -f "$OURS_CHECKPOINT" ]; then
    echo "Warning: Our checkpoint not found: $OURS_CHECKPOINT"
    echo "Training might still be in progress. Checking for intermediate checkpoints..."
    
    # 查找最新的 checkpoint
    LATEST_CKPT=$(ls -t "${MODEL_DIR}"/checkpoint_motsp-*.pt 2>/dev/null | head -1)
    if [ -n "$LATEST_CKPT" ]; then
        echo "Found intermediate checkpoint: $LATEST_CKPT"
        OURS_CHECKPOINT="$LATEST_CKPT"
    else
        echo "No checkpoint found in ${MODEL_DIR}"
        echo "Please wait for training to complete or check the model directory."
        exit 1
    fi
fi

# 检查 Baseline checkpoint 是否存在
HAS_BASELINE=1
if [ ! -f "$BASELINE_CHECKPOINT" ]; then
    echo "Warning: Baseline checkpoint not found: $BASELINE_CHECKPOINT"
    echo "Will only test Our Method."
    HAS_BASELINE=0
fi

echo ""
echo "Using checkpoints:"
echo "  Our Method: $OURS_CHECKPOINT"
if [ $HAS_BASELINE -eq 1 ]; then
    echo "  Baseline: $BASELINE_CHECKPOINT"
fi
echo ""

#=============================================================================
# Test 1: BASELINE MODEL (No Basemap) - Optional
#=============================================================================
if [ $HAS_BASELINE -eq 1 ]; then
    echo ""
    echo "############################################################"
    echo "# BASELINE MODEL (No Basemap)"
    echo "############################################################"

    echo ""
    echo ">>> Baseline - Testing on ALL locations with SEEN/UNSEEN split"
    python test_model.py \
        --checkpoint "$BASELINE_CHECKPOINT" \
        --config no_basemap \
        --gpu $GPU \
        --regions $REGIONS \
        --split_mode 20260123 \
        --selection euclidean \
        2>&1 | tee "$OUTPUT_DIR/baseline_all.log"
fi

#=============================================================================
# Test 2: OUR METHOD (Scale(2,4) + Pretrain50 + Rank10)
#=============================================================================
echo ""
echo "############################################################"
echo "# OUR METHOD (Scale(2,4) + Pretrain50 + Rank10)"
echo "############################################################"

echo ""
echo ">>> Ours - Testing on ALL locations with SEEN/UNSEEN split"
python test_model.py \
    --checkpoint "$OURS_CHECKPOINT" \
    --config scale24_pretrain50 \
    --gpu $GPU \
    --regions $REGIONS \
    --split_mode 20260123 \
    --selection euclidean \
    2>&1 | tee "$OUTPUT_DIR/ours_all.log"

#=============================================================================
# Summary
#=============================================================================
echo ""
echo "=============================================="
echo "All tests completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "=============================================="
echo ""

# 提取结果摘要
echo "######################################################################"
echo "#                       RESULTS SUMMARY                              #"
echo "######################################################################"
echo ""

if [ $HAS_BASELINE -eq 1 ]; then
    echo "=== BASELINE (No Basemap) ==="
    echo ""
    echo "SEEN Locations (训练时见过的卫星图):"
    grep -A 20 "SEEN LOCATIONS" "$OUTPUT_DIR/baseline_all.log" 2>/dev/null | head -25
    echo ""
    echo "UNSEEN Locations (训练时未见过的卫星图):"
    grep -A 15 "UNSEEN LOCATIONS" "$OUTPUT_DIR/baseline_all.log" 2>/dev/null | head -18
    echo ""
    echo "TOTAL:"
    grep "TOTAL Overall" "$OUTPUT_DIR/baseline_all.log" 2>/dev/null

    echo ""
    echo "================================================================"
    echo ""
fi

echo "=== OUR METHOD (Scale(2,4) + Pretrain50 + Rank10) ==="
echo ""
echo "SEEN Locations (训练时见过的卫星图):"
grep -A 20 "SEEN LOCATIONS" "$OUTPUT_DIR/ours_all.log" 2>/dev/null | head -25
echo ""
echo "UNSEEN Locations (训练时未见过的卫星图):"
grep -A 15 "UNSEEN LOCATIONS" "$OUTPUT_DIR/ours_all.log" 2>/dev/null | head -18
echo ""
echo "TOTAL:"
grep "TOTAL Overall" "$OUTPUT_DIR/ours_all.log" 2>/dev/null

echo ""
echo "######################################################################"
echo "#                     COMPARISON TABLE                               #"
echo "######################################################################"
echo ""

# 提取关键数字进行对比
if [ $HAS_BASELINE -eq 1 ]; then
    BASELINE_SEEN=$(grep "SEEN Overall" "$OUTPUT_DIR/baseline_all.log" 2>/dev/null | head -1 | grep -oP '\d+\.\d+%' | head -1)
    BASELINE_UNSEEN=$(grep "UNSEEN Overall" "$OUTPUT_DIR/baseline_all.log" 2>/dev/null | head -1 | grep -oP '\d+\.\d+%' | head -1)
    BASELINE_TOTAL=$(grep "TOTAL Overall" "$OUTPUT_DIR/baseline_all.log" 2>/dev/null | head -1 | grep -oP '\d+\.\d+%' | head -1)
else
    BASELINE_SEEN="N/A"
    BASELINE_UNSEEN="N/A"
    BASELINE_TOTAL="N/A"
fi

OURS_SEEN=$(grep "SEEN Overall" "$OUTPUT_DIR/ours_all.log" 2>/dev/null | head -1 | grep -oP '\d+\.\d+%' | head -1)
OURS_UNSEEN=$(grep "UNSEEN Overall" "$OUTPUT_DIR/ours_all.log" 2>/dev/null | head -1 | grep -oP '\d+\.\d+%' | head -1)
OURS_TOTAL=$(grep "TOTAL Overall" "$OUTPUT_DIR/ours_all.log" 2>/dev/null | head -1 | grep -oP '\d+\.\d+%' | head -1)

echo "┌──────────────────────┬────────────────┬────────────────┐"
echo "│      Location        │   Baseline     │   Our Method   │"
echo "├──────────────────────┼────────────────┼────────────────┤"
printf "│ SEEN (训练集)        │ %14s │ %14s │\n" "$BASELINE_SEEN" "$OURS_SEEN"
printf "│ UNSEEN (测试集)      │ %14s │ %14s │\n" "$BASELINE_UNSEEN" "$OURS_UNSEEN"
printf "│ TOTAL                │ %14s │ %14s │\n" "$BASELINE_TOTAL" "$OURS_TOTAL"
echo "└──────────────────────┴────────────────┴────────────────┘"
echo ""
echo "Note: Lower Gap% is better (closer to optimal solution)"
echo "========================================================================"
