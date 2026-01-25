#!/bin/bash
##########################################################################################
# Test Script for MOTSP N20 Single Objective - BASELINE Model
# 
# 测试 Baseline 模型 (无basemap增强) 的性能
#
# Baseline Configuration:
# - Problem size: 20 nodes
# - NO basemap (纯坐标点图像)
# - Point style: black_on_white + 1x1 (黑点白底，无膨胀)
# - NO edge head / edge bias
# - NO node basemap / global tokens / gate
#
# Usage:
#   ./test_n20_single_obj_baseline.sh           # 运行所有测试
#   ./test_n20_single_obj_baseline.sh 0         # 使用 GPU 0
#   ./test_n20_single_obj_baseline.sh 0 quick   # 快速测试 (仅3个城市)
##########################################################################################

#=============================================================================
# Environment Setup
#=============================================================================
if [ -f "$(conda info --base)/etc/profile.d/conda.sh" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate satdino
    echo "Activated conda environment: satdino"
else
    echo "Warning: conda.sh not found. Trying direct activation..."
    conda activate satdino || {
        echo "Error: Failed to activate satdino environment"
        exit 1
    }
fi

#=============================================================================
# Configuration
#=============================================================================
GPU=${1:-0}
MODE=${2:-full}  # full / quick

# Baseline 模型路径 (20260122 训练，无basemap)
CHECKPOINT="result/20260122_122304_train__tsp_n20_single_obj_90loc_chengdu+chongqing+hangzhou+3more_no_basemap_whiteB1px_roadnet_aux_bias_off/checkpoint_motsp-200.pt"

# 配置名 (对应 test_model_ttft.py 中的 MODEL_CONFIGS['no_basemap'])
CONFIG="no_basemap"

# 测试区域
if [ "$MODE" == "quick" ]; then
    REGIONS="hangzhou,shanghai,chongqing"
else
    REGIONS="hangzhou,shanghai,chongqing,chengdu,xian,shenyang"
fi

# 输出目录
OUTPUT_DIR="test_results_baseline"
mkdir -p $OUTPUT_DIR

echo "=============================================="
echo "MOTSP N20 Baseline Model Testing"
echo "=============================================="
echo "GPU: $GPU"
echo "Mode: $MODE"
echo "Checkpoint: $CHECKPOINT"
echo "Config: $CONFIG"
echo "Regions: $REGIONS"
echo "=============================================="

cd "$(dirname "$0")"

#=============================================================================
# Test 1: Baseline Performance (无适配)
#=============================================================================
echo ""
echo "=============================================="
echo "Test 1: Baseline Performance (无适配)"
echo "=============================================="

python test_model_ttft.py \
    --checkpoint "$CHECKPOINT" \
    --config "$CONFIG" \
    --gpu $GPU \
    --regions $REGIONS \
    --split_mode 20260122 \
    --selection euclidean \
    --adapt_mode none \
    2>&1 | tee "$OUTPUT_DIR/baseline_no_adapt.log"

#=============================================================================
# Test 2: TTFT Fine-tuning (微调测试)
#=============================================================================
echo ""
echo "=============================================="
echo "Test 2: TTFT Fine-tuning (微调测试)"
echo "=============================================="

# 由于 baseline 模型没有 basemap gate / edge head，我们测试 encoder 微调
python test_model_ttft.py \
    --checkpoint "$CHECKPOINT" \
    --config "$CONFIG" \
    --gpu $GPU \
    --regions $REGIONS \
    --split_mode 20260122 \
    --selection euclidean \
    --adapt_mode ft \
    --adapt_steps 100 \
    --adapt_lr 1e-4 \
    --adapt_loss rl \
    --adapt_scope encoder \
    2>&1 | tee "$OUTPUT_DIR/baseline_ft_encoder.log"

#=============================================================================
# Test 3: LoRA Fine-tuning
#=============================================================================
echo ""
echo "=============================================="
echo "Test 3: LoRA Fine-tuning"
echo "=============================================="

python test_model_ttft.py \
    --checkpoint "$CHECKPOINT" \
    --config "$CONFIG" \
    --gpu $GPU \
    --regions $REGIONS \
    --split_mode 20260122 \
    --selection euclidean \
    --adapt_mode lora \
    --adapt_steps 100 \
    --adapt_lr 1e-4 \
    --adapt_loss rl \
    --lora_r 8 \
    --lora_alpha 16 \
    2>&1 | tee "$OUTPUT_DIR/baseline_lora.log"

#=============================================================================
# Summary
#=============================================================================
echo ""
echo "=============================================="
echo "Testing Complete!"
echo "=============================================="
echo "Results saved in: $OUTPUT_DIR/"
echo "  - baseline_no_adapt.log"
echo "  - baseline_ft_encoder.log"
echo "  - baseline_lora.log"
echo ""
echo "Quick Summary:"
echo "--------------"

# 提取关键结果
if [ -f "$OUTPUT_DIR/baseline_no_adapt.log" ]; then
    echo "Baseline (无适配):"
    grep -E "(SEEN Overall|UNSEEN Overall|TOTAL Overall)" "$OUTPUT_DIR/baseline_no_adapt.log" | tail -3
fi

echo ""
if [ -f "$OUTPUT_DIR/baseline_ft_encoder.log" ]; then
    echo "TTFT (encoder, steps=100):"
    grep -E "TTFT Summary" -A 10 "$OUTPUT_DIR/baseline_ft_encoder.log" | head -10
fi

echo ""
if [ -f "$OUTPUT_DIR/baseline_lora.log" ]; then
    echo "LoRA (r=8, steps=100):"
    grep -E "TTFT Summary" -A 10 "$OUTPUT_DIR/baseline_lora.log" | head -10
fi
