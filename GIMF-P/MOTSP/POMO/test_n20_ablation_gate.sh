#!/bin/bash
##########################################################################################
# Test Script for Gate Ablation Study Models
#
# 测试门控消融实验训练的模型 (20260122)
# - with_gate:    使用门控机制自适应注入 basemap 特征
# - without_gate: 直接相加，不使用门控
#
# 使用对角线划分:
#   - 测试集: 00,05,10,15 (未见过的卫星图)
#   - 训练集: 01,02,03,04,06,07,08,09,11,12,13,14 (见过的卫星图)
#
# Usage:
#   ./test_n20_ablation_gate.sh <experiment> [gpu] [dataset]
#
# Examples:
#   ./test_n20_ablation_gate.sh with_gate 0 test     # 测试集
#   ./test_n20_ablation_gate.sh with_gate 0 train    # 训练集
#   ./test_n20_ablation_gate.sh with_gate 0 both     # 测试集+训练集
#   ./test_n20_ablation_gate.sh without_gate 1       # 测试 without_gate 模型
#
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

# 验证 Python 环境
PYTHON_ENV=$(python -c "import sys; print(sys.executable)" 2>/dev/null)
if [ $? -eq 0 ]; then
    echo "Using Python: $PYTHON_ENV"
else
    echo "Error: Failed to verify Python environment"
    exit 1
fi

#=============================================================================
# Parse Arguments
#=============================================================================
EXPERIMENT=${1:-"with_gate"}
GPU=${2:-0}
DATASET_TYPE=${3:-"both"}  # test, train, or both

#=============================================================================
# Dataset Configuration
#=============================================================================
REGIONS="hangzhou,shanghai,chongqing,chengdu,xian,shenyang"
TEST_FOLDERS="00,05,10,15"                              # 对角线测试集
TRAIN_FOLDERS="01,02,03,04,06,07,08,09,11,12,13,14"     # 对角线训练集
BATCH_SIZE=64

#=============================================================================
# Model Paths (根据消融实验类型设置)
#=============================================================================
case $EXPERIMENT in
    "with_gate")
        # 启用门控的模型 (20260122训练)
        MODEL_DIR="result/20260122_024359_train__tsp_n20_single_obj_72loc_chengdu+chongqing+hangzhou+3more_ch2_blackW3x3_roadnet_aux_rank1.0_bias_off"
        MODEL_EPOCH=200
        MODEL_CONFIG="with_gate"
        EXP_DESC="With Gate (自适应门控注入)"
        ;;
    "without_gate")
        # 禁用门控的模型 (需要填入实际路径)
        MODEL_DIR="result/REPLACE_WITH_ACTUAL_WITHOUT_GATE_MODEL_DIR"
        MODEL_EPOCH=200
        MODEL_CONFIG="without_gate"
        EXP_DESC="Without Gate (直接相加)"
        ;;
    *)
        echo "Error: Unknown experiment '$EXPERIMENT'"
        echo "Available experiments: with_gate, without_gate"
        exit 1
        ;;
esac

CHECKPOINT="${MODEL_DIR}/checkpoint_motsp-${MODEL_EPOCH}.pt"

#=============================================================================
# Verify Checkpoint
#=============================================================================
cd "$(dirname "$0")"

echo ""
echo "=============================================="
echo "Gate Ablation Study - Model Testing"
echo "=============================================="
echo "Experiment: $EXPERIMENT"
echo "Description: $EXP_DESC"
echo "GPU Device: $GPU"
echo "Dataset Type: $DATASET_TYPE"
echo "Model Config: $MODEL_CONFIG"
echo ""

if [ -f "$CHECKPOINT" ]; then
    echo "Checkpoint: $CHECKPOINT (FOUND)"
else
    echo "Error: Checkpoint NOT FOUND: $CHECKPOINT"
    exit 1
fi

echo ""
echo "Dataset Configuration:"
echo "  - Regions: $REGIONS"
echo "  - Test folders (未见过): $TEST_FOLDERS"
echo "  - Train folders (见过): $TRAIN_FOLDERS"
echo "=============================================="
echo ""

#=============================================================================
# Run Tests
#=============================================================================
function test_on_dataset() {
    local folders=$1
    local desc=$2
    
    echo ""
    echo "=============================================="
    echo "Testing on: $desc"
    echo "Folders: $folders"
    echo "=============================================="
    echo ""
    
    python test_model.py \
        --checkpoint "$CHECKPOINT" \
        --config $MODEL_CONFIG \
        --regions $REGIONS \
        --test_folders $folders \
        --gpu $GPU \
        --batch_size $BATCH_SIZE
    
    return $?
}

# 根据 DATASET_TYPE 执行测试
case $DATASET_TYPE in
    "test")
        test_on_dataset "$TEST_FOLDERS" "测试集 (00,05,10,15) - 未见过的卫星图"
        ;;
    "train")
        test_on_dataset "$TRAIN_FOLDERS" "训练集 (01,02,...,14) - 见过的卫星图"
        ;;
    "both")
        echo ""
        echo "=========================================="
        echo "Step 1/2: Testing on UNSEEN test set"
        echo "=========================================="
        test_on_dataset "$TEST_FOLDERS" "测试集 (00,05,10,15) - 未见过的卫星图"
        TEST_EXIT=$?
        
        echo ""
        echo "=========================================="
        echo "Step 2/2: Testing on SEEN training set"
        echo "=========================================="
        test_on_dataset "$TRAIN_FOLDERS" "训练集 (01,02,...,14) - 见过的卫星图"
        TRAIN_EXIT=$?
        
        echo ""
        echo "=============================================="
        echo "Summary: $EXP_DESC"
        echo "=============================================="
        if [ $TEST_EXIT -eq 0 ] && [ $TRAIN_EXIT -eq 0 ]; then
            echo "All tests completed successfully!"
        else
            echo "Some tests failed."
            exit 1
        fi
        ;;
    *)
        echo "Error: Unknown dataset type '$DATASET_TYPE'"
        echo "Available options: test, train, both"
        exit 1
        ;;
esac

# Final status
if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================="
    echo "Testing completed successfully!"
    echo "=============================================="
else
    echo ""
    echo "=============================================="
    echo "Testing failed!"
    echo "=============================================="
    exit 1
fi
