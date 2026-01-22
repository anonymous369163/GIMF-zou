#!/bin/bash
##########################################################################################
# Ablation Study Script for Basemap Gate Mechanism
#
# 消融实验：验证节点 basemap 特征注入的门控机制是否有效
# - with_gate:    使用学习的门控来自适应控制注入比例 (gate * bm_node)
# - without_gate: 直接相加，不使用门控 (+ bm_node)
#
# 门控机制说明:
#   gate = sigmoid(MLP([node_emb, bm_node]))  # 每个节点学习一个 0-1 的权重
#   output = node_emb + gate * bm_node        # 自适应注入
#
# 实验组设计:
#   A. with_gate:    启用门控 (use_basemap_gate=1, 当前默认)
#   B. without_gate: 禁用门控 (use_basemap_gate=0, 直接相加)
#
# Usage:
#   ./train_n20_ablation_gate.sh <experiment> [gpu]
#
# Examples:
#   ./train_n20_ablation_gate.sh with_gate 0     # 启用门控，GPU 0
#   ./train_n20_ablation_gate.sh without_gate 1  # 禁用门控，GPU 1
#   ./train_n20_ablation_gate.sh all             # 顺序跑所有实验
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

#=============================================================================
# Parse Arguments
#=============================================================================
EXPERIMENT=${1:-"help"}
GPU=${2:-0}

#=============================================================================
# Fixed Configuration (与最佳模型保持一致)
#=============================================================================

# Dataset settings
REGIONS="hangzhou,shanghai,chongqing,chengdu,xian,shenyang"

#=============================================================================
# Train/Test Split Strategy (划分策略)
#=============================================================================
# 策略选择:
#   "fixed"           - 使用固定的 TRAIN_FOLDERS 和 TEST_FOLDERS
#   "random_per_city" - 每个城市独立随机选择1个位置作为测试集 (推荐)
SPLIT_STRATEGY="random_per_city"

# 随机种子 (用于 random_per_city 策略，确保可复现)
SPLIT_SEED=""  # 留空表示随机，设为数字如 "42" 可复现

if [ "$SPLIT_STRATEGY" == "random_per_city" ]; then
    TRAIN_FOLDERS="00-15"  # 占位，Python 会重新划分
    TEST_FOLDERS="auto"
    echo "Split Strategy: random_per_city (each city picks 1 random test location)"
elif [ "$SPLIT_STRATEGY" == "fixed" ]; then
    TRAIN_FOLDERS="01,02,03,04,06,07,08,09,11,12,13,14"
    TEST_FOLDERS="00,05,10,15"
    echo "Split Strategy: fixed (diagonal)"
fi

# Training settings
EPOCHS=200
BATCH_SIZE=64
LEARNING_RATE=1e-4
RANDOM_SEED=1234
VALIDATION_INTERVAL=10

# Environment settings
USE_BASEMAP=1
POINT_STYLE="white_on_black"
POINT_DILATION="3x3"
BASEMAP_NORMALIZE="zscore"
BASEMAP_NORM_CLIP=3.0
USE_DISTANCE_MATRIX=1

# Model settings
PATCH_SIZE=48
PIXEL_DENSITY=56
USE_EDGE_HEAD=1
USE_EDGE_BIAS=0

# Node Basemap (方案A) - 最佳模型配置
USE_NODE_BASEMAP=1
BASEMAP_ROI_EMBED="cnn"
BASEMAP_ROI_K=43
BASEMAP_ROI_DS=16
BASEMAP_SCALES="1,2"
BASEMAP_SCALES_FUSE="concat_linear"
BASEMAP_ROI_CNN_POOL_SIZE=4
BASEMAP_NODE_HIDDEN_DIM=128

# Global Tokens (方案B) - 最佳模型配置
USE_GLOBAL_TOKENS=1
GLOBAL_POOL_HW="144,144"
GLOBAL_GRID="3,3"
GLOBAL_PATCH_DS=16
GLOBAL_POOL="mean_max"
GLOBAL_ROI_EMBED="cnn"
GLOBAL_ROI_CNN_POOL_SIZE=4

# Common basemap parameters
BASEMAP_CHANNEL_START=1
BASEMAP_DROPOUT_P=0.0
BASEMAP_SMOOTH_KERNEL=3
GLOBAL_SMOOTH_KERNEL=3

# Pretrain settings (固定关闭)
EDGE_PRETRAIN_ENABLE=0
EDGE_PRETRAIN_EPOCHS=5

# Auxiliary loss (根据消融实验结果，only_rank 效果最好)
EDGE_SUP_ENABLE=0               # 禁用距离比例预测
EDGE_SUP_WEIGHT=1.0
EDGE_RANK_ENABLE=1              # 仅启用对比学习
EDGE_RANK_WEIGHT=1.0      # origin: 0.1

#=============================================================================
# Experiment Configuration (消融实验变量)
#=============================================================================

function set_experiment_config() {
    case $1 in
        "with_gate")
            # 实验A: 启用门控（当前默认配置）
            USE_BASEMAP_GATE=1
            EXP_DESC="With Gate (Adaptive Injection)"
            ;;
        "without_gate")
            # 实验B: 禁用门控（直接相加）
            USE_BASEMAP_GATE=0
            EXP_DESC="Without Gate (Direct Addition)"
            ;;
        *)
            echo "Invalid experiment: $1"
            return 1
            ;;
    esac
    return 0
}

#=============================================================================
# Help Message
#=============================================================================
function show_help() {
    echo ""
    echo "=============================================="
    echo "Ablation Study: Basemap Gate Mechanism"
    echo "=============================================="
    echo ""
    echo "Usage: ./train_n20_ablation_gate.sh <experiment> [gpu]"
    echo ""
    echo "Available experiments:"
    echo "  with_gate    - 启用门控 (use_basemap_gate=1, 自适应注入)"
    echo "  without_gate - 禁用门控 (use_basemap_gate=0, 直接相加)"
    echo "  all          - 顺序运行所有实验"
    echo ""
    echo "Examples:"
    echo "  ./train_n20_ablation_gate.sh with_gate 0     # GPU 0"
    echo "  ./train_n20_ablation_gate.sh without_gate 1  # GPU 1"
    echo "  ./train_n20_ablation_gate.sh all             # 所有实验"
    echo ""
    echo "Gate Mechanism Explanation:"
    echo "  - With Gate (default):"
    echo "      gate = sigmoid(MLP([node_emb, bm_node]))  # 学习每个节点的注入权重"
    echo "      output = node_emb + gate * bm_node        # 自适应注入 basemap 特征"
    echo ""
    echo "  - Without Gate:"
    echo "      output = node_emb + bm_node               # 直接相加，全部注入"
    echo ""
}

#=============================================================================
# Run Single Experiment
#=============================================================================
function run_experiment() {
    local exp_name=$1
    
    if ! set_experiment_config "$exp_name"; then
        return 1
    fi
    
    echo ""
    echo "=============================================="
    echo "Ablation Experiment: $exp_name"
    echo "Description: $EXP_DESC"
    echo "=============================================="
    echo ""
    echo "Gate Configuration:"
    echo "  - use_basemap_gate: $USE_BASEMAP_GATE"
    echo "  - GPU: $GPU"
    echo ""
    
    cd "$(dirname "$0")"
    
    # Build split arguments
    SPLIT_ARGS="--split_strategy $SPLIT_STRATEGY"
    if [ -n "$SPLIT_SEED" ]; then
        SPLIT_ARGS="$SPLIT_ARGS --split_seed $SPLIT_SEED"
    fi
    
    CMD="python train_motsp_n20_single_obj.py \
        --gpu $GPU \
        --regions $REGIONS \
        --train_folders $TRAIN_FOLDERS \
        --test_folders $TEST_FOLDERS \
        $SPLIT_ARGS \
        --epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --lr $LEARNING_RATE \
        --seed $RANDOM_SEED \
        --validation_interval $VALIDATION_INTERVAL \
        --use_basemap $USE_BASEMAP \
        --point_style $POINT_STYLE \
        --point_dilation $POINT_DILATION \
        --basemap_normalize $BASEMAP_NORMALIZE \
        --basemap_norm_clip $BASEMAP_NORM_CLIP \
        --use_distance_matrix $USE_DISTANCE_MATRIX \
        --patch_size $PATCH_SIZE \
        --pixel_density $PIXEL_DENSITY \
        --use_edge_head $USE_EDGE_HEAD \
        --use_edge_bias $USE_EDGE_BIAS \
        --edge_pretrain_enable $EDGE_PRETRAIN_ENABLE \
        --edge_pretrain_epochs $EDGE_PRETRAIN_EPOCHS \
        --edge_sup_enable $EDGE_SUP_ENABLE \
        --edge_sup_weight $EDGE_SUP_WEIGHT \
        --edge_rank_enable $EDGE_RANK_ENABLE \
        --edge_rank_weight $EDGE_RANK_WEIGHT \
        --use_node_basemap $USE_NODE_BASEMAP \
        --basemap_roi_embed $BASEMAP_ROI_EMBED \
        --basemap_roi_k $BASEMAP_ROI_K \
        --basemap_roi_ds $BASEMAP_ROI_DS \
        --basemap_scales $BASEMAP_SCALES \
        --basemap_scales_fuse $BASEMAP_SCALES_FUSE \
        --basemap_roi_cnn_pool_size $BASEMAP_ROI_CNN_POOL_SIZE \
        --basemap_node_hidden_dim $BASEMAP_NODE_HIDDEN_DIM \
        --use_basemap_gate $USE_BASEMAP_GATE \
        --use_global_tokens $USE_GLOBAL_TOKENS \
        --global_pool_hw $GLOBAL_POOL_HW \
        --global_grid $GLOBAL_GRID \
        --global_patch_ds $GLOBAL_PATCH_DS \
        --global_pool $GLOBAL_POOL \
        --global_roi_embed $GLOBAL_ROI_EMBED \
        --global_roi_cnn_pool_size $GLOBAL_ROI_CNN_POOL_SIZE \
        --basemap_channel_start $BASEMAP_CHANNEL_START \
        --basemap_dropout_p $BASEMAP_DROPOUT_P \
        --basemap_smooth_kernel $BASEMAP_SMOOTH_KERNEL \
        --global_smooth_kernel $GLOBAL_SMOOTH_KERNEL"

    echo "Command: $CMD"
    echo ""
    
    eval $CMD
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "=============================================="
        echo "Experiment '$exp_name' completed successfully!"
        echo "=============================================="
        return 0
    else
        echo ""
        echo "=============================================="
        echo "Experiment '$exp_name' FAILED with exit code $?"
        echo "=============================================="
        return 1
    fi
}

#=============================================================================
# Main Entry Point
#=============================================================================

case $EXPERIMENT in
    "help"|"-h"|"--help")
        show_help
        exit 0
        ;;
    "all")
        echo ""
        echo "=============================================="
        echo "Running ALL gate ablation experiments"
        echo "=============================================="
        echo ""
        
        EXPERIMENTS=("with_gate" "without_gate")
        FAILED=()
        
        for exp in "${EXPERIMENTS[@]}"; do
            if run_experiment "$exp"; then
                echo "✓ $exp completed"
            else
                echo "✗ $exp FAILED"
                FAILED+=("$exp")
            fi
            echo ""
        done
        
        echo ""
        echo "=============================================="
        echo "Gate Ablation Study Summary"
        echo "=============================================="
        if [ ${#FAILED[@]} -eq 0 ]; then
            echo "All experiments completed successfully!"
        else
            echo "Failed experiments: ${FAILED[*]}"
            exit 1
        fi
        ;;
    "with_gate"|"without_gate")
        run_experiment "$EXPERIMENT"
        ;;
    *)
        echo "Unknown experiment: $EXPERIMENT"
        show_help
        exit 1
        ;;
esac
