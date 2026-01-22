#!/bin/bash
##########################################################################################
# Training Script for MOTSP N20 Single Objective
# 
# Configuration Summary:
# - Problem size: 20 nodes
# - Single objective optimization (roadnet distance)
# - Basemap enabled with zscore normalization
# - Point representation: white_on_black + 3x3 dilation
# - Edge-aware auxiliary: only ranking loss enabled (消融实验最佳配置)
# - Edge bias disabled (不影响路径选择过程)
# - No pretrain stage (直接开始训练)
#
# Available regions:
#   hangzhou (杭州), shanghai (上海), chongqing (重庆), chengdu (成都),
#   lasa (拉萨), xian (西安), shenyang (沈阳), hegang (鹤岗), all
#
# Usage:
#   ./train_n20_single_obj.sh           # Use default GPU 0
#   ./train_n20_single_obj.sh 1         # Use GPU 1
#   ./train_n20_single_obj.sh 0 debug   # Debug mode on GPU 0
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
# Configurable Parameters (修改这里的参数即可)
#=============================================================================

# Basic settings
GPU=${1:-0}                     # GPU device number

# Dataset settings - 选择训练地区
# Available: hangzhou, shanghai, chongqing, chengdu, lasa, xian, shenyang, hegang, all
# Default: 6个城市 (排除拉萨和鹤岗，因为路网结构差异较大)
REGIONS="hangzhou,shanghai,chongqing,chengdu,xian,shenyang"

#=============================================================================
# Train/Test Split Strategy (划分策略)
#=============================================================================
# 策略选择:
#   "fixed"           - 使用固定的 TRAIN_FOLDERS 和 TEST_FOLDERS (对角线等)
#   "random_per_city" - 每个城市独立随机选择1个位置作为测试集 (推荐)
SPLIT_STRATEGY="random_per_city"

# 随机种子 (用于 random_per_city 策略，确保可复现)
# 设为空字符串表示使用系统随机
SPLIT_SEED=""  # 可设为固定数字如 "42" 来复现

if [ "$SPLIT_STRATEGY" == "random_per_city" ]; then
    #-------------------------------------------------------------------------
    # 每城市独立随机划分 (推荐)
    # 优点: 减少固定位置带来的偏置，每个城市的测试位置不同
    #-------------------------------------------------------------------------
    # TRAIN_FOLDERS 和 TEST_FOLDERS 将在 Python 中动态生成
    # 这里只设置占位值，实际划分由 Python 脚本根据 --split_strategy 参数处理
    TRAIN_FOLDERS="00-15"  # 占位，Python 会根据策略重新划分
    TEST_FOLDERS="auto"    # 占位
    
    echo "=============================================="
    echo "Random Per City Split Strategy (每城市独立随机)"
    echo "  Each city will independently select 1 random location for test"
    if [ -n "$SPLIT_SEED" ]; then
        echo "  Split seed: $SPLIT_SEED (reproducible)"
    else
        echo "  Split seed: random (different each run)"
    fi
    echo "=============================================="

elif [ "$SPLIT_STRATEGY" == "fixed" ]; then
    #-------------------------------------------------------------------------
    # 固定划分策略 (对角线)
    # 16个locations按4×4网格排列，对角线选为测试集
    #
    #         Col0    Col1    Col2    Col3
    # Row0:  [00]✓    01      02      03
    # Row1:   04     [05]✓    06      07
    # Row2:   08      09     [10]✓    11
    # Row3:   12      13      14     [15]✓
    #-------------------------------------------------------------------------
    TRAIN_FOLDERS="01,02,03,04,06,07,08,09,11,12,13,14"
    TEST_FOLDERS="00,05,10,15"
    
    echo "=============================================="
    echo "Fixed Split Strategy (固定对角线划分)"
    echo "  Train folders: $TRAIN_FOLDERS"
    echo "  Test folders: $TEST_FOLDERS"
    echo "=============================================="

else
    echo "Error: Unknown SPLIT_STRATEGY: $SPLIT_STRATEGY"
    echo "Available options: random_per_city, fixed"
    exit 1
fi
# Training settings
EPOCHS=200                      # Number of training epochs
BATCH_SIZE=64                   # Training batch size
LEARNING_RATE=1e-4              # Learning rate
RANDOM_SEED=1234                # Random seed for reproducibility
VALIDATION_INTERVAL=10          # Validate every N epochs (0 to disable)

# Environment settings
USE_BASEMAP=1                   # Use basemap as additional channel (1=True, 0=False)
POINT_STYLE="white_on_black"    # Point representation: "white_on_black" or "black_on_white"
POINT_DILATION="3x3"            # Point dilation: "3x3" or "1x1"
BASEMAP_NORMALIZE="zscore"      # Basemap normalization: "none" or "zscore"
BASEMAP_NORM_CLIP=3.0           # Clip value after zscore (0 to disable)
USE_DISTANCE_MATRIX=1           # Use roadnet distance matrix (1=True, 0=False)
MULTIMODAL_AUGMENT=0            # Multimodal augmentation: synchronized random transforms on coords+basemap (0=off, 1=on)

# Model settings
PATCH_SIZE=48                   # Patch size for image tokenization (larger=coarser)
PIXEL_DENSITY=56                # Pixel density for image tokenization (larger=coarser)
USE_EDGE_HEAD=1                 # Enable edge prediction head (1=True, 0=False)
USE_EDGE_BIAS=0                 # Enable edge bias in decoder (0=不影响路径选择)

# Auxiliary loss settings
EDGE_PRETRAIN_ENABLE=0          # Enable pretrain stage (0=无预训练)
EDGE_PRETRAIN_EPOCHS=5          # Pretrain epochs (only used if EDGE_PRETRAIN_ENABLE=1)
EDGE_SUP_ENABLE=0               # Disable edge supervised loss (消融实验显示禁用更好)
EDGE_SUP_WEIGHT=1.0             # Edge supervised loss weight
EDGE_RANK_ENABLE=1              # Enable edge ranking loss
EDGE_RANK_WEIGHT=1.0            # Edge ranking loss weight (消融实验显示较高权重更好)

#-----------------------------------------------------------------------------
# Node Basemap (方案A) - 为每个节点提取ROI特征
# 注：最佳模型使用 cnn (消融实验验证)
#-----------------------------------------------------------------------------
USE_NODE_BASEMAP=1              # Enable node basemap ROI features (1=True, 0=False)
BASEMAP_ROI_EMBED="cnn"         # ROI embedding: "flat" (flatten+MLP) or "cnn" (conv layers) - 最佳模型用cnn
BASEMAP_ROI_K=43                # ROI size in pixels (e.g., 43x43 pixels around each node)
BASEMAP_ROI_DS=16               # Downsample factor for flat mode (reduces computation)
BASEMAP_SCALES="1,2"            # Multi-scale factors, comma-separated (e.g., "1,2,4")
BASEMAP_SCALES_FUSE="concat_linear"  # Fusion: "concat_linear", "sum", or "mean"
BASEMAP_ROI_CNN_POOL_SIZE=4     # AdaptiveAvgPool size for local CNN (if using cnn mode)
BASEMAP_NODE_HIDDEN_DIM=128     # Hidden dimension for node basemap MLP

#-----------------------------------------------------------------------------
# Global Tokens (方案B) - 添加全局上下文token
# 注：最佳模型使用 144x144 + 3x3 grid = 9 tokens + cnn embedding
#-----------------------------------------------------------------------------
USE_GLOBAL_TOKENS=1             # Enable global context tokens (1=True, 0=False)
GLOBAL_POOL_HW="144,144"        # Pool basemap to this size (H,W) before grid split - 最佳模型配置
GLOBAL_GRID="3,3"               # Grid size for global tokens (e.g., "3,3" = 9 tokens) - 最佳模型配置
GLOBAL_PATCH_DS=16              # Downsample factor for global patches (for flat mode)
GLOBAL_POOL="mean_max"          # Pooling method: "mean", "max", or "mean_max"
GLOBAL_ROI_EMBED="cnn"          # Global embedding: "flat", "cnn", or "stats" - 与local保持一致用cnn
GLOBAL_ROI_CNN_POOL_SIZE=4      # AdaptiveAvgPool size for global CNN encoder

#-----------------------------------------------------------------------------
# Basemap Gate (门控机制)
#-----------------------------------------------------------------------------
USE_BASEMAP_GATE=1              # Enable gate mechanism for basemap injection (1=True, 0=False)

#-----------------------------------------------------------------------------
# Common basemap parameters
#-----------------------------------------------------------------------------
BASEMAP_CHANNEL_START=1         # Channel index where basemap starts (C0=points)
BASEMAP_DROPOUT_P=0.0           # Dropout probability for basemap features (0.0-1.0)
BASEMAP_SMOOTH_KERNEL=3         # Smoothing kernel for local ROI (0 to disable, 3 or 5 recommended)
GLOBAL_SMOOTH_KERNEL=3          # Smoothing kernel for global tokens (与local ROI保持一致)

#=============================================================================
# Debug mode check
#=============================================================================
DEBUG_FLAG=""
if [ "$2" == "debug" ]; then
    DEBUG_FLAG="--debug"
    echo "=============================================="
    echo "Running in DEBUG mode"
    echo "=============================================="
fi

#=============================================================================
# Display configuration
#=============================================================================
echo "=============================================="
echo "MOTSP N20 Single Objective Training"
echo "=============================================="
echo "GPU Device: $GPU"
echo ""
echo "Dataset Configuration:"
echo "  - regions: $REGIONS"
echo "  - train_folders: $TRAIN_FOLDERS"
echo "  - test_folders: $TEST_FOLDERS"
echo ""
echo "Environment Configuration:"
echo "  - problem_size: 20"
echo "  - pomo_size: 20"
echo "  - num_objectives: 1"
echo "  - use_basemap: $USE_BASEMAP"
echo "  - point_style: $POINT_STYLE"
echo "  - point_dilation: $POINT_DILATION"
echo "  - basemap_normalize: $BASEMAP_NORMALIZE"
echo "  - basemap_norm_clip: $BASEMAP_NORM_CLIP"
echo "  - use_distance_matrix: $USE_DISTANCE_MATRIX"
echo "  - multimodal_augment: $MULTIMODAL_AUGMENT"
echo ""
echo "Model Configuration:"
echo "  - embedding_dim: 128"
echo "  - encoder_layer_num: 6"
echo "  - in_channels: $([ $USE_BASEMAP -eq 1 ] && echo '2' || echo '1')"
echo "  - patch_size: $PATCH_SIZE"
echo "  - pixel_density: $PIXEL_DENSITY"
echo "  - use_edge_head: $USE_EDGE_HEAD"
echo "  - use_edge_bias: $USE_EDGE_BIAS"
echo ""
echo "Training Configuration:"
echo "  - epochs: $EPOCHS"
echo "  - train_batch_size: $BATCH_SIZE"
echo "  - learning_rate: $LEARNING_RATE"
echo "  - random_seed: $RANDOM_SEED"
echo "  - validation_interval: $VALIDATION_INTERVAL"
echo ""
echo "Edge-aware Auxiliary Losses:"
echo "  - edge_pretrain: enable=$EDGE_PRETRAIN_ENABLE, epochs=$EDGE_PRETRAIN_EPOCHS"
echo "  - edge_supervised: enable=$EDGE_SUP_ENABLE, weight=$EDGE_SUP_WEIGHT"
echo "  - edge_ranking: enable=$EDGE_RANK_ENABLE, weight=$EDGE_RANK_WEIGHT"
echo ""
echo "Node Basemap (方案A) - Local ROI:"
echo "  - use_node_basemap: $USE_NODE_BASEMAP"
echo "  - basemap_roi_embed: $BASEMAP_ROI_EMBED"
echo "  - basemap_roi_k: $BASEMAP_ROI_K"
echo "  - basemap_roi_ds: $BASEMAP_ROI_DS"
echo "  - basemap_scales: $BASEMAP_SCALES"
echo "  - basemap_scales_fuse: $BASEMAP_SCALES_FUSE"
echo "  - basemap_roi_cnn_pool_size: $BASEMAP_ROI_CNN_POOL_SIZE"
echo "  - basemap_node_hidden_dim: $BASEMAP_NODE_HIDDEN_DIM"
echo ""
echo "Global Tokens (方案B):"
echo "  - use_global_tokens: $USE_GLOBAL_TOKENS"
echo "  - global_pool_hw: $GLOBAL_POOL_HW"
echo "  - global_grid: $GLOBAL_GRID"
echo "  - global_patch_ds: $GLOBAL_PATCH_DS"
echo "  - global_pool: $GLOBAL_POOL"
echo "  - global_roi_embed: $GLOBAL_ROI_EMBED"
echo "  - global_roi_cnn_pool_size: $GLOBAL_ROI_CNN_POOL_SIZE"
echo ""
echo "Common Basemap Parameters:"
echo "  - basemap_channel_start: $BASEMAP_CHANNEL_START"
echo "  - basemap_dropout_p: $BASEMAP_DROPOUT_P"
echo "  - basemap_smooth_kernel: $BASEMAP_SMOOTH_KERNEL (for local ROI)"
echo "  - global_smooth_kernel: $GLOBAL_SMOOTH_KERNEL (for global tokens)"
echo "=============================================="
echo ""

#=============================================================================
# Run training
#=============================================================================
cd "$(dirname "$0")"

echo "Starting training..."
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
    --multimodal_augment $MULTIMODAL_AUGMENT \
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
    --global_smooth_kernel $GLOBAL_SMOOTH_KERNEL \
    $DEBUG_FLAG"

echo "Command: $CMD"
echo ""

eval $CMD

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================="
    echo "Training completed successfully!"
    echo "=============================================="
else
    echo ""
    echo "=============================================="
    echo "Training failed with exit code $?"
    echo "=============================================="
    exit 1
fi
