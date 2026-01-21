#!/bin/bash
##########################################################################################
# Training Script for MOTSP N20 Single Objective
# 
# Configuration Summary:
# - Problem size: 20 nodes
# - Single objective optimization (roadnet distance)
# - Basemap enabled with zscore normalization
# - Point representation: white_on_black + 3x3 dilation
# - Edge-aware auxiliary losses enabled (supervision + ranking)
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

# Train/Test Split Strategy: Diagonal (对角线划分)
# 16个locations按4×4网格排列，对角线选为测试集，确保测试集覆盖所有纬度
#
#         Col0    Col1    Col2    Col3
# Row0:  [00]✓    01      02      03
# Row1:   04     [05]✓    06      07
# Row2:   08      09     [10]✓    11
# Row3:   12      13      14     [15]✓
#
# 旧划分 (有问题): test=00-03 (全在最北边), train=04-15
# 新划分 (推荐):   test=00,05,10,15 (对角线), train=01-04,06-09,11-14
# TRAIN_FOLDERS="04,05,06,07,08,09,10,11,12,13,14,15"  # 12 locations (南部) 旧划分
# TEST_FOLDERS="00,01,02,03"                           # 4 locations (北部)
TRAIN_FOLDERS="01,02,03,04,06,07,08,09,11,12,13,14"  # 
TEST_FOLDERS="00,05,10,15"                           #  新划分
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

# Model settings
PATCH_SIZE=48                   # Patch size for image tokenization (larger=coarser)
PIXEL_DENSITY=56                # Pixel density for image tokenization (larger=coarser)
USE_EDGE_HEAD=1                 # Enable edge prediction head (1=True, 0=False)
USE_EDGE_BIAS=0                 # Enable edge bias in decoder (0=不影响路径选择)

# Auxiliary loss settings
EDGE_PRETRAIN_ENABLE=0          # Enable pretrain stage (0=无预训练)
EDGE_PRETRAIN_EPOCHS=5          # Pretrain epochs (only used if EDGE_PRETRAIN_ENABLE=1)
EDGE_SUP_ENABLE=1               # Enable edge supervised loss
EDGE_SUP_WEIGHT=1.0             # Edge supervised loss weight
EDGE_RANK_ENABLE=1              # Enable edge ranking loss
EDGE_RANK_WEIGHT=0.1            # Edge ranking loss weight

#-----------------------------------------------------------------------------
# Node Basemap (方案A) - 为每个节点提取ROI特征
#-----------------------------------------------------------------------------
USE_NODE_BASEMAP=1              # Enable node basemap ROI features (1=True, 0=False)
BASEMAP_ROI_EMBED="flat"     # ROI embedding: "flat" (flatten+MLP) or "cnn" (conv layers)
BASEMAP_ROI_K=43                # ROI size in pixels (e.g., 43x43 pixels around each node)
BASEMAP_ROI_DS=16               # Downsample factor for flat mode (reduces computation)
BASEMAP_SCALES="1,2"            # Multi-scale factors, comma-separated (e.g., "1,2,4")
BASEMAP_SCALES_FUSE="concat_linear"  # Fusion: "concat_linear", "sum", or "mean"

#-----------------------------------------------------------------------------
# Global Tokens (方案B) - 添加全局上下文token
#-----------------------------------------------------------------------------
USE_GLOBAL_TOKENS=1             # Enable global context tokens (1=True, 0=False)
GLOBAL_POOL_HW="144,144"        # Pool basemap to this size (H,W) before grid split
GLOBAL_GRID="3,3"               # Grid size for global tokens (e.g., "3,3" = 9 tokens)
GLOBAL_PATCH_DS=16              # Downsample factor for global patches
GLOBAL_POOL="mean_max"          # Pooling method: "mean", "max", or "mean_max"

#-----------------------------------------------------------------------------
# Common basemap parameters
#-----------------------------------------------------------------------------
BASEMAP_CHANNEL_START=1         # Channel index where basemap starts (C0=points)
BASEMAP_DROPOUT_P=0.0           # Dropout probability for basemap features (0.0-1.0)
BASEMAP_SMOOTH_KERNEL=3         # Smoothing kernel size (0 to disable, 3 or 5 recommended)
BASEMAP_NODE_HIDDEN_DIM=128     # Hidden dimension for node basemap MLP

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
echo "Node Basemap (方案A):"
echo "  - use_node_basemap: $USE_NODE_BASEMAP"
echo "  - basemap_roi_embed: $BASEMAP_ROI_EMBED"
echo "  - basemap_roi_k: $BASEMAP_ROI_K"
echo "  - basemap_roi_ds: $BASEMAP_ROI_DS"
echo "  - basemap_scales: $BASEMAP_SCALES"
echo "  - basemap_scales_fuse: $BASEMAP_SCALES_FUSE"
echo ""
echo "Global Tokens (方案B):"
echo "  - use_global_tokens: $USE_GLOBAL_TOKENS"
echo "  - global_pool_hw: $GLOBAL_POOL_HW"
echo "  - global_grid: $GLOBAL_GRID"
echo "  - global_patch_ds: $GLOBAL_PATCH_DS"
echo "  - global_pool: $GLOBAL_POOL"
echo ""
echo "Common Basemap Parameters:"
echo "  - basemap_channel_start: $BASEMAP_CHANNEL_START"
echo "  - basemap_dropout_p: $BASEMAP_DROPOUT_P"
echo "  - basemap_smooth_kernel: $BASEMAP_SMOOTH_KERNEL"
echo "  - basemap_node_hidden_dim: $BASEMAP_NODE_HIDDEN_DIM"
echo "=============================================="
echo ""

#=============================================================================
# Run training
#=============================================================================
cd "$(dirname "$0")"

echo "Starting training..."
CMD="python train_motsp_n20_single_obj.py \
    --gpu $GPU \
    --regions $REGIONS \
    --train_folders $TRAIN_FOLDERS \
    --test_folders $TEST_FOLDERS \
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
    --use_global_tokens $USE_GLOBAL_TOKENS \
    --global_pool_hw $GLOBAL_POOL_HW \
    --global_grid $GLOBAL_GRID \
    --global_patch_ds $GLOBAL_PATCH_DS \
    --global_pool $GLOBAL_POOL \
    --basemap_channel_start $BASEMAP_CHANNEL_START \
    --basemap_dropout_p $BASEMAP_DROPOUT_P \
    --basemap_smooth_kernel $BASEMAP_SMOOTH_KERNEL \
    --basemap_node_hidden_dim $BASEMAP_NODE_HIDDEN_DIM \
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
