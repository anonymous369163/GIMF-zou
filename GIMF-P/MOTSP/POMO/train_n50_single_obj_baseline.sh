#!/bin/bash
# Get the absolute path of this script BEFORE any cd commands (for saving to result folder)
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
##########################################################################################
# Training Script for MOTSP N50 Single Objective - BASELINE
# 
# Baseline Configuration (无任何增强技术):
# - Problem size: 50 nodes (increased from 20)
# - Single objective optimization (roadnet distance)
# - NO basemap (纯坐标点图像)
# - Point representation: black_on_white + 1x1 (黑点白底，无膨胀)
# - NO edge-aware auxiliary losses (无辅助损失)
# - NO edge head / edge bias (无Edge预测头)
# - NO node basemap / global tokens (无方案A/B)
#
# Key differences from N20 baseline:
# - problem_size: 50 (was 20)
# - pomo_size: 50 (was 20)
# - batch_size: 32 (reduced from 64 due to memory)
# - dataset_root: Gen_dataset_n20_50/Gen_dataset
# - npz_suffix: p50 (was p20)
#
# Available regions:
#   hangzhou (杭州), shanghai (上海), chongqing (重庆), chengdu (成都),
#   lasa (拉萨), xian (西安), shenyang (沈阳), hegang (鹤岗), all
#
# Usage:
#   ./train_n50_single_obj_baseline.sh           # Use default GPU 0
#   ./train_n50_single_obj_baseline.sh 1         # Use GPU 1
#   ./train_n50_single_obj_baseline.sh 0 debug   # Debug mode on GPU 0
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
# Configurable Parameters - BASELINE (修改这里的参数即可)
#=============================================================================

# Basic settings
GPU=${1:-0}                     # GPU device number

# N50 specific settings
PROBLEM_SIZE=50                 # Problem size (50 nodes)
NPZ_SUFFIX="p50"                # NPZ file suffix to match
DATASET_ROOT="../../../MMDataset/Gen_dataset_n20_50/Gen_dataset"  # Dataset with p50 files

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
# 设为固定数字确保 baseline 和主方法使用相同的数据集划分
SPLIT_SEED="42"  # 固定种子，保证训练/测试集划分一致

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

# Training settings (N50 specific: reduced batch size)
EPOCHS=50                      # Number of training epochs
BATCH_SIZE=64                   # Training batch size (reduced from 64 for N50)
LEARNING_RATE=1e-4              # Learning rate
RANDOM_SEED=1234                # Random seed for reproducibility
VALIDATION_INTERVAL=10          # Validate every N epochs (0 to disable)

# Environment settings - BASELINE
USE_BASEMAP=0                   # NO basemap (纯坐标点图像)
POINT_STYLE="black_on_white"    # 黑点白底 (原始风格)
POINT_DILATION="1x1"            # 无膨胀，单像素
BASEMAP_NORMALIZE="none"        # 无归一化
BASEMAP_NORM_CLIP=0             # 无clip
USE_DISTANCE_MATRIX=1           # Use roadnet distance matrix (1=True, 0=False)
MULTIMODAL_AUGMENT=1            # Multimodal augmentation: synchronized random transforms on coords+basemap (0=off, 1=on) - BASELINE: 禁用

# Model settings - BASELINE (无Edge模块)
ENCODER_LAYER_NUM=6             # Number of encoder layers (与主脚本一致)
FUSION_LAYER_NUM=3              # Number of fusion layers (与主脚本一致)
PATCH_SIZE=42                   # Patch size for image tokenization (与主脚本一致)
PIXEL_DENSITY=56                # Pixel density for image tokenization (与主脚本一致)
USE_EDGE_HEAD=0                 # NO edge prediction head
USE_EDGE_BIAS=0                 # NO edge bias
EDGE_HEAD_USE_ROI=0             # NO edge head use ROI (与主脚本保持一致)

# Auxiliary loss settings - BASELINE (全部禁用)
EDGE_PRETRAIN_ENABLE=0          # NO pretrain stage
EDGE_PRETRAIN_EPOCHS=0          # N/A
EDGE_SUP_ENABLE=0               # NO edge supervised loss
EDGE_SUP_WEIGHT=0.0             # N/A
EDGE_RANK_ENABLE=0              # NO edge ranking loss
EDGE_RANK_WEIGHT=0.0            # N/A
EDGE_RANK_MULTILEVEL=0          # NO multi-level Hard Negative Mining (BASELINE禁用)
EDGE_RANK_K_LEVELS="5,10"       # K values for multi-level ranking (与主脚本保持一致)
EDGE_RANK_LEVEL_WEIGHTS=""      # Weights for each level (与主脚本保持一致)

#-----------------------------------------------------------------------------
# Node Basemap (方案A) - BASELINE: 全部禁用
#-----------------------------------------------------------------------------
USE_NODE_BASEMAP=0              # Disable node basemap ROI features
BASEMAP_ROI_EMBED="cnn"         # ROI embedding (not used when disabled)
BASEMAP_ROI_K=43                # ROI size in pixels (与主脚本保持一致)
BASEMAP_ROI_DS=16               # Downsample factor (not used when disabled)
BASEMAP_SCALES="1,2"            # Multi-scale factors (与主脚本保持一致)
BASEMAP_SCALES_FUSE="concat_linear"  # Fusion method (not used when disabled)
BASEMAP_ROI_CNN_POOL_SIZE=4     # CNN pool size (not used when disabled)
BASEMAP_NODE_HIDDEN_DIM=128     # Hidden dimension (not used when disabled)
BASEMAP_ROI_BOUNDARY_AWARE=1    # Boundary-aware ROI sampling (与主脚本保持一致)

#-----------------------------------------------------------------------------
# Global Tokens (方案B) - BASELINE: 全部禁用
#-----------------------------------------------------------------------------
USE_GLOBAL_TOKENS=0             # Disable global context tokens
GLOBAL_POOL_HW="144,144"        # Pool size (与主脚本保持一致)
GLOBAL_GRID="4,4"               # Grid size (与主脚本保持一致: 4x4=16 tokens)
GLOBAL_PATCH_DS=16              # Downsample factor (not used when disabled)
GLOBAL_POOL="mean_max"          # Pooling method (not used when disabled)
GLOBAL_ROI_EMBED="cnn"          # Global embedding (not used when disabled)
GLOBAL_ROI_CNN_POOL_SIZE=4      # CNN pool size (not used when disabled)
GLOBAL_USE_POINT_CHANNEL=1      # Include point channel in global tokens (与主脚本保持一致)
SHARE_LOCAL_GLOBAL_CNN=1        # Share CNN conv layers (与主脚本保持一致)
SHARE_LOCAL_GLOBAL_MLP=0        # Share MLP layers (与主脚本保持一致)

#-----------------------------------------------------------------------------
# Basemap Gate (门控机制) - BASELINE: 禁用
#-----------------------------------------------------------------------------
USE_BASEMAP_GATE=0              # Disable gate mechanism

#-----------------------------------------------------------------------------
# Common basemap parameters - 与主脚本保持一致
#-----------------------------------------------------------------------------
BASEMAP_CHANNEL_START=1         # Channel index where basemap starts
BASEMAP_DROPOUT_P=0.0           # Dropout probability
BASEMAP_SMOOTH_KERNEL=1         # Smoothing disabled (与主脚本保持一致: 1=no smoothing)
GLOBAL_SMOOTH_KERNEL=1          # Smoothing disabled for global tokens (与主脚本保持一致)

#-----------------------------------------------------------------------------
# Enhanced Image-Graph Fusion - BASELINE: 全部禁用
#-----------------------------------------------------------------------------
LOCAL_USE_POINT_CHANNEL=1       # Local ROI includes point channel (与主脚本保持一致)
USE_IMG_LAYERS_WHEN_NODE_BASEMAP=1  # Run img transformer layers (与主脚本保持一致)

# Local ROI as img tokens - BASELINE: 禁用
LOCAL_ROI_AS_IMG_TOKENS=0       # local ROI 不参与融合
LOCAL_ROI_IN_FUSION=0           # 0=edge-only
LOCAL_ROI_ADD_POS=1             # Add position embedding (与主脚本保持一致)
LOCAL_ROI_ADD_TYPE=1            # Add type embedding (与主脚本保持一致)

# ROI-Node Fusion - BASELINE: 禁用
ROI_NODE_FUSION_MODE="none"     # BASELINE: 禁用 ('none' instead of 'concat_linear_residual')
ROI_NODE_FUSION_ALPHA_INIT=0.1  # Initial alpha (与主脚本保持一致)
ROI_NODE_FUSION_USE_REFINED=0   # Use refined ROI (与主脚本保持一致)

#-----------------------------------------------------------------------------
# Ablation parameters - 与主脚本保持一致
#-----------------------------------------------------------------------------
ENCODER_DROP_IMG_TOKENS=0       # Drop img tokens from encoder output
USE_MEAN_POOL_GLOBAL_CONTEXT=0  # Use mean pooling as global context
USE_SATDINO_GLOBAL=0            # Use precomputed SatDINO cls_token

# Legacy injection parameters
USE_INITIAL_FUSION=0            # 初始融合: 禁用
ROI_INJECT_EACH_LAYER=0         # 每层ROI注入: 禁用
ROI_INJECT_INIT=0.10            # 初始alpha值

#-----------------------------------------------------------------------------
# Multi-token ROI Mode - 当前版本不支持
#-----------------------------------------------------------------------------
BASEMAP_ROI_MULTI_TOKENS=0      # 必须设为0
USE_ROI_SCALE_EMBED=0           # 当前版本不支持
ROI_READ_TWICE=0                # 当前版本不支持
BASEMAP_ROI_TOKEN_GRID=3        # 当前版本不支持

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
echo "MOTSP N50 Single Objective Training - BASELINE"
echo "=============================================="
echo "GPU Device: $GPU"
echo ""
echo "N50 Specific Configuration:"
echo "  - problem_size: $PROBLEM_SIZE"
echo "  - npz_suffix: $NPZ_SUFFIX"
echo "  - dataset_root: $DATASET_ROOT"
echo ""
echo "Dataset Configuration:"
echo "  - regions: $REGIONS"
echo "  - train_folders: $TRAIN_FOLDERS"
echo "  - test_folders: $TEST_FOLDERS"
echo ""
echo "Environment Configuration (BASELINE):"
echo "  - problem_size: $PROBLEM_SIZE"
echo "  - pomo_size: $PROBLEM_SIZE"
echo "  - num_objectives: 1"
echo "  - use_basemap: $USE_BASEMAP (无basemap)"
echo "  - point_style: $POINT_STYLE (黑点白底)"
echo "  - point_dilation: $POINT_DILATION (无膨胀)"
echo "  - basemap_normalize: $BASEMAP_NORMALIZE"
echo "  - use_distance_matrix: $USE_DISTANCE_MATRIX"
echo "  - multimodal_augment: $MULTIMODAL_AUGMENT (数据增强)"
echo ""
echo "Model Configuration (BASELINE):"
echo "  - embedding_dim: 128"
echo "  - encoder_layer_num: $ENCODER_LAYER_NUM"
echo "  - fusion_layer_num: $FUSION_LAYER_NUM"
echo "  - in_channels: 1 (仅坐标点)"
echo "  - patch_size: $PATCH_SIZE"
echo "  - pixel_density: $PIXEL_DENSITY"
echo "  - use_edge_head: $USE_EDGE_HEAD (无Edge预测头)"
echo "  - use_edge_bias: $USE_EDGE_BIAS"
echo ""
echo "Training Configuration:"
echo "  - epochs: $EPOCHS"
echo "  - train_batch_size: $BATCH_SIZE (reduced for N50)"
echo "  - learning_rate: $LEARNING_RATE"
echo "  - random_seed: $RANDOM_SEED"
echo "  - validation_interval: $VALIDATION_INTERVAL"
echo ""
echo "Edge-aware Auxiliary Losses (BASELINE - 全部禁用):"
echo "  - edge_pretrain: enable=$EDGE_PRETRAIN_ENABLE"
echo "  - edge_supervised: enable=$EDGE_SUP_ENABLE"
echo "  - edge_ranking: enable=$EDGE_RANK_ENABLE"
echo ""
echo "Node Basemap (方案A) - BASELINE: 禁用:"
echo "  - use_node_basemap: $USE_NODE_BASEMAP"
echo ""
echo "Global Tokens (方案B) - BASELINE: 禁用:"
echo "  - use_global_tokens: $USE_GLOBAL_TOKENS"
echo "  - global_use_point_channel: $GLOBAL_USE_POINT_CHANNEL"
echo ""
echo "Basemap Gate - BASELINE: 禁用:"
echo "  - use_basemap_gate: $USE_BASEMAP_GATE"
echo "=============================================="
echo ""

#=============================================================================
# Run training
#=============================================================================
cd "$(dirname "$0")"

echo "Starting N50 BASELINE training..."
# Build split arguments
SPLIT_ARGS="--split_strategy $SPLIT_STRATEGY"
if [ -n "$SPLIT_SEED" ]; then
    SPLIT_ARGS="$SPLIT_ARGS --split_seed $SPLIT_SEED"
fi

CMD="python train_motsp_n20_single_obj.py \
    --gpu $GPU \
    --dataset_root $DATASET_ROOT \
    --problem_size $PROBLEM_SIZE \
    --npz_suffix $NPZ_SUFFIX \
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
    --encoder_layer_num $ENCODER_LAYER_NUM \
    --fusion_layer_num $FUSION_LAYER_NUM \
    --patch_size $PATCH_SIZE \
    --pixel_density $PIXEL_DENSITY \
    --use_edge_head $USE_EDGE_HEAD \
    --use_edge_bias $USE_EDGE_BIAS \
    --edge_head_use_roi $EDGE_HEAD_USE_ROI \
    --edge_pretrain_enable $EDGE_PRETRAIN_ENABLE \
    --edge_pretrain_epochs $EDGE_PRETRAIN_EPOCHS \
    --edge_sup_enable $EDGE_SUP_ENABLE \
    --edge_sup_weight $EDGE_SUP_WEIGHT \
    --edge_rank_enable $EDGE_RANK_ENABLE \
    --edge_rank_weight $EDGE_RANK_WEIGHT \
    --edge_rank_multilevel $EDGE_RANK_MULTILEVEL \
    --edge_rank_k_levels $EDGE_RANK_K_LEVELS \
    --edge_rank_level_weights "$EDGE_RANK_LEVEL_WEIGHTS" \
    --use_node_basemap $USE_NODE_BASEMAP \
    --basemap_roi_embed $BASEMAP_ROI_EMBED \
    --basemap_roi_k $BASEMAP_ROI_K \
    --basemap_roi_ds $BASEMAP_ROI_DS \
    --basemap_scales $BASEMAP_SCALES \
    --basemap_scales_fuse $BASEMAP_SCALES_FUSE \
    --basemap_roi_cnn_pool_size $BASEMAP_ROI_CNN_POOL_SIZE \
    --basemap_node_hidden_dim $BASEMAP_NODE_HIDDEN_DIM \
    --basemap_roi_boundary_aware $BASEMAP_ROI_BOUNDARY_AWARE \
    --use_basemap_gate $USE_BASEMAP_GATE \
    --use_global_tokens $USE_GLOBAL_TOKENS \
    --global_pool_hw $GLOBAL_POOL_HW \
    --global_grid $GLOBAL_GRID \
    --global_patch_ds $GLOBAL_PATCH_DS \
    --global_pool $GLOBAL_POOL \
    --global_roi_embed $GLOBAL_ROI_EMBED \
    --global_roi_cnn_pool_size $GLOBAL_ROI_CNN_POOL_SIZE \
    --global_use_point_channel $GLOBAL_USE_POINT_CHANNEL \
    --share_local_global_cnn $SHARE_LOCAL_GLOBAL_CNN \
    --share_local_global_mlp $SHARE_LOCAL_GLOBAL_MLP \
    --basemap_channel_start $BASEMAP_CHANNEL_START \
    --basemap_dropout_p $BASEMAP_DROPOUT_P \
    --basemap_smooth_kernel $BASEMAP_SMOOTH_KERNEL \
    --global_smooth_kernel $GLOBAL_SMOOTH_KERNEL \
    --local_use_point_channel $LOCAL_USE_POINT_CHANNEL \
    --use_img_layers_when_node_basemap $USE_IMG_LAYERS_WHEN_NODE_BASEMAP \
    --local_roi_as_img_tokens $LOCAL_ROI_AS_IMG_TOKENS \
    --local_roi_in_fusion $LOCAL_ROI_IN_FUSION \
    --local_roi_add_pos $LOCAL_ROI_ADD_POS \
    --local_roi_add_type $LOCAL_ROI_ADD_TYPE \
    --roi_node_fusion_mode $ROI_NODE_FUSION_MODE \
    --roi_node_fusion_alpha_init $ROI_NODE_FUSION_ALPHA_INIT \
    --roi_node_fusion_use_refined $ROI_NODE_FUSION_USE_REFINED \
    --encoder_drop_img_tokens $ENCODER_DROP_IMG_TOKENS \
    --use_mean_pool_global_context $USE_MEAN_POOL_GLOBAL_CONTEXT \
    --use_satdino_global $USE_SATDINO_GLOBAL \
    --use_initial_fusion $USE_INITIAL_FUSION \
    --roi_inject_each_layer $ROI_INJECT_EACH_LAYER \
    --roi_inject_init $ROI_INJECT_INIT \
    --basemap_roi_multi_tokens $BASEMAP_ROI_MULTI_TOKENS \
    --use_roi_scale_embed $USE_ROI_SCALE_EMBED \
    --roi_read_twice $ROI_READ_TWICE \
    --basemap_roi_token_grid $BASEMAP_ROI_TOKEN_GRID \
    --script_path \"$SCRIPT_PATH\" \
    $DEBUG_FLAG"

echo "Command: $CMD"
echo ""

eval $CMD

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================="
    echo "N50 BASELINE Training completed successfully!"
    echo "=============================================="
else
    echo ""
    echo "=============================================="
    echo "N50 BASELINE Training failed with exit code $?"
    echo "=============================================="
    exit 1
fi
