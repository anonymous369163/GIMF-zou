#!/bin/bash
# Get the absolute path of this script BEFORE any cd commands (for saving to result folder)
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
##########################################################################################
# Ablation Training Script: No Global Image
# 
# 消融实验：去掉 Global Image，使用 POMO 经典 Mean Pooling 作为 Global Context
#
# 与主配置的区别：
# - USE_GLOBAL_TOKENS=0       (去掉全局图像 tokens)
# - FUSION_LAYER_NUM=0        (去掉 fusion layers，所有6层用于 self-attention)
# - LOCAL_ROI_AS_IMG_TOKENS=1 (ROI 作为 img stream tokens，经过 layers_img refine)
# - LOCAL_ROI_IN_FUSION=1     (ROI 参与融合)
# - ROI_NODE_FUSION_USE_REFINED=1 (使用 refine 后的 ROI)
# - ENCODER_DROP_IMG_TOKENS=1 (encoder 输出只包含 node tokens)
# - USE_MEAN_POOL_GLOBAL_CONTEXT=1 (decoder 使用 mean pooling 作为 global context)
#
# 数据流：
#   coords → coord_emb → layers[0..5] (self-attn) → out
#   basemap → sample_roi → bm_node → out_img → layers_img[0..5] (self-attn) → out_img_refined
#   out_img_refined[:,:N] + out → ROI-Node Fusion → out_fused
#   out_fused → decoder (K/V only node tokens, graph_q = Wq_graph(mean(node_tokens)))
#
# Usage:
#   ./train_n20_ablation_no_global.sh           # Use default GPU 0
#   ./train_n20_ablation_no_global.sh 1         # Use GPU 1
#   ./train_n20_ablation_no_global.sh 0 debug   # Debug mode on GPU 0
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
SPLIT_STRATEGY="random_per_city"
SPLIT_SEED="42"  # 固定种子，保证训练/测试集划分一致

if [ "$SPLIT_STRATEGY" == "random_per_city" ]; then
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
EPOCHS=50                      # Number of training epochs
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
MULTIMODAL_AUGMENT=1            # Multimodal augmentation: synchronized random transforms on coords+basemap (0=off, 1=on)

#=============================================================================
# ABLATION: Key Changes from Main Config
#=============================================================================
# Model settings - 消融配置
ENCODER_LAYER_NUM=6             # Number of encoder layers (所有6层用于 self-attention)
FUSION_LAYER_NUM=0              # ABLATION: 去掉 fusion layers
PATCH_SIZE=42                   # Patch size for image tokenization (larger=coarser)
PIXEL_DENSITY=56                # Pixel density for image tokenization (larger=coarser)
USE_EDGE_HEAD=1                 # Enable edge prediction head (1=True, 0=False)
USE_EDGE_BIAS=0                 # Enable edge bias in decoder (0=不影响路径选择)
EDGE_HEAD_USE_ROI=0             # Use node ROI embedding in edge head (0=不使用local ROI辅助边预测)

# Auxiliary loss settings
EDGE_PRETRAIN_ENABLE=1          # Enable pretrain stage (0=无预训练)
EDGE_PRETRAIN_EPOCHS=20         # Pretrain epochs (only used if EDGE_PRETRAIN_ENABLE=1)
EDGE_SUP_ENABLE=0               # Disable edge supervised loss (消融实验显示禁用更好)
EDGE_SUP_WEIGHT=1.0             # Edge supervised loss weight
EDGE_RANK_ENABLE=1              # Enable edge ranking loss
EDGE_RANK_WEIGHT=1.0            # Edge ranking loss weight (消融实验显示较高权重更好)

#-----------------------------------------------------------------------------
# Node Basemap (方案A) - 为每个节点提取ROI特征
#-----------------------------------------------------------------------------
USE_NODE_BASEMAP=1              # Enable node basemap ROI features (1=True, 0=False)
BASEMAP_ROI_EMBED="cnn"         # ROI embedding: "flat" (flatten+MLP) or "cnn" (conv layers) - 最佳模型用cnn
BASEMAP_ROI_K=63                # ROI size in pixels (63x63 pixels, same resolution as global patch)
BASEMAP_ROI_DS=16               # Downsample factor for flat mode (reduces computation)
BASEMAP_SCALES="1,2"            # Multi-scale: Scale 1=full resolution (63px), Scale 2=larger coverage (126px)
BASEMAP_SCALES_FUSE="concat_linear"  # Fusion: "concat_linear", "sum", or "mean"
BASEMAP_ROI_CNN_POOL_SIZE=4     # AdaptiveAvgPool size for local CNN (if using cnn mode)
BASEMAP_NODE_HIDDEN_DIM=128     # Hidden dimension for node basemap MLP
BASEMAP_ROI_BOUNDARY_AWARE=1    # Boundary-aware ROI sampling (adjust center for edge nodes)

#-----------------------------------------------------------------------------
# Global Tokens - ABLATION: 禁用
#-----------------------------------------------------------------------------
USE_GLOBAL_TOKENS=0             # ABLATION: 禁用 global context tokens
GLOBAL_POOL_HW="252,252"        # (not used)
GLOBAL_GRID="4,4"               # (not used)
GLOBAL_PATCH_DS=16              # (not used)
GLOBAL_POOL="mean_max"          # (not used)
GLOBAL_ROI_EMBED="cnn"          # (not used)
GLOBAL_ROI_CNN_POOL_SIZE=4      # (not used)
GLOBAL_USE_POINT_CHANNEL=1      # (not used)
SHARE_LOCAL_GLOBAL_CNN=1        # (not used)

#-----------------------------------------------------------------------------
# Basemap Alpha (标量注入)
#-----------------------------------------------------------------------------
USE_BASEMAP_GATE=1              # Enable alpha injection for basemap (1=True, 0=False)

#-----------------------------------------------------------------------------
# Common basemap parameters
#-----------------------------------------------------------------------------
BASEMAP_CHANNEL_START=1         # Channel index where basemap starts (C0=points)
BASEMAP_DROPOUT_P=0.0           # Dropout probability for basemap features (0.0-1.0)
BASEMAP_SMOOTH_KERNEL=1         # Smoothing disabled (1=no smoothing, keeps full resolution)
GLOBAL_SMOOTH_KERNEL=1          # Smoothing disabled for global tokens

#-----------------------------------------------------------------------------
# Enhanced Image-Graph Fusion - ABLATION 配置
#-----------------------------------------------------------------------------
LOCAL_USE_POINT_CHANNEL=1       # Local ROI includes point channel to see nearby node distribution (0=off, 1=on)
USE_IMG_LAYERS_WHEN_NODE_BASEMAP=1  # Run img transformer layers so ROI tokens are refined

# ABLATION: Local ROI 作为 img stream tokens，经过 refine 后融合
LOCAL_ROI_AS_IMG_TOKENS=1       # ABLATION: ROI 作为 img stream tokens
LOCAL_ROI_IN_FUSION=1           # ABLATION: ROI 参与融合
LOCAL_ROI_ADD_POS=1             # Add position embedding to local ROI tokens for node-ROI alignment (0=off, 1=on)
LOCAL_ROI_ADD_TYPE=1            # Add type embedding to distinguish local vs global tokens (0=off, 1=on)

# ROI-Node Fusion: 使用 refine 后的 ROI
ROI_NODE_FUSION_MODE="concat_linear_residual"  # 'none' or 'concat_linear_residual'
ROI_NODE_FUSION_ALPHA_INIT=0.1                 # Initial alpha for fusion residual
ROI_NODE_FUSION_USE_REFINED=1                  # ABLATION: 使用 refine 后的 ROI (out_img[:,:N])

#-----------------------------------------------------------------------------
# ABLATION: Encoder/Decoder 配置
#-----------------------------------------------------------------------------
ENCODER_DROP_IMG_TOKENS=1       # ABLATION: encoder 输出只包含 node tokens
USE_MEAN_POOL_GLOBAL_CONTEXT=1  # ABLATION: decoder 使用 mean pooling 作为 global context

# Legacy injection parameters (not used in ablation)
USE_INITIAL_FUSION=0            # 初始融合: 0=关闭
ROI_INJECT_EACH_LAYER=0         # 每层ROI注入: 0=关闭
ROI_INJECT_INIT=0.10            # 初始alpha值

#-----------------------------------------------------------------------------
# Multi-token ROI Mode (不使用)
#-----------------------------------------------------------------------------
BASEMAP_ROI_MULTI_TOKENS=0      # 当前版本不支持，必须设为0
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
echo "ABLATION: No Global Image, Mean Pooling Global Context"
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
echo "Model Configuration (ABLATION):"
echo "  - embedding_dim: 128"
echo "  - encoder_layer_num: $ENCODER_LAYER_NUM (all for self-attention)"
echo "  - fusion_layer_num: $FUSION_LAYER_NUM (DISABLED)"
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
echo "ABLATION Key Settings:"
echo "  - use_global_tokens: $USE_GLOBAL_TOKENS (DISABLED)"
echo "  - local_roi_as_img_tokens: $LOCAL_ROI_AS_IMG_TOKENS (ROI in img stream)"
echo "  - local_roi_in_fusion: $LOCAL_ROI_IN_FUSION (ROI participates in fusion)"
echo "  - roi_node_fusion_use_refined: $ROI_NODE_FUSION_USE_REFINED (use refined ROI)"
echo "  - encoder_drop_img_tokens: $ENCODER_DROP_IMG_TOKENS (only return node tokens)"
echo "  - use_mean_pool_global_context: $USE_MEAN_POOL_GLOBAL_CONTEXT (POMO classic)"
echo "=============================================="
echo ""

#=============================================================================
# Run training
#=============================================================================
cd "$(dirname "$0")"

echo "Starting ablation training..."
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
    echo "Ablation training completed successfully!"
    echo "=============================================="
else
    echo ""
    echo "=============================================="
    echo "Ablation training failed with exit code $?"
    echo "=============================================="
    exit 1
fi
