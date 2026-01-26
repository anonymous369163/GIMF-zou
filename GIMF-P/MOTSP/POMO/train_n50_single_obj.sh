#!/bin/bash
# Get the absolute path of this script BEFORE any cd commands (for saving to result folder)
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
##########################################################################################
# Training Script for MOTSP N50 Single Objective
# 
# Model Version: Bottleneck Fusion 版本 (local_roi_as_img_tokens=1)
# 
# Configuration Summary:
# - Problem size: 50 nodes (increased from 20)
# - Single objective optimization (roadnet distance)
# - Basemap enabled with zscore normalization
# - Point representation: white_on_black + 3x3 dilation
# - Edge-aware auxiliary: only ranking loss enabled (消融实验最佳配置)
# - Edge bias disabled (不影响路径选择过程)
# - No pretrain stage (直接开始训练)
#
# Key differences from N20:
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
#   ./train_n50_single_obj.sh           # Use default GPU 0
#   ./train_n50_single_obj.sh 1         # Use GPU 1
#   ./train_n50_single_obj.sh 0 debug   # Debug mode on GPU 0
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

# Environment settings
USE_BASEMAP=1                   # Use basemap as additional channel (1=True, 0=False)
POINT_STYLE="white_on_black"    # Point representation: "white_on_black" or "black_on_white"
POINT_DILATION="3x3"            # Point dilation: "3x3" or "1x1"
BASEMAP_NORMALIZE="zscore"      # Basemap normalization: "none" or "zscore"
BASEMAP_NORM_CLIP=3.0           # Clip value after zscore (0 to disable)
USE_DISTANCE_MATRIX=1           # Use roadnet distance matrix (1=True, 0=False)
MULTIMODAL_AUGMENT=1            # Multimodal augmentation: synchronized random transforms on coords+basemap (0=off, 1=on)

# Model settings
ENCODER_LAYER_NUM=6             # Number of encoder layers (graph transformer layers)
FUSION_LAYER_NUM=3             # Number of fusion layers (set to 0 if USE_GLOBAL_TOKENS=0)
                                # 当USE_GLOBAL_TOKENS=0时设为0，所有6层用于node stream + ROI cross-attention
PATCH_SIZE=42                   # Patch size for image tokenization (larger=coarser)
PIXEL_DENSITY=56                # Pixel density for image tokenization (larger=coarser)
USE_EDGE_HEAD=1                 # Enable edge prediction head (1=True, 0=False)
USE_EDGE_BIAS=0                 # Enable edge bias in decoder (0=不影响路径选择)
EDGE_HEAD_USE_ROI=0             # NEW: Use node ROI embedding in edge head (0=不使用local ROI辅助边预测)

# Sparse mode for large-scale problems (N50 will use sparse mode)
EDGE_SPARSE_THRESHOLD=30        # Use sparse edge prediction when N > threshold (N50 > 30, will use sparse)
EDGE_SPARSE_K=15                # Number of neighbors to compute in sparse mode (increased for N50)

# Auxiliary loss settings
EDGE_PRETRAIN_ENABLE=0          # Enable pretrain stage (0=无预训练)
EDGE_PRETRAIN_EPOCHS=20          # Pretrain epochs (only used if EDGE_PRETRAIN_ENABLE=1)
EDGE_SUP_ENABLE=0               # Disable edge supervised loss (消融实验显示禁用更好)
EDGE_SUP_WEIGHT=1.0             # Edge supervised loss weight
EDGE_RANK_ENABLE=1              # Enable edge ranking loss
EDGE_RANK_WEIGHT=1.0            # Edge ranking loss weight (消融实验显示较高权重更好)
EDGE_RANK_MULTILEVEL=1          # Enable multi-level Hard Negative Mining (0=off, 1=on)
EDGE_RANK_K_LEVELS="5,10,15"    # K values for multi-level ranking (increased for N50)
EDGE_RANK_LEVEL_WEIGHTS=""      # Weights for each level (empty=equal weights, e.g., "0.5,1.0")

#-----------------------------------------------------------------------------
# Node Basemap (方案A) - 为每个节点提取ROI特征
# 注：最佳模型使用 cnn (消融实验验证)
# 更新: 2024-01 优化参数配置
#   - ROI_K: 43 -> 63 (更高分辨率)
#   - SCALES: "2,4" -> "1,2" (Scale 1=全分辨率如Global, Scale 2=更大覆盖)
#   - 添加 boundary-aware ROI 采样 (边缘节点自动调整中心)
#-----------------------------------------------------------------------------
USE_NODE_BASEMAP=1              # Enable node basemap ROI features (1=True, 0=False)
BASEMAP_ROI_EMBED="cnn"         # ROI embedding: "flat" (flatten+MLP) or "cnn" (conv layers) - 最佳模型用cnn
BASEMAP_ROI_K=63                # ROI size in pixels (63x63 pixels, same resolution as global patch)
BASEMAP_ROI_DS=16               # Downsample factor for flat mode (reduces computation)
BASEMAP_SCALES="1,2"            # Multi-scale: Scale 1=full resolution (63px), Scale 2=larger coverage (126px)
BASEMAP_SCALES_FUSE="concat_linear"  # Fusion: "concat_linear", "sum", or "mean"
BASEMAP_ROI_CNN_POOL_SIZE=4     # AdaptiveAvgPool size for local CNN (if using cnn mode)
BASEMAP_NODE_HIDDEN_DIM=128     # Hidden dimension for node basemap MLP
BASEMAP_ROI_BOUNDARY_AWARE=1    # NEW: Boundary-aware ROI sampling (adjust center for edge nodes)

#-----------------------------------------------------------------------------
# Global Tokens (方案B) - 添加全局上下文token
# 更新: 2024-01 优化参数配置
#   - POOL_HW: 144x144 -> 252x252 (全分辨率，与img_size相同)
#   - GRID: 3x3 -> 4x4 (16个tokens，每个patch 63x63像素)
#   - 与 local ROI Scale 1 的分辨率保持一致
#-----------------------------------------------------------------------------
USE_GLOBAL_TOKENS=1             # Enable global context tokens (1=True, 0=False)
GLOBAL_POOL_HW="252,252"        # Full resolution (same as img_size) - 不进行下采样
GLOBAL_GRID="4,4"               # Grid size: 4x4 = 16 tokens, each 63x63 px (same as ROI_K)
GLOBAL_PATCH_DS=16              # Downsample factor for global patches (for flat mode)
GLOBAL_POOL="mean_max"          # Pooling method: "mean", "max", or "mean_max"
GLOBAL_ROI_EMBED="cnn"          # Global embedding: "flat", "cnn", or "stats" - 与local保持一致用cnn
GLOBAL_ROI_CNN_POOL_SIZE=4      # AdaptiveAvgPool size for global CNN encoder
GLOBAL_USE_POINT_CHANNEL=1      # Include point channel in global tokens (0=off, 1=on) - 让global tokens看到节点分布
SHARE_LOCAL_GLOBAL_CNN=1        # NEW: Share CNN conv layers between local ROI and global (1=share, 0=separate)
SHARE_LOCAL_GLOBAL_MLP=0        # NEW: Share MLP (FC layers) after CNN between local ROI and global (1=share, 0=separate)  之前最好的是设置为0

#-----------------------------------------------------------------------------
# Basemap Alpha (标量注入) - 当前版本支持的两种融合方式
# 1: 使用 tanh(alpha) 标量: node_emb = coord_emb + tanh(alpha) * bm_node
# 0: 使用 concat + projection: node_emb = proj([coord_emb, bm_node])
#-----------------------------------------------------------------------------
USE_BASEMAP_GATE=1              # Enable alpha injection for basemap (1=True, 0=False)
                                # 设为1：使用 tanh(alpha) 轻量级标量注入

#-----------------------------------------------------------------------------
# Common basemap parameters
# 更新: 2024-01 禁用 smoothing (保留原始清晰度)
#-----------------------------------------------------------------------------
BASEMAP_CHANNEL_START=1         # Channel index where basemap starts (C0=points)
BASEMAP_DROPOUT_P=0.0           # Dropout probability for basemap features (0.0-1.0)
BASEMAP_SMOOTH_KERNEL=1         # Smoothing disabled (1=no smoothing, keeps full resolution)
GLOBAL_SMOOTH_KERNEL=1          # Smoothing disabled for global tokens

#-----------------------------------------------------------------------------
# Enhanced Image-Graph Fusion (增强图像-图融合)
# 
# 两种融合模式:
# 
# Mode A: Bottleneck Fusion (推荐, LOCAL_ROI_AS_IMG_TOKENS=1)
#   - Node stream: 纯坐标嵌入 (图结构干净，无ROI注入)
#   - Img stream: local ROI tokens + global tokens
#   - 通过 fusion layers 的 cross-attention 选择性融合
#   - 优点: 模态分离，attention机制更灵活
#
# Mode B: Injection Fusion (传统, LOCAL_ROI_AS_IMG_TOKENS=0)
#   - 初始融合 (USE_INITIAL_FUSION): coord_emb + alpha * bm_node
#   - 每层注入 (ROI_INJECT_EACH_LAYER): out + alpha * proj(roi_token)
#   - 优点: 强制携带视觉信息
#-----------------------------------------------------------------------------
LOCAL_USE_POINT_CHANNEL=1       # Local ROI includes point channel to see nearby node distribution (0=off, 1=on)
USE_IMG_LAYERS_WHEN_NODE_BASEMAP=1  # Run img transformer layers so global tokens are feature-extracted before fusion (0=off, 1=on)

# NEW: Local ROI as independent img-stream tokens (Bottleneck Fusion mode)
LOCAL_ROI_AS_IMG_TOKENS=0       # local ROI 不参与融合（edge-only）
LOCAL_ROI_IN_FUSION=0           # NEW: 0=edge-only, 1=allow local ROI in fusion
LOCAL_ROI_ADD_POS=1             # Add position embedding to local ROI tokens for node-ROI alignment (0=off, 1=on)
LOCAL_ROI_ADD_TYPE=1            # Add type embedding to distinguish local vs global tokens (0=off, 1=on)

# ROI-Node Fusion: Concat node features with ROI, project and add as weighted residual
# Applied AFTER pre-fusion self-attention, BEFORE fusion layers
ROI_NODE_FUSION_MODE="concat_linear_residual"  # 'none' or 'concat_linear_residual'
ROI_NODE_FUSION_ALPHA_INIT=0.1                 # Initial alpha for fusion residual
ROI_NODE_FUSION_USE_REFINED=0                  # NEW: Use refined ROI (out_img[:,:N]) instead of cached_node_roi (0=off, 1=on)

#-----------------------------------------------------------------------------
# Ablation: No Global Image Mode (消融实验配置)
# 用于去掉 global image tokens，使用 POMO 经典的 mean pooling 作为 global context
#-----------------------------------------------------------------------------
ENCODER_DROP_IMG_TOKENS=0                      # NEW: Drop img tokens from encoder output (0=keep, 1=drop)
USE_MEAN_POOL_GLOBAL_CONTEXT=0                 # NEW: Use mean pooling of node embeddings as global context in decoder (0=off, 1=on)

#-----------------------------------------------------------------------------
# SatDINO Global Context (场景级语义理解)
# 使用预计算的 SatDINO cls_token 作为全局上下文注入 decoder
# 需要先运行 precompute_satdino_embeddings.py 生成 satdino_emb_*.npy 文件
#-----------------------------------------------------------------------------
USE_SATDINO_GLOBAL=0                           # NEW: Use precomputed SatDINO cls_token as global context (0=off, 1=on)

# Legacy injection parameters (only used when LOCAL_ROI_AS_IMG_TOKENS=0)
USE_INITIAL_FUSION=0            # 初始融合: 0=关闭, 1=开启 (仅在Injection模式下生效)
ROI_INJECT_EACH_LAYER=0         # 每层ROI注入: 0=关闭, 1=开启 (仅在Injection模式下生效)
ROI_INJECT_INIT=0.10            # 初始alpha值 (仅在Injection模式下生效)

#-----------------------------------------------------------------------------
# Multi-token ROI Mode (多token ROI模式) - 当前版本不支持
# 注意：当前 MOTSPModel.py 版本不涉及 image-node cross-attention
# 以下参数保留以兼容训练脚本参数解析，但实际不会生效
#-----------------------------------------------------------------------------
BASEMAP_ROI_MULTI_TOKENS=0      # 当前版本不支持，必须设为0
USE_ROI_SCALE_EMBED=0           # 当前版本不支持 (multi-token 模式专用)
ROI_READ_TWICE=0                # 当前版本不支持 (multi-token 模式专用)
BASEMAP_ROI_TOKEN_GRID=3        # 当前版本不支持 (multi-token 模式专用)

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
echo "MOTSP N50 Single Objective Training"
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
echo "Environment Configuration:"
echo "  - problem_size: $PROBLEM_SIZE"
echo "  - pomo_size: $PROBLEM_SIZE"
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
echo "  - encoder_layer_num: $ENCODER_LAYER_NUM"
echo "  - fusion_layer_num: $FUSION_LAYER_NUM"
echo "  - pre_fusion_layers: $((ENCODER_LAYER_NUM - FUSION_LAYER_NUM)) (node stream + ROI cross-attention)"
echo "  - in_channels: $([ $USE_BASEMAP -eq 1 ] && echo '2' || echo '1')"
echo "  - patch_size: $PATCH_SIZE"
echo "  - pixel_density: $PIXEL_DENSITY"
echo "  - use_edge_head: $USE_EDGE_HEAD"
echo "  - use_edge_bias: $USE_EDGE_BIAS"
echo "  - edge_head_use_roi: $EDGE_HEAD_USE_ROI"
echo "  - edge_sparse_threshold: $EDGE_SPARSE_THRESHOLD (N50 will use sparse mode)"
echo "  - edge_sparse_k: $EDGE_SPARSE_K"
echo ""
echo "Training Configuration:"
echo "  - epochs: $EPOCHS"
echo "  - train_batch_size: $BATCH_SIZE (reduced for N50)"
echo "  - learning_rate: $LEARNING_RATE"
echo "  - random_seed: $RANDOM_SEED"
echo "  - validation_interval: $VALIDATION_INTERVAL"
echo ""
echo "Edge-aware Auxiliary Losses:"
echo "  - edge_pretrain: enable=$EDGE_PRETRAIN_ENABLE, epochs=$EDGE_PRETRAIN_EPOCHS"
echo "  - edge_supervised: enable=$EDGE_SUP_ENABLE, weight=$EDGE_SUP_WEIGHT"
echo "  - edge_ranking: enable=$EDGE_RANK_ENABLE, weight=$EDGE_RANK_WEIGHT"
echo "  - edge_rank_multilevel: $EDGE_RANK_MULTILEVEL (k_levels=$EDGE_RANK_K_LEVELS)"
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
echo "  - global_use_point_channel: $GLOBAL_USE_POINT_CHANNEL"
echo "  - share_local_global_cnn: $SHARE_LOCAL_GLOBAL_CNN"
echo "  - share_local_global_mlp: $SHARE_LOCAL_GLOBAL_MLP"
echo ""
echo "Common Basemap Parameters:"
echo "  - basemap_channel_start: $BASEMAP_CHANNEL_START"
echo "  - basemap_dropout_p: $BASEMAP_DROPOUT_P"
echo "  - basemap_smooth_kernel: $BASEMAP_SMOOTH_KERNEL (for local ROI)"
echo "  - global_smooth_kernel: $GLOBAL_SMOOTH_KERNEL (for global tokens)"
echo ""
echo "Enhanced Image-Graph Fusion (增强图像-图融合):"
echo "  - local_use_point_channel: $LOCAL_USE_POINT_CHANNEL"
echo "  - use_img_layers_when_node_basemap: $USE_IMG_LAYERS_WHEN_NODE_BASEMAP"
echo ""
echo "  ROI-Node Fusion (新):"
echo "  - roi_node_fusion_mode: $ROI_NODE_FUSION_MODE"
echo "  - roi_node_fusion_alpha_init: $ROI_NODE_FUSION_ALPHA_INIT"
if [ "$ROI_NODE_FUSION_MODE" = "concat_linear_residual" ]; then
    echo "    >>> Concat+Linear+Residual 融合模式"
    echo "        - 节点特征与ROI特征concatenate后投影"
    echo "        - 加权残差: out = out + sigmoid(alpha) * proj"
    echo "        - Edge Head使用融合后的节点特征(不再单独传ROI)"
fi
echo ""
echo "  Legacy Fusion Mode:"
echo "  - local_roi_as_img_tokens: $LOCAL_ROI_AS_IMG_TOKENS"
echo "  - local_roi_in_fusion: $LOCAL_ROI_IN_FUSION (0=edge-only)"
if [ "$LOCAL_ROI_AS_IMG_TOKENS" -eq 1 ]; then
    echo "    >>> Mode A: Bottleneck Fusion (推荐)"
    echo "        - Node stream: 纯坐标嵌入 (无ROI注入)"
    echo "        - Img stream: local ROI + global tokens"
    echo "        - 通过cross-attention选择性融合"
    echo "  - local_roi_add_pos: $LOCAL_ROI_ADD_POS (位置嵌入)"
    echo "  - local_roi_add_type: $LOCAL_ROI_ADD_TYPE (类型嵌入)"
else
    echo "    >>> Mode B: Injection Fusion (传统)"
    echo "        - ROI直接注入node embedding"
    echo "  - use_initial_fusion: $USE_INITIAL_FUSION (初始融合)"
    echo "  - roi_inject_each_layer: $ROI_INJECT_EACH_LAYER (每层注入)"
    echo "  - roi_inject_init: $ROI_INJECT_INIT (alpha初始值)"
fi
echo ""
echo "Multi-token ROI Mode (当前版本不支持):"
echo "  - basemap_roi_multi_tokens: $BASEMAP_ROI_MULTI_TOKENS (必须为0)"
echo "=============================================="
echo ""

#=============================================================================
# Run training
#=============================================================================
cd "$(dirname "$0")"

echo "Starting N50 training..."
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
    --edge_sparse_threshold $EDGE_SPARSE_THRESHOLD \
    --edge_sparse_k $EDGE_SPARSE_K \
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
    echo "N50 Training completed successfully!"
    echo "=============================================="
else
    echo ""
    echo "=============================================="
    echo "N50 Training failed with exit code $?"
    echo "=============================================="
    exit 1
fi
