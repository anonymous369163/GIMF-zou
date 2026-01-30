#!/bin/bash
# ALBEF Edge Pretraining - 2 GPU version
# Effective batch size: 64 * 2 = 128

cd /home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate satdino

# Set GPU devices (modify as needed)
export CUDA_VISIBLE_DEVICES=0,1

# Random port to avoid conflicts when running multiple experiments
MASTER_PORT=$((29500 + RANDOM % 1000))
echo "Using master port: $MASTER_PORT"

# Run with 2 GPUs
torchrun --nproc_per_node=2 --master_port=$MASTER_PORT \
train_albef_edge_pretrain.py \
    --distributed 1 \
    --epochs 200 \
    --batch_size 256 \
    --lr 2e-4 \
    --weight_decay 1e-6 \
    --clip_grad 1.0 \
    --graph_k 16 \
    --itc_tau 0.07 \
    --itc_graph_use_edge_geom 0 \
    --mem_p_start 0.2 \
    --mem_p_end 1.0 \
    --mem_final_ratio 0.2 \
    --mem_warmup_epochs 10 \
    --mem_bins 16 \
    --lambda_itc 0.0 \
    --lambda_mem 1.0 \
    --fusion_layers 2 \
    --fusion_heads 8 \
    --pure_img_layers 3 \
    --img_size 128 \
    --basemap_roi_k 32 \
    --basemap_roi_embed cnn \
    --basemap_roi_cnn_hidden 64 \
    --basemap_roi_cnn_pool_size 8 \
    --k_near 64 \
    --k_far 32 \
    --k_hard 32 \
    --use_mem_reg 0 \
    --use_mem_cls 0 \
    --lambda_mem_cls 0.5 \
    --use_mem_ranking 1 \
    --lambda_mem_ranking 1.0 \
    --ranking_margin 0.1 \
    --ranking_pairs 256 \
    --dataset_root ../../../MMDataset/Gen_dataset_V1/Gen_dataset \
    --npz_suffix p20 \
    --problem_size 20 \
    --regions all \
    --num_batches_per_epoch 1000 \
    --val_interval 5 \
    --val_batches 50 \
    --save_dir ./runs_albef_edge \
    --script_path "$0"
