#!/bin/bash
# Evaluate a trained checkpoint

# Configuration
RUN_DIR="runs_roi_patch/20260130_140615"
# CHECKPOINT="$RUN_DIR/epoch_200.pt"
CHECKPOINT="$RUN_DIR/best.pt"
NUM_BATCHES=100
GPU=0

echo "==========================================="
echo "Evaluating checkpoint: $CHECKPOINT"
echo "==========================================="

# Get the directory of this script and change to it
# SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# cd "$SCRIPT_DIR"

# Initialize conda for bash shell
eval "$(conda shell.bash hook)"

# Activate conda environment and run evaluation
conda activate satdino

python GIMF-P/MOTSP/POMO/evaluate_roi_model.py \
    --checkpoint "$CHECKPOINT" \
    --num_batches $NUM_BATCHES \
    --gpu $GPU

echo ""
echo "Evaluation complete!"
echo "Check results in: $RUN_DIR/eval_results_*.txt"
