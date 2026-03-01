#!/bin/bash
# ACT Training on 4x A6000 Pro for LeKiwi pick-and-lift
# Usage: bash sim/train_act.sh
set -euo pipefail

# ──── Config ────
DATASET="Oiki123/lekiwi_sim_pick"
OUTPUT_DIR="outputs/act_lekiwi_sim_pick"
NUM_GPUS=4
BATCH_SIZE=8          # per GPU → 32 effective
STEPS=25000           # ~25K steps with 4 GPUs ≈ 100K with 1 GPU
LR="4e-5"            # scaled: base 1e-5 × 4 GPUs
SAVE_FREQ=5000
LOG_FREQ=100

# ──── Environment setup ────
echo "=== Setting up training environment ==="

# Install LeRobot if not already installed
if ! python -c "import lerobot" 2>/dev/null; then
    echo "Installing LeRobot..."
    pip install "lerobot[feetech]"
fi

# Ensure dependencies
pip install accelerate wandb --quiet

# Login to HuggingFace (dataset access)
if ! huggingface-cli whoami &>/dev/null; then
    echo "Please login to HuggingFace:"
    huggingface-cli login
fi

# Verify GPU setup
echo ""
echo "=== GPU Check ==="
python -c "
import torch
n = torch.cuda.device_count()
print(f'Found {n} GPU(s):')
for i in range(n):
    name = torch.cuda.get_device_name(i)
    mem = torch.cuda.get_device_properties(i).total_mem / 1e9
    print(f'  [{i}] {name} ({mem:.0f} GB)')
assert n >= $NUM_GPUS, f'Need $NUM_GPUS GPUs but found {n}'
print('GPU check passed!')
"

# ──── Launch training ────
echo ""
echo "=== Starting ACT Training ==="
echo "  Dataset:    $DATASET"
echo "  GPUs:       $NUM_GPUS"
echo "  Batch size: ${BATCH_SIZE}/GPU × ${NUM_GPUS} = $((BATCH_SIZE * NUM_GPUS)) effective"
echo "  Steps:      $STEPS"
echo "  LR:         $LR"
echo "  Output:     $OUTPUT_DIR"
echo ""

accelerate launch \
    --multi_gpu \
    --num_processes=$NUM_GPUS \
    -m lerobot.scripts.train \
    --policy.type=act \
    --dataset.repo_id=$DATASET \
    --output_dir=$OUTPUT_DIR \
    --job_name=act_lekiwi_sim_pick \
    --training.num_steps=$STEPS \
    --training.batch_size=$BATCH_SIZE \
    --training.save_freq=$SAVE_FREQ \
    --training.log_freq=$LOG_FREQ \
    --optimizer.lr=$LR \
    --wandb.enable=true \
    --wandb.project=hackathon

echo ""
echo "=== Training complete! ==="
echo "Checkpoint saved to: $OUTPUT_DIR"
echo "To use: copy the final checkpoint path to config.py ACT_CHECKPOINT"
