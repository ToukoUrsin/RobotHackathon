#!/bin/bash
# ============================================================
# Train ACT policy for SO-101 pick task
# ============================================================
# Usage:
#   bash train_pick.sh noaug    # Without image augmentation
#   bash train_pick.sh aug      # With image augmentation
#
# Models uploaded to HuggingFace:
#   noaug → Oiki123/act_pick_noaug_20k, Oiki123/act_pick_noaug_50k
#   aug   → Oiki123/act_pick_aug_20k,   Oiki123/act_pick_aug_50k
# ============================================================
set -euo pipefail

MODE="${1:?Usage: bash train_pick.sh <noaug|aug>}"
if [[ "$MODE" != "noaug" && "$MODE" != "aug" ]]; then
    echo "Error: mode must be 'noaug' or 'aug', got '$MODE'"
    exit 1
fi

# ──── Config ────
HF_USER="Oiki123"
DATASET="${HF_USER}/so101_pick_merged"

NUM_GPUS=2
BATCH_SIZE=8              # per GPU → 16 effective
STEPS=50000               # 50K steps × 2 GPUs batch = ~100K single-GPU equivalent
LR="2e-5"                 # linear scaling: 1e-5 base × 2 GPUs
CHUNK_SIZE=50
N_ACTION_STEPS=15
SAVE_FREQ=10000           # checkpoints at 10K, 20K, 30K, 40K, 50K
LOG_FREQ=100

OUTPUT_DIR="outputs/act_pick_${MODE}"
JOB_NAME="act_pick_${MODE}"
HF_MODEL="${HF_USER}/act_pick_${MODE}_50k"

# ──── Augmentation flags ────
AUG_FLAGS=""
if [ "$MODE" = "aug" ]; then
    AUG_FLAGS="--dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3"
fi

# ──── Environment checks ────
echo "============================================================"
echo "  ACT Training: ${MODE}"
echo "============================================================"
echo "  Dataset:    ${DATASET}"
echo "  GPUs:       ${NUM_GPUS}"
echo "  Batch:      ${BATCH_SIZE}/GPU × ${NUM_GPUS} = $((BATCH_SIZE * NUM_GPUS)) effective"
echo "  Steps:      ${STEPS}"
echo "  LR:         ${LR}"
echo "  Chunk:      ${CHUNK_SIZE}"
echo "  Actions:    ${N_ACTION_STEPS}"
echo "  Augment:    ${MODE}"
echo "  Mixed prec: bf16"
echo "  Output:     ${OUTPUT_DIR}"
echo "  HF Model:   ${HF_MODEL}"
echo "============================================================"
echo ""

# Verify GPUs
python3 -c "
import torch
n = torch.cuda.device_count()
print(f'GPUs available: {n}')
for i in range(n):
    name = torch.cuda.get_device_name(i)
    mem = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(f'  [{i}] {name} ({mem:.0f} GB)')
assert n >= ${NUM_GPUS}, f'Need ${NUM_GPUS} GPUs but found {n}'
"

# ──── Start auto-uploader in background ────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
bash "${SCRIPT_DIR}/auto_upload.sh" "${OUTPUT_DIR}" "${MODE}" &
UPLOAD_PID=$!
echo "Auto-uploader started (PID: ${UPLOAD_PID})"
echo ""

# ──── Launch training ────
accelerate launch \
    --multi_gpu \
    --num_processes=${NUM_GPUS} \
    --mixed_precision=bf16 \
    $(which lerobot-train) \
    --policy.type=act \
    --dataset.repo_id=${DATASET} \
    --output_dir=${OUTPUT_DIR} \
    --job_name=${JOB_NAME} \
    --batch_size=${BATCH_SIZE} \
    --steps=${STEPS} \
    --save_freq=${SAVE_FREQ} \
    --log_freq=${LOG_FREQ} \
    --optimizer.lr=${LR} \
    --policy.chunk_size=${CHUNK_SIZE} \
    --policy.n_action_steps=${N_ACTION_STEPS} \
    --policy.repo_id=${HF_MODEL} \
    --wandb.enable=true \
    --wandb.project=hackathon \
    ${AUG_FLAGS}

# ──── Cleanup ────
echo ""
echo "Training complete. Waiting for final uploads..."
sleep 30
kill ${UPLOAD_PID} 2>/dev/null || true
wait ${UPLOAD_PID} 2>/dev/null || true

echo ""
echo "============================================================"
echo "  Training complete: ${MODE}"
echo "  Output: ${OUTPUT_DIR}"
echo "  Model:  https://huggingface.co/${HF_MODEL}"
echo "============================================================"
