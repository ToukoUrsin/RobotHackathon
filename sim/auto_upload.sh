#!/bin/bash
# ============================================================
# Auto-upload ACT checkpoints to HuggingFace
# ============================================================
# Watches for new checkpoint directories and uploads them.
# Specifically uploads 20K and 50K step checkpoints.
#
# Usage: bash auto_upload.sh <output_dir> <mode>
#   output_dir: training output directory (e.g., outputs/act_pick_noaug)
#   mode:       noaug or aug
# ============================================================
set -euo pipefail

OUTPUT_DIR="${1:?Usage: auto_upload.sh <output_dir> <mode>}"
MODE="${2:?Usage: auto_upload.sh <output_dir> <mode>}"
HF_USER="Oiki123"

# Which checkpoints to upload and their HF repo names
declare -A TARGETS
TARGETS[020000]="${HF_USER}/act_pick_${MODE}_20k"
TARGETS[050000]="${HF_USER}/act_pick_${MODE}_50k"

UPLOADED=""
CKPT_BASE="${OUTPUT_DIR}/checkpoints"

echo "[auto-upload] Watching: ${CKPT_BASE}/"
echo "[auto-upload] Targets:"
for step in "${!TARGETS[@]}"; do
    echo "  step ${step} → ${TARGETS[$step]}"
done

while true; do
    for step in "${!TARGETS[@]}"; do
        # Check if already uploaded
        if [[ "$UPLOADED" == *"$step"* ]]; then
            continue
        fi

        # Look for the pretrained_model directory
        ckpt_dir="${CKPT_BASE}/${step}/pretrained_model"
        if [ ! -d "$ckpt_dir" ]; then
            continue
        fi

        # Wait a moment for files to finish writing
        sleep 30

        repo="${TARGETS[$step]}"
        echo "[auto-upload] $(date '+%H:%M:%S') Uploading step ${step} → ${repo}"

        if huggingface-cli upload "$repo" "$ckpt_dir" --repo-type model; then
            UPLOADED="${UPLOADED} ${step}"
            echo "[auto-upload] $(date '+%H:%M:%S') Success: ${repo}"
        else
            echo "[auto-upload] $(date '+%H:%M:%S') FAILED: ${repo} (will retry)"
        fi
    done

    # Exit if all targets uploaded
    all_done=true
    for step in "${!TARGETS[@]}"; do
        if [[ "$UPLOADED" != *"$step"* ]]; then
            all_done=false
            break
        fi
    done
    if $all_done; then
        echo "[auto-upload] All checkpoints uploaded. Exiting."
        exit 0
    fi

    sleep 120  # Check every 2 minutes
done
