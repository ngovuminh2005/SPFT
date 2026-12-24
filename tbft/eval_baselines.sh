#!/usr/bin/env bash
# Evaluate already-trained baseline checkpoints and log results to Weights & Biases.
#
# Examples:
#   GPUS=0,1,2,3 bash eval_baselines.sh                          # all baseline ckpts under outputs/math at t=1.0
#   GPUS=0,1,2,3 TASK=math ROOTS="outputs/math/Qwen3-8B-Base outputs/math/Qwen2.5-Math-7B" bash eval_baselines.sh
#   GPUS=0,1 TASK=code TEMPERATURES="0.3" N_SAMPLES=10 bash eval_baselines.sh
#   GPUS=0 TASK=medical TEMPERATURES="0.3" N_SAMPLES=1 bash eval_baselines.sh
#   bash eval_baselines.sh --dry-run                             # preview without running GPU

# ---------------------------------------------------------------- machine & defaults (override via env)
GPUS=${GPUS:-0}
TASK=${TASK:-math}                       # math | code | medical
ROOTS=${ROOTS:-outputs/$TASK}            # space-separated root directories to scan
WANDB_PROJECT=${WANDB_PROJECT-sft_icml}  # empty string disables W&B upload
BASELINES_ONLY=${BASELINES_ONLY:-1}      # 1: skip tbft runs; 0: evaluate every discovered ckpt

# Task-specific evaluation defaults (matching PriFT / TBFT paper protocols)
if [[ -z ${TEMPERATURES:-} ]]; then
    if [[ $TASK == math ]]; then TEMPERATURES="1.0"; else TEMPERATURES="0.3"; fi
fi
if [[ -z ${N_SAMPLES:-} ]]; then
    case $TASK in
        math) N_SAMPLES=16 ;;
        code) N_SAMPLES=10 ;;
        medical) N_SAMPLES=1 ;;
    esac
fi

# ================================================================
set -euo pipefail
cd "$(dirname "$0")"
if [[ -d "$PWD/env/bin" ]]; then export PATH="$PWD/env/bin:$PATH";
elif [[ -d "$PWD/../env/bin" ]]; then export PATH="$PWD/../env/bin:$PATH"; fi

export CUDA_VISIBLE_DEVICES=$GPUS
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
if [[ -s ../wandb_key.txt && -z ${WANDB_API_KEY:-} ]]; then
    export WANDB_API_KEY=$(tr -d '[:space:]' < ../wandb_key.txt)
fi

EXTRA_FLAGS=()
if [[ $BASELINES_ONLY == 1 ]]; then EXTRA_FLAGS+=(--baselines-only); fi
if [[ " $* " != *" --ckpts "* && " $* " != *" --roots "* ]]; then
    # shellcheck disable=SC2206
    ROOT_ARR=($ROOTS)
    EXTRA_FLAGS+=(--roots "${ROOT_ARR[@]}")
fi

# shellcheck disable=SC2086
python eval_baselines.py \
    --task "$TASK" \
    --temperatures $TEMPERATURES \
    --n "$N_SAMPLES" \
    --wandb-project "$WANDB_PROJECT" \
    "${EXTRA_FLAGS[@]}" \
    "$@"
