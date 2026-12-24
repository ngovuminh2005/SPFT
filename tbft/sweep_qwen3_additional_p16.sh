#!/usr/bin/env bash
# Additional TBFT sweep on Qwen3-8B-Base for pass@16 (NuminaMath-CoT 100k, 1 epoch): 20 runs in 4 waves, evaluated at t = 0.3 and 0.5.
# Run: bash sweep_qwen3_additional_p16.sh

MODEL=Qwen/Qwen3-8B-Base

# ---------------------------------------------------------------- machine
GPUS=0,1,2,3                # 1, 2, 4, 8, 16 or 32 GPUs
TOKENS_PER_FORWARD=8192     # lower it if training runs out of memory (does not change the result)
KEEP_CKPT=1                 # 0: delete each checkpoint after its evaluation (about 16 GB each)
WANDB_PROJECT=sft_icml      # empty: log only to metrics.jsonl
OUT=outputs/math

# ---------------------------------------------------------------- runs ("lr beta alpha eps_low eps_high weight_decay seed")
# Runs all 20 as is. To go wave by wave, comment out the later waves, and after Wave 1 replace the anchor
# (3e-5 0.35) in Waves 2-4 by the best (lr, beta) of Wave 1.
RUNS=(
    # Wave 1: larger beta, smaller lr
    "3e-5 0.35 1    0.2  9    0.01 2"
    "3e-5 0.45 1    0.2  9    0.01 2"
    "3e-5 0.60 1    0.2  9    0.01 2"
    "2e-5 0.25 1    0.2  9    0.01 2"
    "2e-5 0.35 1    0.2  9    0.01 2"
    "2e-5 0.50 1    0.2  9    0.01 2"
    # Wave 2: eps_high and alpha around the anchor
    "3e-5 0.35 1    0.2  0.60 0.01 2"
    "3e-5 0.35 1    0.2  0.35 0.01 2"
    "3e-5 0.35 1    0.2  0.20 0.01 2"
    "3e-5 0.35 0.5  0.2  9    0.01 2"
    "3e-5 0.35 0.75 0.2  9    0.01 2"
    "3e-5 0.35 1.3  0.2  9    0.01 2"
    # Wave 3: alpha with eps_high, smaller eps_low, smaller lr, larger weight decay
    "3e-5   0.35 0.75 0.2  0.35 0.01 2"
    "3e-5   0.35 1    0.15 9    0.01 2"
    "3e-5   0.35 1    0.10 9    0.01 2"
    "1.5e-5 0.35 1    0.2  9    0.01 2"
    "2e-5   0.35 0.75 0.15 0.35 0.05 2"
    # Wave 4: local refinement, and a second seed
    "2e-5 0.40 0.75 0.2  0.35 0.01 2"
    "3e-5 0.40 0.75 0.15 0.35 0.01 2"
    "3e-5 0.35 0.75 0.2  0.35 0.01 3"
)

# ---------------------------------------------------------------- training
EPOCHS=1
BATCH_SIZE=256              # global, split over the GPUs
MICRO_BATCH_SIZE=8
MAX_LENGTH=2048
WARMUP=0.1

# ---------------------------------------------------------------- evaluation
TEMPERATURES=(0.3 0.5)      # a run is done when it has both
N_SAMPLES=16

# ================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH"
export CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [[ -s ../wandb_key.txt ]]; then export WANDB_API_KEY=$(tr -d '[:space:]' < ../wandb_key.txt); fi   # else `wandb login`
NUM_GPUS=$(tr ',' '\n' <<< "$GPUS" | wc -l)

for RUN in "${RUNS[@]}"; do
    read -r LR BETA ALPHA EPS_LOW EPS_HIGH WEIGHT_DECAY SEED <<< "$RUN"
    NAME=tbft_lr${LR}_b${BETA}_a${ALPHA}_el${EPS_LOW}_eh${EPS_HIGH}_s${SEED}
    if [[ $WEIGHT_DECAY != 0.01 ]]; then NAME+=_wd${WEIGHT_DECAY}; fi
    DIR=$OUT/$(basename "$MODEL")/$NAME

    TODO=()
    for T in "${TEMPERATURES[@]}"; do if [[ ! -f $DIR/eval_t$T/summary.json ]]; then TODO+=("$T"); fi; done
    if [[ ${#TODO[@]} == 0 ]]; then echo "skip $DIR (done)"; continue; fi
    echo "=== $DIR"
    mkdir -p "$DIR"

    # 1. train
    if [[ ! -f $DIR/ckpt/config.json ]]; then
        torchrun --standalone --nproc_per_node="$NUM_GPUS" src/train.py \
            --model "$MODEL" --method tbft --seed "$SEED" --lr "$LR" \
            --tbft_beta "$BETA" --tbft_alpha "$ALPHA" --tbft_eps_low "$EPS_LOW" --tbft_eps_high "$EPS_HIGH" \
            --train_file data/math.parquet --output_dir "$DIR" --cache_dir cache --prompt_format chat \
            --epochs $EPOCHS --warmup_ratio $WARMUP --weight_decay "$WEIGHT_DECAY" \
            --batch_size $BATCH_SIZE --micro_batch_size $MICRO_BATCH_SIZE --max_length $MAX_LENGTH \
            --tokens_per_forward $TOKENS_PER_FORWARD --wandb_project "$WANDB_PROJECT" 2>&1 | tee "$DIR/train.log"
    fi

    # 2. evaluate, and add the scores to the wandb run of the training
    for T in "${TODO[@]}"; do
        python eval/math_eval.py --model "$DIR/ckpt" --output_dir "$DIR/eval_t$T" --prompt qwen-boxed \
            --temperature "$T" --n $N_SAMPLES 2>&1 | tee "$DIR/eval_t$T.log"
        if [[ -n $WANDB_PROJECT ]]; then python src/wandb_utils.py "$WANDB_PROJECT" "$DIR" "$DIR/eval_t$T"; fi
    done

    if [[ $KEEP_CKPT == 0 ]]; then rm -r "$DIR/ckpt"; fi
done
python results.py "$OUT"
