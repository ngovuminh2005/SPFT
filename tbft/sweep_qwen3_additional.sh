#!/usr/bin/env bash
# Additional TBFT runs on Qwen3-8B (23/12/2026), around its best setting. Same training and evaluation as sweep_math.sh.
# Run: bash sweep_qwen3_additional.sh

MODEL=Qwen/Qwen3-8B-Base

# ---------------------------------------------------------------- machine
GPUS=0,1,2,3                # 1, 2, 4, 8, 16 or 32 GPUs
TOKENS_PER_FORWARD=16384    # lower it if training runs out of memory (does not change the result)
KEEP_CKPT=1                 # 0: delete each checkpoint after its evaluation (about 16 GB each)
WANDB_PROJECT=sft_icml      # empty: log only to metrics.jsonl
OUT=outputs/math

# ---------------------------------------------------------------- sweep (one run per line)
# Best so far: lr 5e-5, beta 0.15, eps_low 0.2 (Avg@16 39.09, Pass@16 63.59 at t = 0.3); lr 3e-5, beta 0.15 scored higher on
# MATH, Minerva and Olympiad (38.53 overall). A token stops training once its log-odds are cap = -ln(1 - eps_low) / beta above
# the base model.
RUNS=(                      # "lr beta eps_low eps_high"
    "5e-5 0.2  0.2  9"      # cap 1.12: tighter than the best run (1.49)
    "5e-5 0.25 0.2  9"      # cap 0.89: tighter still
    "5e-5 0.3  0.2  9"      # cap 0.74: brackets the upper beta boundary at lr 5e-5
    "3e-5 0.2  0.2  9"      # cap 1.12 at lr 3e-5 (stronger on MATH, Minerva and Olympiad at beta 0.15)
    "3e-5 0.25 0.2  9"      # cap 0.89 at lr 3e-5
    "3e-5 0.3  0.2  9"      # cap 0.74 at lr 3e-5 (completes the 2 lr x 6 beta grid)
    "5e-5 0.3  0.36 9"      # cap 1.49: same cap as the best run, 2x stronger pull back to the base model
    "5e-5 0.15 0.2  0.85"   # cap 1.49, c_down 4.10: filters extreme conflicting low-p_ref tokens
)
SEED=2
ALPHA=1

# ---------------------------------------------------------------- training
EPOCHS=1
BATCH_SIZE=256              # global, split over the GPUs
MICRO_BATCH_SIZE=8
MAX_LENGTH=2048
WARMUP=0.1
WEIGHT_DECAY=0.01

# ---------------------------------------------------------------- evaluation
TEMPERATURE=0.3
N_SAMPLES=16

# ================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH"
export CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [[ -s ../wandb_key.txt ]]; then export WANDB_API_KEY=$(tr -d '[:space:]' < ../wandb_key.txt); fi   # else `wandb login`
NUM_GPUS=$(tr ',' '\n' <<< "$GPUS" | wc -l)

PROMPT_FORMAT=chat PROMPT=qwen-boxed       # training prompt, evaluation prompt
if [[ $MODEL == *deepseek* ]]; then PROMPT_FORMAT=deepseek PROMPT=deepseek-math; fi

for RUN in "${RUNS[@]}"; do
    read -r LR BETA EPS_LOW EPS_HIGH <<< "$RUN"
    DIR=$OUT/$(basename "$MODEL")/tbft_lr${LR}_b${BETA}_a${ALPHA}_el${EPS_LOW}_eh${EPS_HIGH}_s$SEED
    EVAL=$DIR/eval_t$TEMPERATURE
    if [[ -f $EVAL/summary.json ]]; then echo "skip $DIR (done)"; continue; fi
    echo "=== $DIR"
    mkdir -p "$DIR"

    # 1. train
    if [[ ! -f $DIR/ckpt/config.json ]]; then
        torchrun --standalone --nproc_per_node="$NUM_GPUS" src/train.py \
            --model "$MODEL" --method tbft --seed "$SEED" --lr "$LR" \
            --tbft_beta "$BETA" --tbft_alpha "$ALPHA" --tbft_eps_low "$EPS_LOW" --tbft_eps_high "$EPS_HIGH" \
            --train_file data/math.parquet --output_dir "$DIR" --cache_dir cache --prompt_format $PROMPT_FORMAT \
            --epochs $EPOCHS --warmup_ratio $WARMUP --weight_decay $WEIGHT_DECAY \
            --batch_size $BATCH_SIZE --micro_batch_size $MICRO_BATCH_SIZE --max_length $MAX_LENGTH \
            --tokens_per_forward $TOKENS_PER_FORWARD --wandb_project "$WANDB_PROJECT" 2>&1 | tee "$DIR/train.log"
    fi

    # 2. evaluate
    python eval/math_eval.py --model "$DIR/ckpt" --output_dir "$EVAL" --prompt $PROMPT \
        --temperature $TEMPERATURE --n $N_SAMPLES 2>&1 | tee "$DIR/eval.log"

    # 3. add the scores to the wandb run of the training
    if [[ -n $WANDB_PROJECT ]]; then python src/wandb_utils.py "$WANDB_PROJECT" "$DIR" "$EVAL"; fi

    if [[ $KEEP_CKPT == 0 ]]; then rm -r "$DIR/ckpt"; fi
done
python results.py "$OUT"
