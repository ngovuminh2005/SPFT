#!/usr/bin/env bash
# TBFT sweep on math: train on NuminaMath-CoT 100k (1 epoch), then evaluate on five math sets.
# Run: bash sweep_math.sh <model>     e.g. Qwen/Qwen2.5-Math-7B, Qwen/Qwen3-8B-Base, deepseek-ai/deepseek-math-7b-instruct

MODEL=${1:?usage: bash sweep_math.sh <model>}

# ---------------------------------------------------------------- machine
GPUS=0,1,2,3                # 1, 2, 4, 8, 16 or 32 GPUs
TOKENS_PER_FORWARD=16384    # lower it if training runs out of memory (does not change the result)
KEEP_CKPT=1                 # 0: delete each checkpoint after its evaluation (about 16 GB each)
WANDB_PROJECT=sft_icml      # empty: log only to metrics.jsonl
OUT=outputs/math

# ---------------------------------------------------------------- sweep (every combination is run)
SEEDS=(2)
LRS=(5e-5 3e-5)             # best on Qwen2.5-Math-1.5B: lr 5e-5, beta 0.1; second: lr 3e-5, beta 0.1
BETAS=(0.1 0.07 0.15)       # the best value first, then one below and one above
ALPHAS=(1)
EPS_LOWS=(0.2)
EPS_HIGHS=(9)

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

for SEED in "${SEEDS[@]}"; do
for LR in "${LRS[@]}"; do
for BETA in "${BETAS[@]}"; do
for ALPHA in "${ALPHAS[@]}"; do
for EPS_LOW in "${EPS_LOWS[@]}"; do
for EPS_HIGH in "${EPS_HIGHS[@]}"; do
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
done; done; done; done; done; done
python results.py "$OUT"
