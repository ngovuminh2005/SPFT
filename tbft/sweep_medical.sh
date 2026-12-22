#!/usr/bin/env bash
# Medical sweep: train on m23k (1 epoch), evaluate on 11 medical question sets.   Run: bash sweep_medical.sh

# ---------------------------------------------------------------- machine
GPUS=0,1,2,3                # 1, 2, 4, 8 or 16 GPUs
TOKENS_PER_FORWARD=16384    # lower it if training runs out of memory (does not change the result)
KEEP_CKPT=1                 # 0: delete each checkpoint after its evaluation (about 14 GB each)
WANDB_PROJECT=sft_icml      # empty: log only to metrics.jsonl
OUT=outputs/medical

# ---------------------------------------------------------------- what to run
MODELS=(meta-llama/Llama-2-7b-hf)   # gated: accept the license on Hugging Face, then `huggingface-cli login`
METHODS=(base tbft prift_mass prift_prob talr idft asft dft eaft sft)
SEEDS=(1 2)

# TBFT grid (every combination is run); the values are the proposal's medical setting
BETAS=(0.15)
ALPHAS=(1)
EPS_LOWS=(0.5)
EPS_HIGHS=(4)

# ---------------------------------------------------------------- training
LR=2e-5
EPOCHS=1
BATCH_SIZE=256              # global, split over the GPUs
MICRO_BATCH_SIZE=16
MAX_LENGTH=1024
WARMUP=0.1
WEIGHT_DECAY=0.01
PROMPT_FORMAT=alpaca        # LLaMA-2 base has no chat template; use chat for Qwen models

# ---------------------------------------------------------------- evaluation
TEMPERATURE=0.3
N_SAMPLES=1

# ================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH"
export CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [[ -s ../wandb_key.txt ]]; then export WANDB_API_KEY=$(tr -d '[:space:]' < ../wandb_key.txt); fi   # else `wandb login`
NUM_GPUS=$(tr ',' '\n' <<< "$GPUS" | wc -l)

run() {  # run <run folder> <method> [extra training arguments]
    local dir=$1 method=$2 ckpt=$1/ckpt; shift 2
    if [[ -f $dir/eval_t$TEMPERATURE/summary.json ]]; then echo "skip $dir (done)"; return; fi
    echo "=== $dir"
    mkdir -p "$dir"
    if [[ $method == base ]]; then
        ckpt=$MODEL
    elif [[ ! -f $ckpt/config.json ]]; then
        torchrun --standalone --nproc_per_node="$NUM_GPUS" src/train.py \
            --model "$MODEL" --method "$method" --seed "$SEED" \
            --train_file data/medical.parquet --output_dir "$dir" --cache_dir cache \
            --lr $LR --epochs $EPOCHS --warmup_ratio $WARMUP --weight_decay $WEIGHT_DECAY \
            --batch_size $BATCH_SIZE --micro_batch_size $MICRO_BATCH_SIZE --max_length $MAX_LENGTH --prompt_format $PROMPT_FORMAT \
            --tokens_per_forward $TOKENS_PER_FORWARD \
            --wandb_project "$WANDB_PROJECT" "$@" 2>&1 | tee "$dir/train.log"
    fi
    python eval/medical_eval.py --model "$ckpt" --output_dir "$dir/eval_t$TEMPERATURE" --data data/medical_eval.json \
        --prompt_format $PROMPT_FORMAT \
        --temperature $TEMPERATURE --n $N_SAMPLES 2>&1 | tee "$dir/eval.log"
    if [[ -n $WANDB_PROJECT ]]; then python src/wandb_utils.py "$WANDB_PROJECT" "$dir" "$dir/eval_t$TEMPERATURE"; fi   # same wandb run
    if [[ $KEEP_CKPT == 0 && $method != base ]]; then rm -r "$dir/ckpt"; fi
}

for MODEL in "${MODELS[@]}"; do
    for METHOD in "${METHODS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            if [[ $METHOD == base ]]; then
                run "$OUT/$(basename "$MODEL")/base" base
            elif [[ $METHOD != tbft ]]; then
                run "$OUT/$(basename "$MODEL")/${METHOD}_s$SEED" "$METHOD"
            else
                for BETA in "${BETAS[@]}"; do for ALPHA in "${ALPHAS[@]}"; do
                for EPS_LOW in "${EPS_LOWS[@]}"; do for EPS_HIGH in "${EPS_HIGHS[@]}"; do
                    run "$OUT/$(basename "$MODEL")/tbft_b${BETA}_a${ALPHA}_el${EPS_LOW}_eh${EPS_HIGH}_s$SEED" tbft \
                        --tbft_beta "$BETA" --tbft_alpha "$ALPHA" --tbft_eps_low "$EPS_LOW" --tbft_eps_high "$EPS_HIGH"
                done; done; done; done
            fi
        done
    done
done
python results.py "$OUT"
