#!/usr/bin/env bash
# DeepSeekMath-7B-Instruct on math (23/12/2026): the untrained model, all baselines, and TBFT.
# Run: bash sweep_deepseek_instruct.sh

MODEL=deepseek-ai/deepseek-math-7b-instruct

# ---------------------------------------------------------------- machine
GPUS=0,1,2,3                # 1, 2, 4, 8, 16 or 32 GPUs
TOKENS_PER_FORWARD=8192     # lower it if training runs out of memory (does not change the result)
KEEP_CKPT=1                 # 0: delete each checkpoint after its evaluation (about 14 GB each)
WANDB_PROJECT=sft_icml      # empty: log only to metrics.jsonl
OUT=outputs/math

# ---------------------------------------------------------------- what to run (one run per line, in this order)
RUNS=(                      # "method", or "tbft lr beta eps_low eps_high"
    "base"                  # no training
    "tbft 5e-5 0.15 0.2  9"     # cap 1.49: best on Qwen3-8B
    "tbft 5e-5 0.2  0.2  9"     # cap 1.12: tighter for an instruct model (SFT drops below base at lr 5e-5)
    "tbft 5e-5 0.25 0.2  9"     # cap 0.89: tighter still
    "tbft 5e-5 0.1  0.2  9"     # cap 2.23: wider cap (best on Qwen2.5-Math-1.5B and 7B)
    "tbft 5e-5 0.3  0.36 9"     # cap 1.49: same cap as 0.15, 2x stronger pull back to the base model
    "tbft 5e-5 0.15 0.2  0.85"  # c_down 4.10: code instruct forgetting cutoff scaled to beta 0.15
    "tbft 5e-5 0.15 0.2  0.28"  # c_down 1.65: raw code instruct eps_high (aggressive low-p_ref cutoff)
    "tbft 3e-5 0.15 0.2  9"     # cap 1.49 at lr 3e-5 (won on Qwen2.5-Math-7B)
    "sft"
    "dft"
    "eaft"
    "idft"
    "talr"
    "prift_prob"
    "prift_mass"
    "asft"                  # last: needs the most memory (a second copy of the model on every GPU)
)
SEED=2
DEFAULT_LR=5e-5
ALPHA=1

# ---------------------------------------------------------------- training
EPOCHS=1
BATCH_SIZE=256              # global, split over the GPUs
MICRO_BATCH_SIZE=8
MAX_LENGTH=2048
WARMUP=0.1
WEIGHT_DECAY=0.01

# ---------------------------------------------------------------- evaluation
BASELINE_TEMPERATURES=(1.0) # untrained model and baselines: the temperature of the PriFT paper
TBFT_TEMPERATURES=(0.3 1.0)
N_SAMPLES=16

# ================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH"
export CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
if [[ -s ../wandb_key.txt ]]; then export WANDB_API_KEY=$(tr -d '[:space:]' < ../wandb_key.txt); fi   # else `wandb login`
NUM_GPUS=$(tr ',' '\n' <<< "$GPUS" | wc -l)

for RUN in "${RUNS[@]}"; do
    read -r METHOD LR BETA EPS_LOW EPS_HIGH <<< "$RUN"
    LR=${LR:-$DEFAULT_LR}
    NAME=${METHOD}_lr${LR}_s$SEED CKPT="" TBFT=() TEMPERATURES=("${BASELINE_TEMPERATURES[@]}")
    if [[ $METHOD == base ]]; then NAME=base CKPT=$MODEL; fi
    if [[ $METHOD == tbft ]]; then
        NAME=tbft_lr${LR}_b${BETA}_a${ALPHA}_el${EPS_LOW}_eh${EPS_HIGH}_s$SEED
        TBFT=(--tbft_beta "$BETA" --tbft_alpha "$ALPHA" --tbft_eps_low "$EPS_LOW" --tbft_eps_high "$EPS_HIGH")
        TEMPERATURES=("${TBFT_TEMPERATURES[@]}")
    fi
    DIR=$OUT/$(basename "$MODEL")/$NAME

    TODO=()
    for T in "${TEMPERATURES[@]}"; do if [[ ! -f $DIR/eval_t$T/summary.json ]]; then TODO+=("$T"); fi; done
    if [[ ${#TODO[@]} == 0 ]]; then echo "skip $DIR (done)"; continue; fi
    echo "=== $DIR"
    mkdir -p "$DIR"

    # 1. train
    if [[ $METHOD != base ]]; then
        CKPT=$DIR/ckpt
        if [[ ! -f $CKPT/config.json ]]; then
            torchrun --standalone --nproc_per_node="$NUM_GPUS" src/train.py \
                --model "$MODEL" --method "$METHOD" --seed "$SEED" --lr "$LR" "${TBFT[@]}" \
                --train_file data/math.parquet --output_dir "$DIR" --cache_dir cache --prompt_format deepseek \
                --epochs $EPOCHS --warmup_ratio $WARMUP --weight_decay $WEIGHT_DECAY \
                --batch_size $BATCH_SIZE --micro_batch_size $MICRO_BATCH_SIZE --max_length $MAX_LENGTH \
                --tokens_per_forward $TOKENS_PER_FORWARD --wandb_project "$WANDB_PROJECT" 2>&1 | tee "$DIR/train.log"
        fi
    fi

    # 2. evaluate, and add the scores to the wandb run of the training
    for T in "${TODO[@]}"; do
        python eval/math_eval.py --model "$CKPT" --output_dir "$DIR/eval_t$T" --prompt deepseek-math \
            --temperature "$T" --n $N_SAMPLES 2>&1 | tee "$DIR/eval_t$T.log"
        if [[ -n $WANDB_PROJECT ]]; then python src/wandb_utils.py "$WANDB_PROJECT" "$DIR" "$DIR/eval_t$T"; fi
    done

    if [[ $KEEP_CKPT == 0 && $METHOD != base ]]; then rm -r "$DIR/ckpt"; fi
done
python results.py "$OUT"
