#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
verl_dir="$(cd "${script_dir}/../.." && pwd)"
repo_root="$(cd "${verl_dir}/.." && pwd)"
source "${verl_dir}/dataset_profiles.sh"
configure_dataset_profile "${verl_dir}" numina

case "${1:-}" in
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h)
        cat <<'HELP'
Usage: bash verl/scripts/rebuttal/run_1gpu.sh [--dry-run]

Run the NuminaMath rebuttal with Qwen2.5-Math-1.5B on one GPU.
Defaults: SEEDS="1 2 3", SPFT_LR=7e-5, SPFT_BETA=0.1.
Select groups with STAGES="seeds controls constant_gate cadft online offline sft_timing lr".
constant_gate trains W = 0.5 * p at each rate in LR_CONTROLS (default "5e-5 1e-4") with the first seed.
cadft trains CADFT for every seed in SEEDS at CADFT_LR (default 5e-5).
spft_seeds trains only SPFT for every seed in SEEDS; dft_seeds does the same for DFT.
sft_timing trains SFT for SFT_TIMING_STEPS (default 30) steps without evaluation.
lr trains DFT at each rate in LR_GRID (default "3e-5 7e-5") with the first seed.
RUN_ROOT sets the directory for logs, per-step metrics and metrics.txt.
The online and offline groups use Math-Verify. The offline group also uses TRL.
PYTHON_BIN defaults to .prefix/readme/bin/python.
HELP
        exit 0
        ;;
esac
if [[ "$#" != 0 ]]; then
    echo "Unexpected argument: $1" >&2
    exit 2
fi

dry_run="${DRY_RUN:-0}"
default_python="${repo_root}/.prefix/readme/bin/python"
export PYTHON_BIN="${PYTHON_BIN:-${default_python}}"
export PYTHONPATH="${verl_dir}:${PYTHONPATH:-}"
model="${MODEL_NAME:-${DATASET_MODEL_NAME}}"
train_file="${TRAIN_FILE:-${DATASET_TRAIN_FILE}}"
validation_file="${VAL_FILE:-${DATASET_VAL_FILE}}"
run_root="${RUN_ROOT:-${repo_root}/outputs/rebuttal/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
run_root="$(realpath -m "${run_root}")"
benchmarks='math500;minerva_math;olympiadbench;aime24;amc23'
helper="${script_dir}/results.py"
read -r -a seeds <<< "${SEEDS:-1 2 3}"
read -r -a stages <<< "${STAGES:-seeds controls online offline}"
read -r -a lr_controls <<< "${LR_CONTROLS:-5e-5 1e-4}"
spft_lr="${SPFT_LR:-7e-5}"
spft_beta="${SPFT_BETA:-0.1}"
main_seed="${seeds[0]}"
epochs="${EPOCHS:-1}"
max_length="${MAX_LENGTH:-2048}"
train_batch="${TRAIN_BATCH_SIZE:-256}"
micro_batch="${MICRO_BATCH_SIZE_PER_GPU:-8}"
online_micro_batch="${ONLINE_MICRO_BATCH_SIZE:-2}"
dpo_micro_batch="${DPO_MICRO_BATCH_SIZE:-2}"
offline_data="${OFFLINE_DATA_DIR:-${verl_dir}/data/offline_math_numina}"
eval_gpu="${EVAL_CUDA_VISIBLE_DEVICES:-0}"

for stage in "${stages[@]}"; do
    case "${stage}" in
        seeds|spft_seeds|dft_seeds|controls|constant_gate|cadft|online|offline|sft_timing|lr) ;;
        *) echo "Unknown stage: ${stage}" >&2; exit 2 ;;
    esac
done
for seed in "${seeds[@]}"; do
    if [[ ! "${seed}" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "Invalid seed: ${seed}" >&2
        exit 2
    fi
done

if [[ "${dry_run}" == 0 ]]; then
    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "Python environment is missing: ${PYTHON_BIN}" >&2
        exit 1
    fi
    "${PYTHON_BIN}" -c 'import sys, torch; sys.exit(None if torch.cuda.is_available() else "CUDA is required to run the rebuttal")'
    mkdir -p "${run_root}"
fi

run() {
    if [[ "${dry_run}" == 1 ]]; then
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

report() {
    run "${PYTHON_BIN}" "${helper}" report --root "${run_root}" --model "${model}" --benchmarks "${benchmarks}"
}

report_on_failure() {
    local status=$?
    if [[ "${status}" != 0 && -d "${run_root}" ]]; then
        report || true
    fi
    return "${status}"
}

if [[ "${dry_run}" == 0 ]]; then
    trap report_on_failure EXIT
fi

logged() {
    local log="$1"
    shift
    if [[ "${dry_run}" == 1 ]]; then
        run "$@"
    else
        mkdir -p "$(dirname "${log}")"
        printf '%q ' "$@" > "${log}.command"
        printf '\n' >> "${log}.command"
        "$@" 2>&1 | tee "${log}"
    fi
}

train_logged() {
    local folder="$1"
    shift
    local start="$SECONDS" command
    if [[ "${dry_run}" == 0 && -e "${folder}/train.log" ]]; then
        printf -v command '%q ' "$@"
        if [[ -f "${folder}/train_wall_seconds.txt" && -f "${folder}/train.log.command" \
            && "$(<"${folder}/train.log.command")" == "${command}" ]]; then
            echo "Reusing completed training in ${folder}"
            return
        fi
        echo "Incomplete or different training in ${folder}. Choose another RUN_ROOT." >&2
        return 2
    fi
    logged "${folder}/train.log" "$@"
    if [[ "${dry_run}" == 0 ]]; then
        printf '%s\n' "$((SECONDS - start))" > "${folder}/train_wall_seconds.txt"
    fi
}

evaluate() {
    local checkpoint="$1" folder="$2" command
    local -a eval_command=(
        env DATASET=numina MODEL_NAME_OR_PATH="${checkpoint}"
        OUTPUT_DIR="${folder}/eval" EVAL_DATA_GROUPS="${benchmarks}" EVAL_SPLIT=test
        EVAL_PROMPT_TYPE=qwen-boxed EVAL_N_SAMPLING=16 EVAL_TEMPERATURE=1 EVAL_TOP_P=1
        EVAL_NUM_TEST_SAMPLE=-1 EVAL_START=0 EVAL_END=-1 EVAL_CUDA_VISIBLE_DEVICES="${eval_gpu}"
        bash "${verl_dir}/eval_dft.sh"
    )
    local -a verify=("${PYTHON_BIN}" "${helper}" check-eval
        --summary "${folder}/eval/eval_metrics_summary.json" --benchmarks "${benchmarks}")
    if [[ "${dry_run}" == 0 && -f "${folder}/eval.log.command" ]]; then
        printf -v command '%q ' "${eval_command[@]}"
        if [[ "$(<"${folder}/eval.log.command")" != "${command}" ]]; then
            echo "Evaluation settings have changed in ${folder}. Choose another RUN_ROOT." >&2
            return 2
        fi
        if "${verify[@]}" 2>/dev/null; then
            echo "Reusing completed evaluation in ${folder}"
            return
        fi
    fi
    logged "${folder}/eval.log" "${eval_command[@]}"
    run "${verify[@]}"
}

latest_checkpoint() {
    find "$1" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' | sort -V | tail -n 1
}

train_supervised() {
    local name="$1" seed="$2" mode="$3" lr="$4" scale="$5" data="$6" max_steps="${7:-}"
    local folder="${run_root}/${name}/seed-${seed}" checkpoint
    local -a step_limit=()
    # Added only when set, so earlier runs keep their recorded commands and are reused.
    [[ -n "${max_steps}" ]] && step_limit=(TOTAL_TRAINING_STEPS="${max_steps}")
    echo "${name} seed=${seed} lr=${lr} beta=${spft_beta} dft_weight_scale=${scale} max_steps=${max_steps:-all}"
    train_logged "${folder}" env "${step_limit[@]}" DATASET=numina MODEL_NAME="${model}" TRAIN_FILE="${data}" \
        VAL_FILE="${validation_file}" EXPERIMENT_NAME="rebuttal-${name}" SAVE_PATH="${folder}/checkpoints" \
        DEBUG_MUON_LOG_FILE="${folder}/optimizer_debug.log" EPOCHS="${epochs}" TOTAL_EPOCHS="${epochs}" SEED="${seed}" \
        TRAIN_BATCH_SIZE="${train_batch}" MICRO_BATCH_SIZE_PER_GPU="${micro_batch}" MAX_LENGTH="${max_length}" \
        WARMUP_STEPS_RATIO=0.1 LR_SCHEDULER=cosine LORA_RANK=0 \
        OPTIM_NAME=adamw OPTIM_LR="${lr}" OPTIM_BETA1=0.9 OPTIM_BETA2=0.95 OPTIM_WEIGHT_DECAY=0.01 \
        LOSS_MODE="${mode}" DFT_WEIGHT_SCALE="${scale}" SPFT_LAMBDA="${spft_beta}" \
        SPFT_REFERENCE_CPU_OFFLOAD=false USE_REMOVE_PADDING=true \
        STEP_METRICS_PATH="${folder}/steps.jsonl" TRAIN_LOGGERS='[console]' WANDB_MODE=disabled \
        SAVE_FREQ=-1 TEST_FREQ=-1 RUN_EVAL=0 DRY_RUN=0 bash "${verl_dir}/train_dft_1gpu.sh"
    # Step-limited runs only measure cost.
    [[ -n "${max_steps}" ]] && return
    checkpoint="${folder}/checkpoints/<latest>"
    if [[ "${dry_run}" == 0 ]]; then
        checkpoint="$(latest_checkpoint "${folder}/checkpoints")"
        [[ -n "${checkpoint}" && -f "${checkpoint}/config.json" ]]
    fi
    evaluate "${checkpoint}" "${folder}"
}

train_online() {
    local name="$1" advantage="$2" responses="$3"
    local folder="${run_root}/${name}/seed-${main_seed}" checkpoint
    train_logged "${folder}" "${PYTHON_BIN}" -m verl.trainer.main_ppo \
        "algorithm.adv_estimator=${advantage}" algorithm.use_kl_in_reward=false \
        "data.train_files=${train_file}" "data.val_files=${validation_file}" \
        "+data.seed=${main_seed}" "data.train_batch_size=${train_batch}" \
        data.max_prompt_length=1024 "data.max_response_length=${max_length}" data.filter_overlong_prompts=true \
        "actor_rollout_ref.model.path=${model}" actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 actor_rollout_ref.actor.ppo_mini_batch_size=32 \
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${online_micro_batch}" \
        actor_rollout_ref.actor.checkpoint.save_contents='[hf_model]' \
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        "actor_rollout_ref.rollout.n=${responses}" actor_rollout_ref.rollout.temperature=1 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${online_micro_batch}" \
        "critic.model.path=${model}" "critic.ppo_micro_batch_size_per_gpu=${online_micro_batch}" \
        reward_model.enable=false trainer.val_before_train=false trainer.test_freq=-1 \
        trainer.logger='[console]' trainer.n_gpus_per_node=1 trainer.nnodes=1 \
        trainer.resume_mode=disable trainer.save_freq=1000000000 "trainer.total_epochs=${epochs}" \
        "trainer.default_local_dir=${folder}/checkpoints"
    checkpoint="${folder}/checkpoints/<latest>/actor/huggingface"
    if [[ "${dry_run}" == 0 ]]; then
        checkpoint="$(latest_checkpoint "${folder}/checkpoints")/actor/huggingface"
        [[ -f "${checkpoint}/config.json" ]]
    fi
    evaluate "${checkpoint}" "${folder}"
}

train_dpo() {
    local name="$1" base="$2" pairs="$3"
    local folder="${run_root}/${name}/seed-${main_seed}"
    train_logged "${folder}" "${PYTHON_BIN}" "${helper}" dpo --pairs "${pairs}" \
        --model "${base}" --output "${folder}/model" --seed "${main_seed}" \
        --beta "${DPO_BETA:-0.1}" --micro-batch "${dpo_micro_batch}" --max-length "${max_length}" --epochs "${epochs}"
    evaluate "${folder}/model" "${folder}"
}

echo "Output directory: ${run_root}"
run bash "${verl_dir}/prepare_all_datasets.sh"
# Record the matched protocol and exact train/test overlap before the first evaluation.
logged "${run_root}/dataset-audit.log" "${PYTHON_BIN}" "${helper}" audit \
    --train "${train_file}" --validation "${validation_file}" --eval-dir "${repo_root}/math_evaluation" \
    --benchmarks "${benchmarks}" --output "${run_root}/dataset_audit.json"
if [[ "${dry_run}" == 0 ]]; then
    "${PYTHON_BIN}" - <<'PY' > "${run_root}/hardware.txt"
import platform
import torch
print(platform.platform())
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
PY
fi

report

# Run these groups in priority order regardless of the order in STAGES.
if [[ " ${stages[*]} " == *" seeds "* ]]; then
    for seed in "${seeds[@]}"; do
        train_supervised spft "${seed}" spft "${spft_lr}" 1 "${train_file}"
        train_supervised dft "${seed}" dft "${spft_lr}" 1 "${train_file}"
        report
    done
fi

if [[ " ${stages[*]} " == *" controls "* ]]; then
    if [[ " ${stages[*]} " != *" seeds "* ]]; then
        train_supervised spft "${main_seed}" spft "${spft_lr}" 1 "${train_file}"
        train_supervised dft "${main_seed}" dft "${spft_lr}" 1 "${train_file}"
    fi
    # DFT at scale 1 equals the scale-matched 2 * (0.5 * p) control.
    train_supervised constant_gate "${main_seed}" dft "${spft_lr}" 0.5 "${train_file}"
    train_supervised frozen_reference "${main_seed}" frozen_reference "${spft_lr}" 1 "${train_file}"
    for lr in "${lr_controls[@]}"; do
        train_supervised "spft_lr_${lr}" "${main_seed}" spft "${lr}" 1 "${train_file}"
        train_supervised "dft_lr_${lr}" "${main_seed}" dft "${lr}" 1 "${train_file}"
        train_supervised "constant_gate_lr_${lr}" "${main_seed}" dft "${lr}" 0.5 "${train_file}"
    done
fi

if [[ " ${stages[*]} " == *" constant_gate "* ]]; then
    # Constant-gate variant W = 0.5 * p at each rate in LR_CONTROLS, first seed only.
    for lr in "${lr_controls[@]}"; do
        train_supervised "constant_gate_lr_${lr}" "${main_seed}" dft "${lr}" 0.5 "${train_file}"
    done
    report
fi

if [[ " ${stages[*]} " == *" cadft "* ]]; then
    # CADFT (Zhou et al., 2026) with the paper's settings: beta = 1, eps = 1e-6. Delayed rewriting starts
    # only after 3000 steps, so it never triggers in this 390-step run and is not implemented.
    for seed in "${seeds[@]}"; do
        train_supervised cadft "${seed}" cadft "${CADFT_LR:-5e-5}" 1 "${train_file}"
        report
    done
fi

if [[ " ${stages[*]} " == *" spft_seeds "* ]]; then
    for seed in "${seeds[@]}"; do
        train_supervised spft "${seed}" spft "${spft_lr}" 1 "${train_file}"
        report
    done
fi

if [[ " ${stages[*]} " == *" dft_seeds "* ]]; then
    for seed in "${seeds[@]}"; do
        train_supervised dft "${seed}" dft "${spft_lr}" 1 "${train_file}"
        report
    done
fi

if [[ " ${stages[*]} " == *" sft_timing "* ]]; then
    train_supervised sft_timing "${main_seed}" sft "${spft_lr}" 1 "${train_file}" "${SFT_TIMING_STEPS:-30}"
fi

if [[ " ${stages[*]} " == *" lr "* ]]; then
    read -r -a lr_grid <<< "${LR_GRID:-3e-5 7e-5}"
    for lr in "${lr_grid[@]}"; do
        if [[ "${lr}" == "${spft_lr}" ]]; then
            # Same command as the seeds group, so a finished DFT run is reused.
            train_supervised dft "${main_seed}" dft "${lr}" 1 "${train_file}"
        else
            train_supervised "dft_lr_${lr}" "${main_seed}" dft "${lr}" 1 "${train_file}"
        fi
    done
    report
fi

if [[ " ${stages[*]} " == *" controls "* || " ${stages[*]} " == *" offline "* ]]; then
    train_supervised sft "${main_seed}" sft "${spft_lr}" 1 "${train_file}"
fi
report

if [[ " ${stages[*]} " == *" online "* ]]; then
    # Matched online prompt pool with Numina's Math-Verify outcome reward.
    run "${PYTHON_BIN}" -c 'import math_verify'
    train_online ppo gae 1
    train_online grpo grpo 4
    report
fi

if [[ " ${stages[*]} " == *" offline "* ]]; then
    run "${PYTHON_BIN}" -c 'import math_verify, trl'
    logged "${run_root}/offline_rollouts.log" env HF_MODEL="${model}" \
        SOURCE_FILE="${train_file}" OUTPUT_DIR="${offline_data}" bash "${verl_dir}/scripts/offline_math/generate_data.sh"
    train_supervised dft_offline "${main_seed}" dft "${spft_lr}" 1 "${offline_data}/train.parquet"
    train_supervised rft "${main_seed}" sft "${spft_lr}" 1 "${offline_data}/train.parquet"
    pairs_file="${run_root}/preference_pairs.jsonl"
    run "${PYTHON_BIN}" "${helper}" pairs --accepted "${offline_data}/train.parquet" \
        --generations "${offline_data}/generations.jsonl" --output "${pairs_file}" --limit 100000
    train_dpo dpo_direct "${model}" "${pairs_file}"
    sft_checkpoint="${run_root}/sft/seed-${main_seed}/checkpoints/<latest>"
    if [[ "${dry_run}" == 0 ]]; then
        sft_checkpoint="$(latest_checkpoint "${run_root}/sft/seed-${main_seed}/checkpoints")"
    fi
    train_dpo dpo_after_sft "${sft_checkpoint}" "${pairs_file}"
fi

report
