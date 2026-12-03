#!/usr/bin/env bash

# Shared dataset contract for DFT, SPFT and upstream PSFT launchers.
# The numina profile exposes prompt, extra_info.question/answer and
# reward_model. PSFT uses the normalized numina_psft parquet paths; DFT/SPFT
# use numina_cot directly. offline_math is the rejection-sampling variant.

# Benchmarks reported in the DFT/SPFT papers; every launcher evaluates on all of them.
PAPER_EVAL_GROUPS="math500;minerva_math;olympiadbench;aime24;amc23"

configure_dataset_profile() {
    local script_dir="$1"
    local requested="${2:-${DATASET:-}}"

    if [[ -z "${requested}" ]]; then
        case "${TASK:-}" in
            math) requested="numina" ;;
            offline_math) requested="offline_math" ;;
            *) requested="numina" ;;
        esac
    fi

    case "${requested}" in
        math|numina)
            DATASET="numina"
            TASK="math"
            DATASET_MODEL_NAME="Qwen/Qwen2.5-Math-1.5B"
            DATASET_TRAIN_FILE="${script_dir}/data/numina_cot/train.parquet"
            DATASET_VAL_FILE="${script_dir}/data/math500/test.parquet"
            DATASET_PSFT_TRAIN_FILE="${script_dir}/data/numina_psft/train.parquet"
            DATASET_PSFT_VAL_FILE="${script_dir}/data/numina_psft/test.parquet"
            DATASET_EVAL_GROUPS="${PAPER_EVAL_GROUPS}"
            DATASET_PREPARE_SCRIPT="${script_dir}/prepare_numina_psft.sh"
            DATASET_PROJECT_NAME="DFT_log"
            DATASET_EXPERIMENT_NAME="muon-lora"
            ;;
        offline_math)
            # Rejection-sampling workflow built from the Numina profile.
            DATASET="offline_math"
            TASK="offline_math"
            DATASET_MODEL_NAME="Qwen/Qwen2.5-Math-1.5B"
            DATASET_TRAIN_FILE="${script_dir}/data/offline_math/train.parquet"
            DATASET_VAL_FILE="${script_dir}/data/math500/test.parquet"
            DATASET_PSFT_TRAIN_FILE="${DATASET_TRAIN_FILE}"
            DATASET_PSFT_VAL_FILE="${DATASET_VAL_FILE}"
            DATASET_EVAL_GROUPS="${PAPER_EVAL_GROUPS}"
            DATASET_PREPARE_SCRIPT="${script_dir}/scripts/offline_math/generate_data.sh"
            DATASET_PROJECT_NAME="DFT_offline_math"
            DATASET_EXPERIMENT_NAME="dft-offline-math-qwen2.5-math-1.5b"
            ;;
        *)
            echo "Unknown DATASET=${requested}; expected numina or offline_math" >&2
            return 2
            ;;
    esac

    DATASET_TRAIN_PROMPT_KEY="extra_info"
    DATASET_TRAIN_RESPONSE_KEY="extra_info"
    DATASET_TRAIN_PROMPT_DICT_KEYS="['question']"
    DATASET_TRAIN_RESPONSE_DICT_KEYS="['answer']"
    DATASET_TRAIN_BATCH_SIZE="256"
    DATASET_MICRO_BATCH_SIZE_PER_GPU="8"
    DATASET_MICRO_BATCH_SIZE_PER_GPU_8GPU="4"
    DATASET_MAX_LENGTH="2048"
    DATASET_WARMUP_STEPS_RATIO="0.1"
    DATASET_TASK_EVAL="math"
    export DATASET TASK DATASET_MODEL_NAME DATASET_TRAIN_FILE DATASET_VAL_FILE
    export DATASET_PSFT_TRAIN_FILE DATASET_PSFT_VAL_FILE DATASET_EVAL_GROUPS
    export DATASET_PREPARE_SCRIPT DATASET_PROJECT_NAME DATASET_EXPERIMENT_NAME
    export DATASET_TRAIN_PROMPT_KEY DATASET_TRAIN_RESPONSE_KEY
    export DATASET_TRAIN_PROMPT_DICT_KEYS DATASET_TRAIN_RESPONSE_DICT_KEYS
    export DATASET_TRAIN_BATCH_SIZE DATASET_MICRO_BATCH_SIZE_PER_GPU
    export DATASET_MICRO_BATCH_SIZE_PER_GPU_8GPU
    export DATASET_MAX_LENGTH DATASET_WARMUP_STEPS_RATIO DATASET_TASK_EVAL
}
