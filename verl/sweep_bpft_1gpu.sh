#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_idx="${RUN_IDX_START:-0}"
bpft_save_freq="${BPFT_SAVE_FREQ:-${SAVE_FREQ:--1}}"
dataset="${DATASET:-numina}"
source "${script_dir}/dataset_profiles.sh"
configure_dataset_profile "${script_dir}" "${dataset}"
dataset="${DATASET}"
epochs_list="1"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-Math-1.5B}"
PROJECT_NAME="${PROJECT_NAME:-bpft}"

# beta must be 1/m: 1 = logistic kappa-BPFT, 0.5 = square-root (recommended).
for epochs in ${epochs_list}; do
for bpft_beta in ${BPFT_BETAS:-0.5}; do
for bpft_kappa in ${BPFT_KAPPAS:-0.5}; do
    for optim_lr in ${OPTIM_LRS:-5e-5}; do
        for weight_decay in ${OPTIM_WEIGHT_DECAYS:-0.01}; do
            run_idx=$((run_idx + 1))
            experiment_name="${dataset}-bpft_${run_idx}_${epochs}ep_adamw_lr${optim_lr}_beta${bpft_beta}_kappa${bpft_kappa}"

            echo "Starting ${experiment_name}:"
            echo "  OPTIM_NAME=adamw OPTIM_LR=${optim_lr} OPTIM_WEIGHT_DECAY=${weight_decay}"
            echo "  BPFT_BETA=${bpft_beta} BPFT_KAPPA=${bpft_kappa} SAVE_FREQ=${bpft_save_freq}"

            PROJECT_NAME="${PROJECT_NAME}" \
            EXPERIMENT_NAME="${experiment_name}" \
            DATASET="${dataset}" \
            MODEL_NAME="${MODEL_NAME}" \
            LOSS_MODE=bpft \
            OPTIM_NAME=adamw \
            OPTIM_LR="${optim_lr}" \
            OPTIM_WEIGHT_DECAY="${weight_decay}" \
            BPFT_BETA="${bpft_beta}" \
            BPFT_KAPPA="${bpft_kappa}" \
            EPOCHS="${epochs}" TOTAL_EPOCHS="${epochs}" \
            SAVE_FREQ="${bpft_save_freq}" \
            bash "${script_dir}/train_bpft_1gpu.sh"
done
done
done
done
done
