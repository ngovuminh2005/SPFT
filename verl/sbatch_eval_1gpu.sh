#!/usr/bin/env bash
# Evaluate a trained checkpoint on the DFT math benchmarks on one GPU:
#   MODEL_NAME_OR_PATH=/path/to/global_step_390 sbatch verl/sbatch_eval_1gpu.sh
# Optional: EVAL_DATA_GROUPS='minerva_math;aime24' OUTPUT_DIR=/path/to/eval_dir
#SBATCH --job-name=dft_eval
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/home/minhnv/SPFT/logs/%x-%j.out
set -euo pipefail

repo_root=/home/minhnv/SPFT
: "${MODEL_NAME_OR_PATH:?set MODEL_NAME_OR_PATH to a checkpoint directory}"
export PYTHON_BIN="${PYTHON_BIN:-${repo_root}/.prefix/readme/bin/python}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
# Multiprocessing temp dirs fail to unlink on NFS; keep TMPDIR node-local.
export TMPDIR="$(mktemp -d "/dev/shm/${USER}_eval_${SLURM_JOB_ID:-local}.XXXX")"
trap 'rm -rf "${TMPDIR}"' EXIT

# Same benchmark set and sampling as the DFT/rebuttal evaluation.
export MODEL_NAME_OR_PATH
source "${repo_root}/verl/dataset_profiles.sh"
export EVAL_DATA_GROUPS="${EVAL_DATA_GROUPS:-${PAPER_EVAL_GROUPS}}"
export EVAL_PROMPT_TYPE="${EVAL_PROMPT_TYPE:-qwen-boxed}"
export EVAL_N_SAMPLING="${EVAL_N_SAMPLING:-16}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1}"
export EVAL_TOP_P="${EVAL_TOP_P:-1}"
export EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-0}"  # what the training job's eval used
export OUTPUT_DIR="${OUTPUT_DIR:-${MODEL_NAME_OR_PATH}/math_eval_${EVAL_PROMPT_TYPE}_n${EVAL_N_SAMPLING}_t${EVAL_TEMPERATURE}}"

echo "Job ${SLURM_JOB_ID:-local} on $(hostname): ${MODEL_NAME_OR_PATH}"
echo "Benchmarks: ${EVAL_DATA_GROUPS} -> ${OUTPUT_DIR}"
bash "${repo_root}/verl/eval_dft.sh"
