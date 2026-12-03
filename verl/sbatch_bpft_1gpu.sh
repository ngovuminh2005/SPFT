#!/usr/bin/env bash
# Submit the beta-BPFT sweep on one GPU:
#   sbatch verl/sbatch_bpft_1gpu.sh
# Sweep knobs pass through the environment, e.g.
#   BPFT_BETAS="0.5" BPFT_KAPPAS="0.5 1 2" sbatch verl/sbatch_bpft_1gpu.sh
#SBATCH --job-name=bpft_sweep
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=/home/minhnv/SPFT/logs/%x-%j.out
set -euo pipefail

repo_root=/home/minhnv/SPFT
export PYTHON_BIN="${PYTHON_BIN:-${repo_root}/.prefix/readme/bin/python}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
# The stored W&B key returns 401; log offline and `wandb sync` later.
# Override with WANDB_MODE=online WANDB_API_KEY=<new key> sbatch ...
export WANDB_MODE="${WANDB_MODE:-offline}"

# DataLoader workers' multiprocessing temp dirs fail to unlink on NFS
# ("Device or resource busy: .nfs..."), so keep TMPDIR node-local.
export TMPDIR="$(mktemp -d "/dev/shm/${USER}_bpft_${SLURM_JOB_ID:-local}.XXXX")"
trap 'rm -rf "${TMPDIR}"' EXIT

cd "${repo_root}"
echo "Job ${SLURM_JOB_ID} on $(hostname), GPU=${CUDA_VISIBLE_DEVICES:-?}, python=${PYTHON_BIN}"
"${PYTHON_BIN}" -c 'import sys, torch; sys.exit(None if torch.cuda.is_available() else "CUDA is not available")'

bash verl/sweep_bpft_1gpu.sh
