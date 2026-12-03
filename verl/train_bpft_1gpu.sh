#!/usr/bin/env bash
set -euo pipefail

# beta-BPFT (beta_bpft_theory.md): BPFT_BETA (1/m), BPFT_KAPPA, BPFT_CHUNK_SIZE.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${LOSS_MODE:=bpft}"
: "${SAVE_FREQ:=-1}"
: "${EPOCHS:=${TOTAL_EPOCHS:-1}}"
export LOSS_MODE SAVE_FREQ EPOCHS

exec bash "${script_dir}/train_dft_1gpu.sh" "$@"
