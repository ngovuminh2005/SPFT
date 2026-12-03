#!/usr/bin/env bash
set -euo pipefail

# Prepare every training/eval dataset (Numina CoT, Math500, Numina PSFT).
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${script_dir}/prepare_dataset.sh" "$@"
echo "All datasets are ready."
