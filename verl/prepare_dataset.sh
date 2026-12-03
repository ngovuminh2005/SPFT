#!/usr/bin/env bash
set -euo pipefail

# Download Numina CoT + Math500, then build the PSFT parquet files.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/dataset_profiles.sh"
configure_dataset_profile "${script_dir}" numina

"${script_dir}/download_datasets.sh"
exec "${DATASET_PREPARE_SCRIPT}" "$@"
