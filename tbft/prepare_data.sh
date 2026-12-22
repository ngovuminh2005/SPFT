#!/usr/bin/env bash
# Math training set -> data/math.parquet (kept if it is already there). The test sets are in eval/math_lib/data.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH"

mkdir -p data
[[ -f data/math.parquet ]] || python data_prep/prep_math.py data/math.parquet
ls -lh data/math.parquet
