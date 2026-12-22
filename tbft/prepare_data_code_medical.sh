#!/usr/bin/env bash
# Data for sweep_code.sh and sweep_medical.sh (not needed for math). Finished files are kept, so it can be run again.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH"

LCB=https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505
BLL=https://raw.githubusercontent.com/GaotangLi/Beyond-Log-Likelihood/89e4b0c27a7327b761e6374f6638c2dc9857b2f6

fetch() { [[ -f $2 ]] || { curl -fL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
mkdir -p data/lcb

# medical training set
[[ -f data/medical.parquet ]] || python data_prep/prep_medical.py data/medical.parquet

# evaluation sets (the math sets are in eval/math_lib/data; EvalPlus downloads its own)
fetch $BLL/evaluations/medical/data/m1_eval_data_processed.json data/medical_eval.json
for i in 5 6; do fetch $LCB/test$i.jsonl data/lcb/test$i.jsonl; done
python -c "from evalplus.data import get_human_eval_plus, get_mbpp_plus; get_human_eval_plus(); get_mbpp_plus()"

# code training set: decontaminated against every LiveCodeBench release, so building it needs the older files (4 GB)
if [[ ! -f data/code.parquet ]]; then
    for i in "" 2 3 4; do fetch $LCB/test$i.jsonl data/lcb/test$i.jsonl; done
    python data_prep/prep_code.py data/code.parquet data/lcb
fi
ls -lh data data/lcb
