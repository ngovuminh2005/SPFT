"""m23k medical reasoning data as processed by Beyond-Log-Likelihood (standard chain of thought, 23,493 examples)
-> <out> (columns prompt, response)."""
import sys

from datasets import load_dataset

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def convert(row):
    info = row["extra_info"]
    return {"prompt": info["question"] + SUFFIX, "response": info["answer_raw"]}


data = load_dataset("gaotang/medical_sft_processed", split="train")
data = data.map(convert, remove_columns=data.column_names)
data.to_parquet(sys.argv[1])
print(f"{sys.argv[1]}: {len(data)} rows")
