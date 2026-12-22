"""NuminaMath-CoT, first 100k examples -> <out> (columns prompt, response)."""
import sys

from datasets import load_dataset

data = load_dataset("AI-MO/NuminaMath-CoT", split="train[:100000]")
data = data.select_columns(["problem", "solution"]).rename_columns({"problem": "prompt", "solution": "response"})
data.to_parquet(sys.argv[1])
print(f"{sys.argv[1]}: {len(data)} rows")
