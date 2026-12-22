"""First 100k valid rows of nvidia/OpenCodeInstruct (streamed) -> <out> (columns prompt, response).

Valid = non-empty, no overlap with HumanEval+ / MBPP+ / LiveCodeBench, and not a duplicate of an earlier kept row:
- decontamination: dropped if a normalised HE+/MBPP+ task description is a substring of the instruction, or if the
  instruction shares a 13-word n-gram with a benchmark prompt or a LiveCodeBench question;
- deduplication: exact duplicates of instruction or response, and near-duplicate instructions (MinHash-LSH over word
  5-shingles, 128 permutations, 32 bands, Jaccard >= 0.8).
Usage: prep_code.py <out.parquet> <folder with LiveCodeBench test*.jsonl>"""
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from evalplus.data import get_human_eval_plus, get_mbpp_plus

N_TRAIN, NGRAM = 100_000, 13
SHINGLE, PERMUTATIONS, BANDS, JACCARD = 5, 128, 32, 0.8
PRIME = np.uint64((1 << 61) - 1)
_rng = np.random.default_rng(0)
_A = _rng.integers(1, int(PRIME), PERMUTATIONS, dtype=np.uint64)
_B = _rng.integers(0, int(PRIME), PERMUTATIONS, dtype=np.uint64)


def normalise(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def ngrams(words):
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


class NearDuplicates:
    def __init__(self):
        self.buckets, self.sets = {}, []

    def seen(self, words):
        """True if a similar text was added before; otherwise adds this one."""
        shingles = {int.from_bytes(hashlib.blake2b(" ".join(words[i : i + SHINGLE]).encode(), digest_size=8).digest(), "little")
                    for i in range(max(1, len(words) - SHINGLE + 1))}
        h = np.fromiter(shingles, dtype=np.uint64) % PRIME
        hashed = (np.multiply.outer(_A >> np.uint64(32), h) % PRIME * np.uint64(1 << 32)
                  + np.multiply.outer(_A & np.uint64(0xFFFFFFFF), h)) % PRIME
        signature = ((hashed + _B[:, None]) % PRIME).min(axis=1)
        rows = PERMUTATIONS // BANDS
        keys = [(b, signature[b * rows : (b + 1) * rows].tobytes()) for b in range(BANDS)]
        for j in {j for k in keys for j in self.buckets.get(k, ())}:
            if len(shingles & self.sets[j]) / len(shingles | self.sets[j]) >= JACCARD:
                return True
        for k in keys:
            self.buckets.setdefault(k, []).append(len(self.sets))
        self.sets.append(shingles)
        return False


def benchmark_texts(lcb_dir):
    descriptions, grams = [], set()
    for p in get_human_eval_plus().values():  # docstring without signature and examples
        m = re.search(r'("""|\'\'\')(.*?)(\1)', p["prompt"], re.S)
        descriptions.append(re.split(r">>>|Example|For example", m.group(2) if m else p["prompt"])[0])
        grams |= ngrams(normalise(p["prompt"]).split())
    for p in get_mbpp_plus().values():  # first docstring line
        descriptions.append(p["prompt"].strip().strip('"').strip().split("\n")[0])
        grams |= ngrams(normalise(p["prompt"]).split())
    for path in sorted(Path(lcb_dir).glob("test*.jsonl")):
        with open(path) as f:
            for line in f:
                grams |= ngrams(normalise(json.loads(line)["question_content"]).split())
    return [d for d in map(normalise, descriptions) if len(d) >= 30], grams


def main():
    out, lcb_dir = sys.argv[1:]
    descriptions, benchmark_grams = benchmark_texts(lcb_dir)
    rows, dropped = [], collections.Counter()
    prompts, responses, near = set(), set(), NearDuplicates()
    for r in load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True):
        prompt, response = r["input"] or "", r["output"] or ""
        p, a = normalise(prompt), normalise(response)
        if not prompt.strip() or not response.strip():
            dropped["empty"] += 1
        elif any(d in p for d in descriptions) or ngrams(p.split()) & benchmark_grams:
            dropped["benchmark overlap"] += 1
        elif p in prompts or a in responses:
            dropped["exact duplicate"] += 1
        elif near.seen(p.split()):
            dropped["near duplicate"] += 1
        else:
            prompts.add(p)
            responses.add(a)
            rows.append({"prompt": prompt, "response": response})
            if len(rows) == N_TRAIN:
                break
    pd.DataFrame(rows).to_parquet(out)
    print(f"{out}: {len(rows)} rows, dropped {dict(dropped)}", flush=True)
    os._exit(0)  # datasets streaming can abort in its exit handlers


if __name__ == "__main__":
    main()
