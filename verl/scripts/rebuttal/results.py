"""Data provenance and result summaries for the math rebuttal."""

import argparse
import hashlib
import itertools
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def normalize(question):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question)).strip().casefold()


def audit(args):
    from pyarrow import parquet

    sys.path.insert(0, str(args.eval_dir))
    from data_loader import load_data

    benches = {}
    for name in args.benchmarks.split(";"):
        examples = load_data(name, "test", str(args.eval_dir / "data"))
        questions = {
            normalize(next(row[key] for key in ("problem", "question") if row.get(key)))
            for row in examples
        }
        benches[name] = {"examples": len(examples), "questions": questions, "overlap_rows": 0, "train_matches": set()}

    sources = {}
    for path in (args.train, args.validation):
        file = parquet.ParquetFile(path)
        with path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        sources[str(path)] = {"rows": file.metadata.num_rows, "sha256": digest.hexdigest()}

    for batch in parquet.ParquetFile(args.train).iter_batches(columns=["extra_info"]):
        for row in batch.to_pylist():
            question = normalize(row["extra_info"]["question"])
            for bench in benches.values():
                if question in bench["questions"]:
                    bench["overlap_rows"] += 1
                    bench["train_matches"].add(question)

    report = {
        "sources": sources,
        "overlap_method": "Exact question text after Unicode NFKC, case folding and whitespace normalization.",
        "decontamination": "The overlap audit does not remove rows or test for paraphrases.",
        "benchmarks": {
            name: {
                "examples": bench["examples"],
                "overlap_rows": bench["overlap_rows"],
                "overlap_distinct_questions": len(bench["train_matches"]),
            }
            for name, bench in benches.items()
        },
    }
    write_json(args.output, report)


def accepted_responses(path):
    from pyarrow import parquet

    file = parquet.ParquetFile(path)
    rows = (row["extra_info"] for batch in file.iter_batches(columns=["extra_info"]) for row in batch.to_pylist())
    for question_index, group in itertools.groupby(rows, key=lambda row: row["source_index"]):
        yield question_index, {row["response_index"] for row in group}


def pairs(args):
    """Use the same Math-Verify labels as offline DFT and rejection fine-tuning."""
    accepted_iterator = accepted_responses(args.accepted)
    verified = next(accepted_iterator, None)
    temp = args.output.with_suffix(".tmp")
    written = 0
    with temp.open("w", encoding="utf-8") as output:
        for record in read_jsonl(args.generations):
            index = record["source_index"]
            if verified is None:
                break
            if index < verified[0]:
                continue
            if index != verified[0]:
                raise ValueError(f"Verified rollout index {verified[0]} is missing from generations")
            accepted = verified[1]
            verified = next(accepted_iterator, None)
            responses = record["responses"]
            for chosen in sorted(accepted):
                for rejected in range(len(responses)):
                    if rejected in accepted or not responses[rejected].strip() or responses[chosen] == responses[rejected]:
                        continue
                    row = {
                        "prompt": record["prompt"],
                        "chosen": [{"role": "assistant", "content": responses[chosen]}],
                        "rejected": [{"role": "assistant", "content": responses[rejected]}],
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
                    if written == args.limit:
                        break
                if written == args.limit:
                    break
            if written == args.limit:
                break
    if not written:
        raise ValueError("Rollouts contain no distinct correct/incorrect response pairs")
    temp.replace(args.output)
    print(f"Wrote {written:,} preference pairs to {args.output} (requested up to {args.limit:,})")


def train_dpo(args):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    if args.micro_batch <= 0 or 128 % args.micro_batch:
        raise ValueError("DPO micro-batch must divide the effective batch size of 128")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # TRL renders the conversational prompts and candidates with the model chat template.
    train = load_dataset("json", data_files=str(args.pairs), split="train")
    config = DPOConfig(
        output_dir=str(args.output),
        seed=args.seed,
        data_seed=args.seed,
        beta=args.beta,
        learning_rate=1e-6,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=128 // args.micro_batch,
        warmup_ratio=0.05,
        num_train_epochs=args.epochs,
        max_length=args.max_length,
        max_prompt_length=args.max_length // 2,
        bf16=True,
        gradient_checkpointing=True,
        save_strategy="no",
        report_to=[],
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    trainer = DPOTrainer(model=model, args=config, processing_class=tokenizer, train_dataset=train)
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)


def describe(values):
    return {"n": len(values), "mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else None}


BENCHMARK_LABELS = {
    "math500": "Math500",
    "minerva_math": "Minerva Math",
    "olympiadbench": "Olympiad Bench",
    "aime24": "AIME24",
    "amc23": "AMC23",
}

METHOD_LABELS = {
    "spft": "SPFT",
    "dft": "DFT",
    "cadft": "CADFT",
    "sft": "SFT",
    "sft_timing": "SFT (timing only)",
    "constant_gate": "Constant gate",
    "frozen_reference": "Frozen reference",
    "dft_offline": "Offline DFT",
    "rft": "RFT",
    "dpo_direct": "Direct DPO",
    "dpo_after_sft": "SFT → DPO",
    "ppo": "PPO",
    "grpo": "GRPO",
}


def method_label(method):
    variant, _, lr = method.partition("_lr_")
    label = METHOD_LABELS.get(variant, variant)
    return f"{label} (LR {lr})" if lr else label


def format_stats(stats, precision=2):
    mean = f"{stats['mean']:.{precision}f}"
    return mean if stats["sd"] is None else f"{mean} ± {stats['sd']:.{precision}f}"


def score_cells(results, benchmarks):
    values = [
        [result["average_at_16_by_benchmark"][bench] for result in results]
        for bench in benchmarks
    ]
    values.append([result["mean_score"] for result in results])
    return [format_stats(describe(scores)) for scores in values]


def plain_table(header, rows):
    if not rows:
        return ["No data recorded yet."]
    widths = [max(map(len, column)) for column in zip(header, *rows)]
    return [
        "  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
        for row in (header, ["-" * width for width in widths], *rows)
    ]


def write_text(path, lines):
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def matched_step_profiles(step_records, reference=("sft_timing", None)):
    """Cost over steps 2..N, where N is the length of the step-limited SFT run.

    Runs with the same seed see the same batches, so this compares methods on identical data.
    Step 1 is skipped because it includes one-time CUDA and allocator warmup.
    """
    method, _ = reference
    lengths = [len(records) for records in step_records.get(method, {}).values()]
    if not lengths or min(lengths) < 2:
        return None, {}
    limit = min(lengths)
    profiles = {}
    for name, seeds in step_records.items():
        for seed, records in seeds.items():
            window = [row for row in records if 2 <= row["step"] <= limit]
            if len(window) < limit - 1:
                continue
            seconds = sum(row["step_seconds"] for row in window)
            profiles.setdefault(name, {})[seed] = {
                "mean_step_seconds": seconds / len(window),
                "nonpadding_tokens_per_second": sum(row["training_tokens"] for row in window) / seconds,
                "peak_allocated_bytes": max(row.get("peak_allocated_bytes", 0) for row in window),
                "peak_reserved_bytes": max(row.get("peak_reserved_bytes", 0) for row in window),
            }
    return limit, profiles


def write_reports(root, model, benchmarks, runs, paired_deltas, matched_limit=None, matched=None):
    benchmark_columns = [*(BENCHMARK_LABELS[name] for name in benchmarks), "Avg."]
    aggregate_rows = []
    seed_rows = []
    train_rows = []
    for method in dict.fromkeys(["spft", "dft", "sft", *runs]):
        label = method_label(method)
        evaluated = []
        for seed, result in sorted(runs.get(method, {}).items()):
            if "mean_score" in result:
                evaluated.append(result)
                seed_rows.append([label, str(seed), *score_cells([result], benchmarks)])
            profile = result.get("training", {})
            wall_seconds = result.get("train_wall_seconds")
            if wall_seconds is not None or profile:
                train_rows.append([
                    label,
                    str(seed),
                    str(wall_seconds) if wall_seconds is not None else "-",
                    str(profile["steps"]) if profile else "-",
                    f"{profile['train_step_seconds']:.2f}" if profile else "-",
                    f"{profile['nonpadding_tokens_per_second']:.2f}" if profile else "-",
                    f"{profile['peak_allocated_bytes'] / 2**30:.2f}" if profile else "-",
                    f"{profile['peak_reserved_bytes'] / 2**30:.2f}" if profile else "-",
                    format_stats(profile["pre_clip_grad_norm"], precision=4) if profile else "-",
                ])
        if evaluated:
            aggregate_rows.append([label, str(len(evaluated)), *score_cells(evaluated, benchmarks)])

    header = ["Model", *benchmark_columns]
    markdown = [
        "| " + " | ".join(header) + " |",
        "| --- | " + " | ".join(["---:"] * len(benchmark_columns)) + " |",
    ]
    for label, _, *cells in aggregate_rows:
        name = f"{model.rsplit('/', 1)[-1]} w/{label}".replace("|", "\\|")
        markdown.append("| " + " | ".join([name, *cells]) + " |")
    markdown.extend(["", "Scores are Average@16 percentages. Rows with multiple seeds show mean ± sample SD."])
    write_text(root / "benchmark_report.md", markdown)

    delta_rows = [[str(seed), f"{delta:+.2f}"] for seed, delta in sorted(paired_deltas.items())]
    lines = [
        f"Model  {model}",
        "",
        "BENCHMARK SUMMARY BY METHOD",
        "Average@16 (%). Each Avg. is the equal-weight mean of the benchmarks.",
        "Rows with multiple completed seeds show mean ± sample SD.",
        *plain_table(["Method", "Seeds", *benchmark_columns], aggregate_rows),
        "",
        "BENCHMARK SCORES BY SEED",
        *plain_table(["Method", "Seed", *benchmark_columns], seed_rows),
        "",
        "PAIRED SPFT MINUS DFT (percentage points on Avg.)",
        *plain_table(["Seed", "Difference"], delta_rows),
    ]
    if paired_deltas:
        stats = describe(list(paired_deltas.values()))
        lines.append(f"Across {stats['n']} matched seeds  {format_stats(stats)} pp")
    lines.extend([
        "",
        "TRAINING METRICS BY SEED",
        *plain_table(
            ["Method", "Seed", "Wall (s)", "Steps", "Step time (s)", "Tokens/s",
             "Peak allocated (GiB)", "Peak reserved (GiB)", "Pre-clip grad norm"],
            train_rows,
        ),
        "",
        "Wall time covers the training command. Step time excludes validation and checkpointing.",
        "Throughput counts non-padding tokens. CUDA peaks are measured during optimizer steps.",
        "A dash marks an unavailable metric.",
    ])
    if matched:
        matched_rows = [
            [method_label(name), str(seed), f"{p['mean_step_seconds']:.2f}",
             f"{p['nonpadding_tokens_per_second']:.2f}",
             f"{p['peak_allocated_bytes'] / 2**30:.2f}", f"{p['peak_reserved_bytes'] / 2**30:.2f}"]
            for name in dict.fromkeys(["sft_timing", "dft", "spft", *matched])
            for seed, p in sorted(matched.get(name, {}).items())
        ]
        lines.extend([
            "",
            f"MATCHED COST OVER STEPS 2-{matched_limit} (same batches for the same seed)",
            *plain_table(["Method", "Seed", "Mean step (s)", "Tokens/s",
                          "Peak allocated (GiB)", "Peak reserved (GiB)"], matched_rows),
        ])
    write_text(root / "metrics.txt", lines)


def check_eval(args):
    results = json.loads(args.summary.read_text(encoding="utf-8"))
    missing = [name for name in args.benchmarks.split(";") if not isinstance(results.get(name, {}).get("mean_acc"), (int, float))]
    if missing:
        raise ValueError(f"Missing Average@16 scores in {args.summary}: {', '.join(missing)}")


def report(args):
    runs = {}
    scores = {}
    step_records = {}
    benchmarks = args.benchmarks.split(";")
    expected_benchmarks = set(benchmarks)
    for folder in sorted(args.root.glob("*/seed-*")):
        method = folder.parent.name
        seed = int(folder.name.removeprefix("seed-"))
        result = {}
        records = []
        evaluation = folder / "eval/eval_metrics_summary.json"
        if evaluation.is_file():
            results = json.loads(evaluation.read_text(encoding="utf-8"))
            if expected_benchmarks <= results.keys():
                result["average_at_16_by_benchmark"] = {name: results[name]["mean_acc"] for name in sorted(expected_benchmarks)}
                result["mean_score"] = statistics.mean(result["average_at_16_by_benchmark"].values())
                scores.setdefault(method, {})[seed] = result["mean_score"]
        wall_time = folder / "train_wall_seconds.txt"
        if wall_time.is_file():
            result["train_wall_seconds"] = int(wall_time.read_text(encoding="utf-8"))
        metrics = folder / "steps.jsonl"
        if metrics.is_file():
            records = list(read_jsonl(metrics))
            if records:
                seconds = sum(row["step_seconds"] for row in records)
                result["training"] = {
                    "steps": len(records),
                    "train_step_seconds": seconds,
                    "nonpadding_tokens_per_second": sum(row["training_tokens"] for row in records) / seconds,
                    "peak_allocated_bytes": max(row.get("peak_allocated_bytes", 0) for row in records),
                    "peak_reserved_bytes": max(row.get("peak_reserved_bytes", 0) for row in records),
                    "pre_clip_grad_norm": describe([row["train/grad_norm_pre_clip"] for row in records]),
                }
        if result:
            runs.setdefault(method, {})[seed] = result
        if records:
            step_records.setdefault(method, {})[seed] = records
    paired = scores.get("spft", {}).keys() & scores.get("dft", {}).keys()
    paired_deltas = {seed: scores["spft"][seed] - scores["dft"][seed] for seed in sorted(paired)}
    matched_limit, matched = matched_step_profiles(step_records)
    write_reports(args.root, args.model, benchmarks, runs, paired_deltas, matched_limit, matched)
    write_json(
        args.root / "rebuttal_summary.json",
        {
            "benchmark_metric": "Mean accuracy over 16 generations per test problem, averaged across benchmarks.",
            "training_profile_scope": "Timed optimizer steps exclude validation and checkpointing. Peak CUDA memory is measured during those steps. SPFT and frozen-reference recompute reference probabilities on every forward pass.",
            "runs": runs,
            "score_by_method": {name: describe(list(values.values())) for name, values in scores.items()},
            "paired_spft_minus_dft": describe(list(paired_deltas.values())) if paired_deltas else None,
            "matched_cost": {"steps": [2, matched_limit], "runs": matched} if matched else None,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("audit")
    for name in ("train", "validation", "eval-dir", "output"):
        command.add_argument(f"--{name}", type=Path, required=True)
    command.add_argument("--benchmarks", required=True)
    command.set_defaults(run=audit)

    command = commands.add_parser("pairs")
    for name in ("accepted", "generations", "output"):
        command.add_argument(f"--{name}", type=Path, required=True)
    command.add_argument("--limit", type=int, required=True)
    command.set_defaults(run=pairs)

    command = commands.add_parser("dpo")
    command.add_argument("--pairs", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--micro-batch", type=int, required=True)
    command.add_argument("--max-length", type=int, required=True)
    command.add_argument("--epochs", type=int, required=True)
    command.add_argument("--seed", type=int, required=True)
    command.add_argument("--beta", type=float, required=True)
    command.set_defaults(run=train_dpo)

    command = commands.add_parser("check-eval")
    command.add_argument("--summary", type=Path, required=True)
    command.add_argument("--benchmarks", required=True)
    command.set_defaults(run=check_eval)

    command = commands.add_parser("report")
    command.add_argument("--root", type=Path, required=True)
    command.add_argument("--benchmarks", required=True)
    command.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B")
    command.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
