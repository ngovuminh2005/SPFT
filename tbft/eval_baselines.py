"""Evaluate trained baseline (or any) checkpoints and upload metrics to Weights & Biases.

Supports all three evaluation suites in ``tbft/eval``:
  - ``math``    : MATH-500, Minerva, OlympiadBench, AIME24, AMC23 (``eval/math_eval.py``)
  - ``code``    : HumanEval+, MBPP+, LiveCodeBench v5/v6 (``eval/code_eval.py``)
  - ``medical`` : 11 medical multiple-choice benchmarks (``eval/medical_eval.py``)

Discovers checkpoints automatically under ``--roots`` (supporting ``<run>/ckpt``, latest
``<run>/global_step_*``, or direct Hugging Face directories containing ``config.json``) or
evaluates explicit ``--ckpts`` paths, skips already-evaluated temperatures unless ``--force``,
and logs all ``summary.json`` metrics to W&B in the exact schema of ``src/wandb_utils.py``.

Examples:
    python eval_baselines.py --task math --roots outputs/math --baselines-only --wandb-project sft_icml
    python eval_baselines.py --task math --ckpts outputs/math/Qwen3-8B-Base/sft_lr5e-5_s2 \
        outputs/math/Qwen3-8B-Base/dft_lr5e-5_s2 --temperatures 1.0 --n 16 --wandb-project sft_icml
    python eval_baselines.py --task math --roots outputs/math --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

TBFT_DIR = Path(__file__).resolve().parent
REPO_ROOT = TBFT_DIR.parent
SRC_DIR = TBFT_DIR / "src"

BASELINE_METHODS = (
    "base",
    "sft",
    "dft",
    "eaft",
    "idft",
    "talr",
    "asft",
    "prift_prob",
    "prift_mass",
    "spft",
    "pft",
)
ALL_METHODS = BASELINE_METHODS + ("tbft",)

WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)

TASK_DEFAULTS = {
    "math": {"temperatures": [1.0], "n": 16},
    "code": {"temperatures": [0.3], "n": 10},
    "medical": {"temperatures": [0.3], "n": 1},
}


@dataclass(frozen=True)
class CheckpointItem:
    run_dir: Path
    ckpt_dir: Path
    run_name: str
    method: str
    base_model: str
    args_json: dict


def is_hf_checkpoint(path: Path) -> bool:
    """True if ``path`` is a completed Hugging Face checkpoint (never ``*.partial``)."""
    if not path.is_dir() or path.name.endswith(".partial"):
        return False
    if not (path / "config.json").is_file():
        return False
    return any((path / wf).is_file() for wf in WEIGHT_FILES) or any(path.glob("model-*.safetensors"))


def _step_number(path: Path) -> int:
    m = re.search(r"global_step_(\d+)$", path.name)
    return int(m.group(1)) if m else -1


def infer_method(name: str, args_data: dict) -> str:
    if isinstance(args_data.get("method"), str) and args_data["method"]:
        return args_data["method"].lower()
    low = name.lower()
    # Check longer / more specific names first so prift_mass doesn't match sft/dft, etc.
    for method in (
        "prift_mass",
        "prift_prob",
        "priftmass",
        "priftprob",
        "tbft",
        "spft",
        "idft",
        "eaft",
        "asft",
        "talr",
        "dft",
        "sft",
        "pft",
        "base",
    ):
        if re.search(rf"(?:^|[/_-]){re.escape(method)}(?:$|[/_0-9-])", low):
            if method == "priftmass":
                return "prift_mass"
            if method == "priftprob":
                return "prift_prob"
            return method
    return "unknown"


def infer_base_model(run_dir: Path, ckpt_dir: Path, args_data: dict) -> str:
    if isinstance(args_data.get("model"), str) and args_data["model"]:
        return args_data["model"]
    # Try parent folder name if structured as outputs/<task>/<model>/<run>
    parent_name = run_dir.parent.name
    if any(tok in parent_name.lower() for tok in ("qwen", "llama", "deepseek", "mistral", "gemma", "phi")):
        return parent_name
    cfg_path = ckpt_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("_name_or_path"):
                return str(cfg["_name_or_path"])
            if cfg.get("model_type"):
                return str(cfg["model_type"])
        except (OSError, json.JSONDecodeError):
            pass
    return parent_name or run_dir.name


def make_run_name(run_dir: Path, root: Path | None, task: str) -> str:
    """Build a clean, readable W&B run name without leaking absolute host paths."""
    try:
        rel = run_dir.resolve().relative_to((TBFT_DIR / "outputs").resolve())
        return rel.as_posix()
    except ValueError:
        pass
    if root is not None:
        try:
            rel = run_dir.resolve().relative_to(root.resolve())
            rel_s = rel.as_posix()
            if rel_s and rel_s != ".":
                return f"{task}/{root.name}/{rel_s}"
        except ValueError:
            pass
    return f"{task}/{run_dir.parent.name}/{run_dir.name}"


def _build_item(run_dir: Path, ckpt_dir: Path, root: Path | None, task: str) -> CheckpointItem:
    args_data = {}
    for candidate in (run_dir / "args.json", ckpt_dir.parent / "args.json"):
        if candidate.is_file():
            try:
                args_data = json.loads(candidate.read_text(encoding="utf-8"))
                break
            except (OSError, json.JSONDecodeError):
                pass
    run_name = make_run_name(run_dir, root, task)
    method = infer_method(f"{run_dir.name}/{ckpt_dir.name}", args_data)
    base_model = infer_base_model(run_dir, ckpt_dir, args_data)
    return CheckpointItem(
        run_dir=run_dir,
        ckpt_dir=ckpt_dir,
        run_name=run_name,
        method=method,
        base_model=base_model,
        args_json=args_data,
    )


def resolve_explicit_ckpt(path_str: str, task: str, eval_root: Path | None = None) -> CheckpointItem:
    p = Path(path_str).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    if is_hf_checkpoint(p):
        run_dir = p.parent if p.name == "ckpt" or p.name.startswith("global_step_") else p
        ckpt_dir = p
    elif is_hf_checkpoint(p / "ckpt"):
        run_dir, ckpt_dir = p, p / "ckpt"
    else:
        steps = sorted((d for d in p.glob("global_step_*") if is_hf_checkpoint(d)), key=_step_number)
        if not steps:
            raise ValueError(f"No valid HF checkpoint (config.json + weights) found in: {p}")
        run_dir, ckpt_dir = p, steps[-1]
    if eval_root is not None:
        item = _build_item(run_dir, ckpt_dir, None, task)
        out_dir = eval_root / item.run_name.replace("/", "__")
        return CheckpointItem(out_dir, ckpt_dir, item.run_name, item.method, item.base_model, item.args_json)
    return _build_item(run_dir, ckpt_dir, None, task)


def discover_checkpoints(roots: list[Path], task: str, eval_root: Path | None = None) -> list[CheckpointItem]:
    """Recursively discover checkpoints under ``roots``.

    Recognizes:
      1. ``<run>/ckpt`` (standard ``tbft/src/train.py`` layout)
      2. ``<run>/global_step_*`` (picks highest step per run)
      3. Direct HF checkpoint folders (``<dir>/config.json`` + weights)
    """
    items: list[CheckpointItem] = []
    seen_ckpts: set[Path] = set()

    for root in roots:
        if not root.exists():
            print(f"[warn] root does not exist, skipping: {root}", file=sys.stderr)
            continue
        root_res = root.resolve()
        # Walk directories in deterministic order; follow symlinks at root level (e.g. outputs/prift_repro)
        for dirpath, dirnames, filenames in os.walk(root_res, followlinks=True):
            cur = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".") and not d.endswith(".partial") and d not in ("wandb", "cache", "__pycache__")
            )
            # Layout 1: <run>/ckpt
            if "ckpt" in dirnames and is_hf_checkpoint(cur / "ckpt"):
                ckpt_res = (cur / "ckpt").resolve()
                if ckpt_res not in seen_ckpts:
                    seen_ckpts.add(ckpt_res)
                    item = _build_item(cur, cur / "ckpt", root_res, task)
                    if eval_root is not None:
                        item = CheckpointItem(
                            eval_root / item.run_name.replace("/", "__"),
                            item.ckpt_dir, item.run_name, item.method, item.base_model, item.args_json,
                        )
                    items.append(item)
                dirnames.remove("ckpt")
                continue

            # Layout 2: <run>/global_step_*
            step_dirs = sorted(
                (cur / d for d in dirnames if d.startswith("global_step_") and is_hf_checkpoint(cur / d)),
                key=_step_number,
            )
            if step_dirs:
                latest = step_dirs[-1]
                ckpt_res = latest.resolve()
                if ckpt_res not in seen_ckpts:
                    seen_ckpts.add(ckpt_res)
                    item = _build_item(cur, latest, root_res, task)
                    if eval_root is not None:
                        item = CheckpointItem(
                            eval_root / item.run_name.replace("/", "__"),
                            item.ckpt_dir, item.run_name, item.method, item.base_model, item.args_json,
                        )
                    items.append(item)
                dirnames[:] = [d for d in dirnames if not d.startswith("global_step_")]
                continue

            # Layout 3: direct HF checkpoint directory
            if "config.json" in filenames and is_hf_checkpoint(cur):
                ckpt_res = cur.resolve()
                if ckpt_res not in seen_ckpts:
                    seen_ckpts.add(ckpt_res)
                    item = _build_item(cur, cur, root_res, task)
                    if eval_root is not None:
                        item = CheckpointItem(
                            eval_root / item.run_name.replace("/", "__"),
                            item.ckpt_dir, item.run_name, item.method, item.base_model, item.args_json,
                        )
                    items.append(item)
                dirnames.clear()

    items.sort(key=lambda x: x.run_name)
    return items


def infer_math_prompt(item: CheckpointItem, override: str | None) -> str:
    if override:
        return override
    pf = str(item.args_json.get("prompt_format", "")).lower()
    hint = f"{item.base_model} {item.run_name} {item.ckpt_dir}".lower()
    if pf == "deepseek" or (not pf and "deepseek" in hint):
        return "deepseek-math"
    if pf == "chat" or (not pf and "qwen" in hint):
        return "qwen-boxed"
    raise ValueError(f"no math prompt known for prompt_format={pf or None}, model={item.base_model}; choose one with --prompt")


def infer_medical_prompt_format(item: CheckpointItem, override: str | None) -> str:
    if override:
        return override
    pf = str(item.args_json.get("prompt_format", "")).lower()
    if pf in ("chat", "alpaca"):
        return pf
    hint = f"{item.base_model} {item.run_name} {item.ckpt_dir}".lower()
    if "llama-2" in hint or "llama2" in hint:
        return "alpaca"
    return "chat"


def build_eval_command(item: CheckpointItem, args: argparse.Namespace, temperature: float, eval_dir: Path) -> list[str]:
    py = sys.executable
    if args.task == "math":
        cmd = [
            py, str(TBFT_DIR / "eval" / "math_eval.py"),
            "--model", str(item.ckpt_dir),
            "--output_dir", str(eval_dir),
            "--prompt", infer_math_prompt(item, args.prompt),
            "--temperature", str(temperature),
            "--n", str(args.n),
            "--max_tokens", str(args.max_tokens),
        ]
    elif args.task == "code":
        cmd = [
            py, str(TBFT_DIR / "eval" / "code_eval.py"),
            "--model", str(item.ckpt_dir),
            "--output_dir", str(eval_dir),
            "--lcb_dir", str(args.lcb_dir),
            "--temperature", str(temperature),
            "--n", str(args.n),
        ]
    elif args.task == "medical":
        cmd = [
            py, str(TBFT_DIR / "eval" / "medical_eval.py"),
            "--model", str(item.ckpt_dir),
            "--output_dir", str(eval_dir),
            "--data", str(args.medical_data),
            "--prompt_format", infer_medical_prompt_format(item, args.prompt_format),
            "--temperature", str(temperature),
            "--n", str(args.n),
            "--max_tokens", str(args.max_tokens),
        ]
    else:
        raise ValueError(f"Unsupported task: {args.task}")

    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    return cmd


def flatten_summary_metrics(summary: dict, eval_dir: Path) -> dict[str, float]:
    """Exact same W&B metric naming convention as ``src/wandb_utils.py``."""
    n = summary["n"]
    group = eval_dir.name  # e.g. eval_t1.0
    metrics: dict[str, float] = {}
    for key, value in summary.items():
        if key in ("model", "temperature", "n"):
            continue
        if isinstance(value, dict):
            for k, v in value.items():
                metrics[f"{group}/{key}_{k}@{n}"] = float(v)
        else:
            metrics[f"{group}/{key}"] = float(value)
    return metrics


def load_wandb_key() -> None:
    if os.environ.get("WANDB_API_KEY"):
        return
    for candidate in (REPO_ROOT / "wandb_key.txt", TBFT_DIR / "wandb_key.txt"):
        if candidate.is_file():
            key = candidate.read_text(encoding="utf-8").strip()
            if key:
                os.environ["WANDB_API_KEY"] = key
                return


def upload_to_wandb(
    project: str,
    entity: str | None,
    item: CheckpointItem,
    eval_dir: Path,
    task: str,
    tags: list[str],
) -> None:
    """Attach eval metrics to the training W&B run (via ``wandb_id.txt``) or create a clean new run."""
    import wandb

    load_wandb_key()
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    metrics = flatten_summary_metrics(summary, eval_dir)

    item.run_dir.mkdir(parents=True, exist_ok=True)
    id_file = item.run_dir / "wandb_id.txt"
    existing_id = id_file.read_text(encoding="utf-8").strip() if id_file.is_file() else ""
    run_id = existing_id or wandb.util.generate_id()
    if not existing_id:
        id_file.write_text(run_id, encoding="utf-8")

    config = None
    if not existing_id:
        config = {
            **item.args_json,
            "task": task,
            "method": item.method,
            "base_model": item.base_model,
            "ckpt_dir": str(item.ckpt_dir),
            "eval_only": True,
        }

    init_kwargs = dict(
        project=project,
        id=run_id,
        name=item.run_name,
        resume="allow",
        config=config,
    )
    if entity:
        init_kwargs["entity"] = entity
    run_tags = sorted(set(tags + [task, item.method, "baseline_eval"]))
    if run_tags and not existing_id:
        init_kwargs["tags"] = run_tags

    try:
        run = wandb.init(**init_kwargs)
    except Exception as exc:
        print(f"[warn] wandb online failed ({type(exc).__name__}: {exc}); falling back to offline", flush=True)
        run = wandb.init(**init_kwargs, mode="offline")

    run.log(metrics)
    for k, v in metrics.items():
        run.summary[k] = v
    run.finish()
    (eval_dir / ".wandb_uploaded").write_text(f"{project}\t{run_id}\n", encoding="utf-8")


def format_temp(t: float) -> str:
    return f"{t:g}" if t != int(t) else f"{t:.1f}"


def eval_folder(item: CheckpointItem, temperature: float, limit: int | None) -> Path:
    """Smoke tests (--limit) get their own folder: in eval_t* they would pass for the full evaluation."""
    name = f"eval_t{format_temp(temperature)}"
    return item.run_dir / (name if limit is None else f"smoke{limit}_{name}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate trained baseline checkpoints and upload scores to W&B.")
    ap.add_argument("--task", default="math", choices=("math", "code", "medical"))
    ap.add_argument("--roots", nargs="*", default=None, help="Root folders to scan for checkpoints (default: outputs/<task>)")
    ap.add_argument("--ckpts", nargs="*", default=None, help="Explicit checkpoint or run directories to evaluate")
    ap.add_argument("--eval-root", default=None, help="Optional separate directory to store eval outputs instead of inside run_dir")
    ap.add_argument("--methods", nargs="*", default=None, help=f"Only evaluate these methods (choices: {', '.join(ALL_METHODS)})")
    ap.add_argument("--baselines-only", action="store_true", help="Exclude tbft runs and evaluate only baseline checkpoints")
    ap.add_argument("--include", default=None, help="Only evaluate runs whose name matches this regex")
    ap.add_argument("--exclude", default=None, help="Skip runs whose name matches this regex")
    ap.add_argument("--temperatures", nargs="+", type=float, default=None, help="Evaluation temperatures (default: 1.0 math, 0.3 code/medical)")
    ap.add_argument("--n", type=int, default=None, help="Samples per problem (default: 16 math, 10 code, 1 medical)")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max generation tokens (default: 4096 math, 2048 medical)")
    ap.add_argument("--prompt", default=None, choices=("qwen-boxed", "deepseek-math"), help="Override math eval prompt")
    ap.add_argument("--prompt-format", default=None, choices=("chat", "alpaca"), help="Override medical prompt_format")
    ap.add_argument("--lcb-dir", default=str(TBFT_DIR / "data" / "lcb"), help="LiveCodeBench directory (for --task code)")
    ap.add_argument("--medical-data", default=str(TBFT_DIR / "data" / "medical_eval.json"), help="Medical eval json (for --task medical)")
    ap.add_argument("--limit", type=int, default=None, help="Problems per dataset, for smoke tests: saved in smoke<N>_eval_t*/, never uploaded")
    ap.add_argument("--wandb-project", default="sft_icml", help="W&B project name (empty string disables W&B)")
    ap.add_argument("--wandb-entity", default=None, help="Optional W&B entity/team")
    ap.add_argument("--wandb-tags", nargs="*", default=[], help="Extra W&B tags for newly created runs")
    ap.add_argument("--force", action="store_true", help="Re-run evaluation even if eval_t*/summary.json exists")
    ap.add_argument("--force-wandb", action="store_true", help="Re-upload to W&B even if .wandb_uploaded marker exists")
    ap.add_argument("--dry-run", action="store_true", help="List discovered checkpoints and planned commands without running")
    args = ap.parse_args(argv)

    defaults = TASK_DEFAULTS[args.task]
    if args.temperatures is None:
        args.temperatures = list(defaults["temperatures"])
    if args.n is None:
        args.n = defaults["n"]
    if args.max_tokens is None:
        args.max_tokens = 4096 if args.task == "math" else 2048
    if args.limit is not None:
        args.wandb_project = ""
    if not args.roots and not args.ckpts:
        args.roots = [str(TBFT_DIR / "outputs" / args.task)]
    return args


def filter_items(items: list[CheckpointItem], args: argparse.Namespace) -> list[CheckpointItem]:
    allowed = {m.lower() for m in args.methods} if args.methods else None
    inc = re.compile(args.include) if args.include else None
    exc = re.compile(args.exclude) if args.exclude else None
    kept = []
    for it in items:
        if args.baselines_only and it.method == "tbft":
            continue
        if allowed is not None and it.method not in allowed:
            continue
        if inc and not inc.search(it.run_name) and not inc.search(str(it.ckpt_dir)):
            continue
        if exc and (exc.search(it.run_name) or exc.search(str(it.ckpt_dir))):
            continue
        kept.append(it)
    return kept


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    eval_root = Path(args.eval_root).expanduser().resolve() if args.eval_root else None

    items: list[CheckpointItem] = []
    if args.ckpts:
        items.extend(resolve_explicit_ckpt(c, args.task, eval_root) for c in args.ckpts)
    if args.roots:
        items.extend(discover_checkpoints([Path(r).expanduser() for r in args.roots], args.task, eval_root))

    # Deduplicate by resolved ckpt_dir
    dedup: list[CheckpointItem] = []
    seen: set[Path] = set()
    for it in items:
        key = it.ckpt_dir.resolve()
        if key not in seen:
            seen.add(key)
            dedup.append(it)

    items = filter_items(dedup, args)
    if not items:
        print("No matching checkpoints found.", file=sys.stderr)
        return 1

    print(f"Discovered {len(items)} checkpoint(s) for task={args.task}, temperatures={args.temperatures}, n={args.n}:")
    for idx, it in enumerate(items, 1):
        print(f"  [{idx}] {it.run_name}  (method={it.method}, model={it.base_model}) -> {it.ckpt_dir}")

    failures: list[tuple[str, str]] = []
    for it in items:
        for t in args.temperatures:
            t_str = format_temp(t)
            eval_dir = eval_folder(it, t, args.limit)
            summary_path = eval_dir / "summary.json"
            uploaded_marker = eval_dir / ".wandb_uploaded"
            try:
                cmd = build_eval_command(it, args, t, eval_dir)
            except ValueError as exc:  # unknown prompt: report it, evaluate the other checkpoints
                print(f"[ERROR] {it.run_name}: {exc}", file=sys.stderr, flush=True)
                failures.append((f"{it.run_name}@t{t_str}", str(exc)))
                continue

            if args.dry_run:
                status = "EXISTS" if summary_path.is_file() and not args.force else "EVAL"
                wb = "SKIP_WB" if (not args.wandb_project or (uploaded_marker.is_file() and not args.force_wandb)) else f"WANDB:{args.wandb_project}"
                print(f"[dry-run] {status:6s} | {wb:16s} | {' '.join(cmd)}")
                continue

            if args.force or not summary_path.is_file():
                print(f"\n=== Evaluating {it.run_name} (t={t_str}) ===", flush=True)
                it.run_dir.mkdir(parents=True, exist_ok=True)
                log_path = it.run_dir / f"{eval_dir.name}.log"
                try:
                    with open(log_path, "w", encoding="utf-8") as logf:
                        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                        assert proc.stdout is not None
                        for line in proc.stdout:
                            sys.stdout.write(line)
                            sys.stdout.flush()
                            logf.write(line)
                        rc = proc.wait()
                    if rc != 0 or not summary_path.is_file():
                        raise RuntimeError(f"eval exited with code {rc} (see {log_path})")
                except Exception as exc:
                    print(f"[ERROR] Failed eval for {it.run_name} (t={t_str}): {exc}", file=sys.stderr, flush=True)
                    failures.append((f"{it.run_name}@t{t_str}", str(exc)))
                    continue
            else:
                print(f"=== Skip eval {it.run_name} (t={t_str}, {summary_path} already exists) ===", flush=True)

            if args.wandb_project and (args.force_wandb or args.force or not uploaded_marker.is_file()):
                try:
                    upload_to_wandb(args.wandb_project, args.wandb_entity, it, eval_dir, args.task, args.wandb_tags)
                    print(f"    -> uploaded {eval_dir.name}/summary.json to W&B project '{args.wandb_project}' ({it.run_name})", flush=True)
                except Exception as exc:
                    print(f"[ERROR] W&B upload failed for {it.run_name} (t={t_str}): {exc}", file=sys.stderr, flush=True)
                    failures.append((f"wandb:{it.run_name}@t{t_str}", str(exc)))

    if not args.dry_run:
        # Print consolidated markdown summary for evaluated items
        print("\n=== Summary ===")
        for it in items:
            for t in args.temperatures:
                p = eval_folder(it, t, args.limit) / "summary.json"
                if p.is_file():
                    s = json.loads(p.read_text(encoding="utf-8"))
                    headline = s.get("mean", s.get("avg10", s.get("avg11")))
                    print(f"  {it.run_name} (t={format_temp(t)}): {headline}")

    if failures:
        print(f"\nCompleted with {len(failures)} failure(s):", file=sys.stderr)
        for name, err in failures:
            print(f"  - {name}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
