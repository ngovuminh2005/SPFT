"""CPU unit tests for eval_baselines.py (checkpoint discovery, prompt inference, and W&B logging)."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

TBFT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TBFT), str(TBFT / "eval")]
import eval_baselines as eb  # noqa: E402
from vllm_dp import architecture_override  # noqa: E402


def _make_hf_dir(path: Path, model_type: str = "qwen2") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"stub")
    return path


def test_discover_layouts_and_baselines_filter(tmp_path: Path):
    # Layout 1: <run>/ckpt (baseline + tbft + interrupted ckpt.partial)
    _make_hf_dir(tmp_path / "Qwen3-8B-Base" / "sft_lr5e-5_s2" / "ckpt")
    (tmp_path / "Qwen3-8B-Base" / "sft_lr5e-5_s2" / "args.json").write_text(
        json.dumps({"method": "sft", "model": "Qwen/Qwen3-8B-Base", "prompt_format": "chat"}), encoding="utf-8"
    )
    _make_hf_dir(tmp_path / "Qwen3-8B-Base" / "tbft_lr5e-5_b0.1_s2" / "ckpt")
    _make_hf_dir(tmp_path / "Qwen3-8B-Base" / "dft_interrupted" / "ckpt.partial")

    # Layout 2: <run>/global_step_* (picks latest step only)
    _make_hf_dir(tmp_path / "Qwen2.5-Math-7B" / "dft_s2" / "global_step_100")
    _make_hf_dir(tmp_path / "Qwen2.5-Math-7B" / "dft_s2" / "global_step_390")

    # Layout 3: direct HF directory
    _make_hf_dir(tmp_path / "deepseek-math-7b-instruct" / "prift_mass_s2")

    items = eb.discover_checkpoints([tmp_path], task="math")
    assert len(items) == 4
    by_method = {it.method: it for it in items}
    assert set(by_method) == {"sft", "tbft", "dft", "prift_mass"}
    assert by_method["dft"].ckpt_dir.name == "global_step_390"
    assert eb.infer_math_prompt(by_method["prift_mass"], None) == "deepseek-math"
    assert eb.infer_math_prompt(by_method["sft"], None) == "qwen-boxed"

    # --baselines-only filters out tbft
    args = eb.parse_args(["--task", "math", "--roots", str(tmp_path), "--baselines-only"])
    filtered = eb.filter_items(items, args)
    assert sorted(it.method for it in filtered) == ["dft", "prift_mass", "sft"]


def test_flatten_summary_matches_wandb_utils_schema(tmp_path: Path):
    summary = {
        "model": "/some/ckpt",
        "temperature": 1.0,
        "n": 16,
        "math_oai": {"avg": 50.0, "pass": 80.0},
        "mean": {"avg": 33.5, "pass": 60.2},
    }
    metrics = eb.flatten_summary_metrics(summary, tmp_path / "eval_t1.0")
    assert metrics == {
        "eval_t1.0/math_oai_avg@16": 50.0,
        "eval_t1.0/math_oai_pass@16": 80.0,
        "eval_t1.0/mean_avg@16": 33.5,
        "eval_t1.0/mean_pass@16": 60.2,
    }


def test_upload_to_wandb_reuses_and_creates_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    logged = []

    class FakeRun:
        def __init__(self, kwargs):
            self.kwargs = kwargs
            self.summary = {}

        def log(self, data):
            logged.append((self.kwargs, dict(data)))

        def finish(self):
            pass

    fake_wandb = types.SimpleNamespace(
        util=types.SimpleNamespace(generate_id=lambda: "gen12345"),
        init=lambda **kw: FakeRun(kw),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "dummy-key")

    run_dir = tmp_path / "sft_lr5e-5_s2"
    ckpt = _make_hf_dir(run_dir / "ckpt")
    eval_dir = run_dir / "eval_t1.0"
    eval_dir.mkdir(parents=True)
    (eval_dir / "summary.json").write_text(
        json.dumps({"model": str(ckpt), "temperature": 1.0, "n": 16, "mean": {"avg": 41.2, "pass": 70.0}}),
        encoding="utf-8",
    )
    item = eb.CheckpointItem(run_dir, ckpt, "math/Qwen/sft_lr5e-5_s2", "sft", "Qwen/Qwen3-8B-Base", {"lr": 5e-5})

    # 1. No wandb_id.txt -> creates new ID with full config
    eb.upload_to_wandb("sft_icml", None, item, eval_dir, "math", ["extra"])
    assert (run_dir / "wandb_id.txt").read_text(encoding="utf-8").strip() == "gen12345"
    assert (eval_dir / ".wandb_uploaded").is_file()
    kw1, data1 = logged[-1]
    assert kw1["id"] == "gen12345" and kw1["config"]["method"] == "sft"
    assert data1["eval_t1.0/mean_avg@16"] == 41.2

    # 2. Existing wandb_id.txt -> resumes existing training run with config=None
    (run_dir / "wandb_id.txt").write_text("train999", encoding="utf-8")
    eb.upload_to_wandb("sft_icml", None, item, eval_dir, "math", [])
    kw2, _ = logged[-1]
    assert kw2["id"] == "train999" and kw2["config"] is None


def _item(tmp_path: Path, prompt_format: str | None, model: str) -> eb.CheckpointItem:
    args = {"prompt_format": prompt_format} if prompt_format else {}
    return eb.CheckpointItem(tmp_path, tmp_path / "ckpt", "math/m/run", "sft", model, args)


def test_math_prompt_is_never_guessed(tmp_path: Path):
    assert eb.infer_math_prompt(_item(tmp_path, "chat", "Qwen/Qwen3-8B-Base"), None) == "qwen-boxed"
    assert eb.infer_math_prompt(_item(tmp_path, None, "Qwen/Qwen2.5-Math-7B"), None) == "qwen-boxed"
    assert eb.infer_math_prompt(_item(tmp_path, "deepseek", "local/model"), None) == "deepseek-math"
    llama = _item(tmp_path, "llama", "meta-llama/Llama-3.2-3B")
    with pytest.raises(ValueError, match="--prompt"):
        eb.infer_math_prompt(llama, None)
    assert eb.infer_math_prompt(llama, "qwen-boxed") == "qwen-boxed"


@pytest.mark.parametrize("name", ["Qwen2ForCausalLM", "Qwen3ForCausalLM", "LlamaForCausalLM"])
def test_multi_gpu_checkpoints_get_the_real_architecture(tmp_path: Path, name: str):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": [f"FSDP{name}"]}), encoding="utf-8")
    before = config.read_text(encoding="utf-8")
    assert architecture_override(str(tmp_path)) == {"hf_overrides": {"architectures": [name]}}
    assert config.read_text(encoding="utf-8") == before
    config.write_text(json.dumps({"architectures": [name]}), encoding="utf-8")
    assert architecture_override(str(tmp_path)) == {}
    assert architecture_override("Qwen/Qwen3-8B-Base") == {}


def test_smoke_tests_do_not_pass_for_results(tmp_path: Path):
    args = eb.parse_args(["--limit", "20", "--wandb-project", "sft_icml"])
    item = _item(tmp_path, "chat", "Qwen/Qwen3-8B-Base")
    assert args.wandb_project == ""
    assert eb.eval_folder(item, 1.0, args.limit).name == "smoke20_eval_t1.0"
    assert eb.eval_folder(item, 1.0, None).name == "eval_t1.0"
    assert eb.eval_folder(item, 0.3, None).name == "eval_t0.3"


@pytest.mark.parametrize("project, shown", [(None, "WANDB:sft_icml"), ("", "SKIP_WB"), ("other", "WANDB:other")])
def test_wrapper_dry_run_and_wandb_switch(tmp_path: Path, project: str | None, shown: str):
    run = tmp_path / "Qwen3-8B-Base" / "sft_lr5e-5_s2"
    _make_hf_dir(run / "ckpt")
    env = {k: v for k, v in os.environ.items() if k != "WANDB_PROJECT"} | {"ROOTS": str(tmp_path)}
    if project is not None:
        env["WANDB_PROJECT"] = project
    out = subprocess.run(["bash", str(TBFT / "eval_baselines.sh"), "--dry-run"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert shown in out.stdout and f"--output_dir {run}/eval_t1.0 --prompt qwen-boxed" in out.stdout
