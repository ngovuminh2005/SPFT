"""Data-parallel vLLM generation: one engine per visible GPU, prompts split evenly over the engines."""
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import tempfile


def visible_gpus():
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if devices:
        return devices.split(",")
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True).split()


def architecture_override(model):
    """Checkpoints trained on several GPUs were saved with the class name of FSDP2 (FSDPQwen2ForCausalLM), which vLLM cannot
    load. Returns the engine argument that gives the real name; the checkpoint itself is not changed."""
    path = f"{model}/config.json"
    if not os.path.isfile(path):  # a Hugging Face id
        return {}
    with open(path) as f:
        names = json.load(f).get("architectures") or []
    fixed = [name.removeprefix("FSDP") for name in names]
    return {"hf_overrides": {"architectures": fixed}} if fixed != names else {}


def _worker(model, jobs, engine_args, seed, out_path):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", seed=seed, **engine_args)
    prompts = [p for job in jobs for p in job["prompts"]]
    params = [SamplingParams(**job["sampling"]) for job in jobs for _ in job["prompts"]]
    outputs = [[c.text for c in o.outputs] for o in llm.generate(prompts, params)] if prompts else []
    with open(out_path + ".tmp", "wb") as f:
        pickle.dump(outputs, f)
    os.replace(out_path + ".tmp", out_path)
    llm.llm_engine.engine_core.shutdown()
    os._exit(0)  # vLLM 0.8.5 can hang in its exit handlers


def generate(model, jobs, seed=0, **engine_args):
    """``jobs``: list of {"prompts": [...], "sampling": {SamplingParams arguments}}. Returns, per job, a list with the
    ``n`` sampled texts of every prompt."""
    gpus = visible_gpus()
    engine_args = {"gpu_memory_utilization": 0.9, **architecture_override(model), **engine_args}
    context = mp.get_context("spawn")
    original = os.environ.get("CUDA_VISIBLE_DEVICES")
    with tempfile.TemporaryDirectory() as tmp:
        workers = []
        for r, gpu in enumerate(gpus):
            part = [{**job, "prompts": job["prompts"][r :: len(gpus)]} for job in jobs]
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # inherited by the spawned process
            workers.append(context.Process(target=_worker, args=(model, part, engine_args, seed + r, f"{tmp}/{r}")))
            workers[-1].start()
        if original is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = original
        for w in workers:
            w.join()
        if not all(os.path.isfile(f"{tmp}/{r}") for r in range(len(gpus))):
            raise RuntimeError("a vLLM worker failed, see its log above")
        parts = [pickle.load(open(f"{tmp}/{r}", "rb")) for r in range(len(gpus))]
    results = []
    for job in jobs:
        merged = [None] * len(job["prompts"])
        for r, part in enumerate(parts):
            n = len(merged[r :: len(gpus)])
            merged[r :: len(gpus)], parts[r] = part[:n], part[n:]
        results.append(merged)
    return results
