"""Training and evaluation are separate processes but share one wandb run: its id is kept in <run folder>/wandb_id.txt.

    python src/wandb_utils.py <project> <run folder> <evaluation folder>     # adds summary.json to the run"""
import json
import os
import sys


def start_run(project, run_dir, config=None):
    """Opens the run of ``run_dir``, or creates it if there is none (the untrained base model)."""
    import wandb

    id_file = f"{run_dir}/wandb_id.txt"
    if config is None and os.path.exists(id_file):
        run_id = open(id_file).read().strip()
    else:
        run_id = wandb.util.generate_id()
        with open(id_file, "w") as f:
            f.write(run_id)
    options = dict(project=project, id=run_id, name=run_dir.removeprefix("outputs/"), resume="allow", config=config)
    try:
        return wandb.init(**options)
    except Exception as e:  # not logged in or no network: do not lose the run
        print(f"wandb online failed ({type(e).__name__}), logging offline; upload later with `wandb sync`", flush=True)
        return wandb.init(**options, mode="offline")


def main():
    project, run_dir, eval_dir = sys.argv[1:]
    summary = json.load(open(f"{eval_dir}/summary.json"))
    n, group, metrics = summary["n"], os.path.basename(eval_dir), {}  # group: eval_t0.3
    for key, value in summary.items():
        if key in ("model", "temperature", "n"):
            continue
        if isinstance(value, dict):
            metrics.update({f"{group}/{key}_{k}@{n}": v for k, v in value.items()})
        else:
            metrics[f"{group}/{key}"] = value
    run = start_run(project, run_dir)
    run.log(metrics)
    run.finish()


if __name__ == "__main__":
    main()
