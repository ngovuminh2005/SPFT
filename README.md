# TBFT sweep on math (NuminaMath-CoT 100k)

Tunes TBFT on Qwen2.5-Math-7B, Qwen3-8B and DeepSeekMath-7B-Instruct. Each run trains for 1 epoch, evaluates at `t = 0.3`, and logs both to
the same wandb run.

## 1. Install

From the root of the repository (all later steps also run inside `tbft/`):

```bash
cd tbft

conda create --prefix ./env python=3.10 -y
conda activate ./env

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

wandb login
```

Instead of `wandb login`, you can put the API key in `wandb_key.txt` at the root of the repository.

## 2. Prepare the data

```bash
bash prepare_data.sh
```

## 3. Run the sweep

The model is a command-line argument. Everything else is set at the top of `tbft/sweep_math.sh`:

| Parameter | Default | Meaning |
|---|---|---|
| `GPUS` | `0,1,2,3` | **Set this for your server.** GPUs used for training and evaluation |
| `TOKENS_PER_FORWARD` | `16384` | Lower it (e.g. `8192`) if you run out of GPU memory; results do not change |
| `KEEP_CKPT` | `1` | `0` deletes each checkpoint after its evaluation |
| `WANDB_PROJECT` | `sft_icml` | wandb project; leave empty to disable wandb |
| `LRS` | `5e-5 3e-5` | Learning rate |
| `BETAS` | `0.1 0.07 0.15` | Larger stays closer to the base model, smaller learns more freely |
| `ALPHAS` | `1` | Loss shape: larger puts more weight on tokens far from the base model |
| `EPS_LOWS` | `0.2` | When to stop training a token that is ahead of the base model: larger stops later |
| `EPS_HIGHS` | `9` | When to skip a token that fell behind the base model: larger skips fewer |

Every combination is run (by default 2 learning rates x 3 betas = 6 runs per model):

```bash
bash sweep_math.sh Qwen/Qwen2.5-Math-7B
bash sweep_math.sh Qwen/Qwen3-8B-Base
```

> If a sweep stops, run the same command again. Finished runs are skipped.

## 4. Additional sweeps

Set `GPUS` at the top of each script. Edit `RUNS` (or `MODELS` / `METHODS`) to run a subset.

```bash
bash sweep_deepseek_instruct.sh   # DeepSeekMath-7B-Instruct: base, 15 TBFT runs, 8 baselines
bash sweep_qwen3_additional.sh    # Qwen3-8B-Base: 8 additional TBFT runs
bash sweep_qwen_prift.sh          # Qwen3-8B-Base and Qwen2.5-Math-7B: PriFT-mass and PriFT-prob
bash sweep_qwen3_additional_p16.sh   # Qwen3-8B-Base: 20 additional TBFT runs for pass@16, eval at t = 0.3 and t = 0.5
bash sweep_qwen25_additional_p16.sh  # Qwen2.5-Math-7B: 20 additional TBFT runs for pass@16, eval at t = 0.3 and t = 0.5
```

## 5. Results

```bash
python results.py outputs/math
```

Each run is saved in:

```text
tbft/outputs/math/<model>/<run>/
```

It contains the checkpoint (about 16 GB), the logs and the scores (`eval_t0.3/summary.json`). On wandb, the scores are under
`eval_t0.3/...`.

## 6. Evaluate already-trained baseline checkpoints (and log to wandb)

To evaluate existing baseline checkpoints without retraining and upload all scores to wandb (reusing `wandb_id.txt` if present, or creating a new run), see [`tbft/EVAL_BASELINES.md`](tbft/EVAL_BASELINES.md):

```bash
cd tbft
ROOTS="outputs/math" bash eval_baselines.sh --dry-run
GPUS=0,1,2,3 WANDB_PROJECT=sft_icml bash eval_baselines.sh
```
