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

The best setting on Qwen2.5-Math-1.5B is `lr = 5e-5, beta = 0.1`. It runs first; the other values search around it. Every
combination is run: by default 2 learning rates x 3 betas = 6 runs per model.

```bash
bash sweep_math.sh Qwen/Qwen2.5-Math-7B
bash sweep_math.sh Qwen/Qwen3-8B-Base
```

> If a sweep stops, run the same command again. Finished runs are skipped.

## 4. Additional runs (23/12/2026)

Set `GPUS` at the top of each script. The runs are listed in `RUNS`; delete a line to leave that run out.

**DeepSeekMath-7B-Instruct**: the untrained model, 8 baselines and 8 TBFT runs. The untrained model and the baselines are
evaluated at `t = 1.0`, as in the PriFT paper; TBFT at `t = 0.3` and `t = 1.0`.

```bash
bash sweep_deepseek_instruct.sh
```

The first run is the untrained model. PriFT reports Avg@16 16.17, Pass@16 47.45 for it at `t = 1.0`; check this before the rest.

| TBFT run | `lr` | `beta` | `eps_low` | `eps_high` | Why |
|---|---|---|---|---|---|
| 1 | `5e-5` | `0.15` | `0.2` | `9` | Best setting on Qwen3-8B (`cap = 1.49`) |
| 2 | `5e-5` | `0.2` | `0.2` | `9` | Tighter cap (`1.12`) for an instruct model |
| 3 | `5e-5` | `0.25` | `0.2` | `9` | Tighter still (`0.89`) |
| 4 | `5e-5` | `0.1` | `0.2` | `9` | Wider cap (`2.23`, best on Qwen2.5-Math-1.5B and 7B) |
| 5 | `5e-5` | `0.3` | `0.36` | `9` | Same cap (`1.49`), twice the pull back to the base model |
| 6 | `5e-5` | `0.15` | `0.2` | `0.85` | Code instruct forgetting cutoff (`c_down = 4.10`) scaled to `beta = 0.15` |
| 7 | `5e-5` | `0.15` | `0.2` | `0.28` | Raw code instruct `eps_high` (stronger low-`p_ref` cutoff) |
| 8 | `3e-5` | `0.15` | `0.2` | `9` | Lower learning rate (`3e-5` was best on Qwen2.5-Math-7B) |

**Qwen3-8B**: 8 TBFT runs around the best one so far, `lr = 5e-5, beta = 0.15, eps_low = 0.2, eps_high = 9` (Avg@16 39.09,
Pass@16 63.59 at `t = 0.3`).

```bash
bash sweep_qwen3_additional.sh
```

| Run | `lr` | `beta` | `eps_low` | `eps_high` | Why |
|---|---|---|---|---|---|
| 1 | `5e-5` | `0.2` | `0.2` | `9` | Larger beta was better at both learning rates (`cap = 1.12`) |
| 2 | `5e-5` | `0.25` | `0.2` | `9` | Same direction, further (`cap = 0.89`) |
| 3 | `5e-5` | `0.3` | `0.2` | `9` | Brackets the upper beta boundary at `5e-5` (`cap = 0.74`) |
| 4 | `3e-5` | `0.2` | `0.2` | `9` | `3e-5` scored higher on MATH, Minerva and Olympiad at `beta = 0.15` |
| 5 | `3e-5` | `0.25` | `0.2` | `9` | Tighter cap at `3e-5` (`cap = 0.89`) |
| 6 | `3e-5` | `0.3` | `0.2` | `9` | Completes the symmetric `2 lr x 6 beta` grid (`cap = 0.74`) |
| 7 | `5e-5` | `0.3` | `0.36` | `9` | Twice the beta, while tokens stop training at the same point as in the best run |
| 8 | `5e-5` | `0.15` | `0.2` | `0.85` | Filters extreme conflicting low-`p_ref` tokens (`c_down = 4.10`) |

**PriFT on Qwen3-8B and Qwen2.5-Math-7B**: PriFT-mass and PriFT-prob with the same seed and settings as the TBFT runs (4 runs),
evaluated at `t = 1.0`.

```bash
bash sweep_qwen_prift.sh
```

| PriFT paper, `t = 1.0` (Avg@16 / Pass@16) | Qwen3-8B | Qwen2.5-Math-7B |
|---|---|---|
| PriFT-mass | 39.21 / 65.58 | 40.67 / 69.60 |
| PriFT-prob | 36.65 / 63.77 | 39.65 / 68.62 |

All runs use seed 2.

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
