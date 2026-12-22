"""Fine-tunes a causal LM with one of the token-weighted SFT losses in losses.py, on 1..N GPUs of one node.

    torchrun --standalone --nproc_per_node=4 src/train.py --model Qwen/Qwen2.5-Math-7B --method tbft ...

FSDP2 with bf16 parameters. The global batch is split evenly over the GPUs, and the loss is normalised per micro-batch,
so the gradient does not depend on the number of GPUs."""
import argparse
import datetime
import json
import os
import time

import torch
import torch.distributed as dist
from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import (AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup,
                          get_linear_schedule_with_warmup)

from data import SFTData, StepSampler, build_pack, plan_packs
from losses import CACHED_REFERENCE, METHODS, kl_to_reference, token_ce, token_weights, topk_entropy
from reference import cache_directory, load_or_build

ASFT_KL = 0.05


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id or local folder")
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--train_file", required=True, help="parquet with the columns prompt, response")
    ap.add_argument("--output_dir", required=True, help="metrics.jsonl and the final checkpoint in ckpt/")
    ap.add_argument("--cache_dir", required=True, help="reference statistics (prift_*, tbft)")
    ap.add_argument("--prompt_format", default="chat", choices=("chat", "alpaca", "deepseek"))
    ap.add_argument("--max_length", type=int, required=True)
    ap.add_argument("--batch_size", type=int, required=True, help="global batch size (all GPUs)")
    ap.add_argument("--micro_batch_size", type=int, required=True, help="sequences per loss normalisation")
    ap.add_argument("--tokens_per_forward", type=int, default=16384, help="memory knob; does not change the gradient")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--warmup_ratio", type=float, required=True)
    ap.add_argument("--schedule", default="cosine", choices=("cosine", "linear"))
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no_gradient_checkpointing", action="store_true", help="faster, needs more memory")
    ap.add_argument("--wandb_project", default="", help="empty: only metrics.jsonl")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--tbft_beta", type=float, default=0.1)
    ap.add_argument("--tbft_alpha", type=float, default=1.0)
    ap.add_argument("--tbft_eps_low", type=float, default=0.2)
    ap.add_argument("--tbft_eps_high", type=float, default=9.0)
    return ap.parse_args()


def load_model(path, device):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={"": device},
                                                 attn_implementation="flash_attention_2")
    _apply_liger_kernel_to_instance(model=model)
    return model


def shard(model, mesh):
    policy = {"mesh": mesh, "mp_policy": MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)}
    for layer in model.model.layers:
        fully_shard(layer, **policy)
    if not model.config.tie_word_embeddings:
        fully_shard(model.model.embed_tokens, **policy)
    fully_shard(model, **policy)


def train_step(model, reference_model, cache, micros, args, tbft, device):
    """Forward/backward over this rank's share of the batch. Returns summed statistics:
    tokens, CE, weight, zero-weight tokens, and for TBFT the tokens clipped below / above."""
    n_packs = torch.tensor(len(plan_packs(micros, args.tokens_per_forward)), device=device)
    dist.all_reduce(n_packs, dist.ReduceOp.MAX)
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    for group in plan_packs(micros, args.tokens_per_forward, int(n_packs)):
        pack = build_pack(group, device)
        labels = pack["labels"]
        with torch.autocast("cuda", torch.bfloat16):
            ref_logits = None
            if reference_model is not None:
                with torch.no_grad():
                    ref_logits = reference_model(**pack["inputs"]).logits[0]
            logits = model(**pack["inputs"]).logits[0]
        entropy = None
        if args.method == "eaft":
            entropy = topk_entropy(logits.detach())
        elif args.method == "idft":
            entropy = torch.empty(len(labels), dtype=torch.float32, device=device)
        ce = token_ce(logits, labels, inplace=ref_logits is None, entropy=entropy if args.method == "idft" else None)
        weights, below, above = token_weights(args.method, ce, pack["seq"], entropy, cache and cache.lookup(pack), tbft)
        loss = ce * weights
        if ref_logits is not None:
            loss = loss + ASFT_KL * kl_to_reference(logits, ref_logits)
        del logits, ref_logits
        ((loss * pack["scale"]).sum() / len(micros)).backward()
        stats = [torch.tensor(len(labels), device=device), ce.detach().sum(), weights.sum(), (weights == 0).sum()]
        stats += [below.sum(), above.sum()] if below is not None else [torch.zeros((), device=device)] * 2
        totals += torch.stack([s.double() for s in stats])
    return totals


def main():
    args = parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=1))
    rank, world = dist.get_rank(), dist.get_world_size()
    if args.batch_size % (args.micro_batch_size * world):
        raise ValueError(f"batch_size {args.batch_size} must be divisible by micro_batch_size {args.micro_batch_size} x {world} GPUs")
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = SFTData(args.train_file, tokenizer, args.max_length, args.prompt_format)
    sampler = StepSampler(len(dataset), args.batch_size, rank, world, args.seed, args.epochs)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=8, collate_fn=list)
    total_steps = len(sampler)

    model = load_model(args.model, device)
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    if world > 1:
        shard(model, init_device_mesh("cuda", (world,)))
    model.train()

    cache = reference_model = None
    if args.method in CACHED_REFERENCE:
        directory = cache_directory(args.cache_dir, args.model, args.train_file, args.max_length, args.prompt_format)
        cache = load_or_build(directory, model, dataset, 2 * args.tokens_per_forward, device)
        torch.cuda.empty_cache()
    elif args.method == "asft":  # KL needs the full reference distribution: one frozen copy per GPU
        reference_model = load_model(args.model, device).eval().requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                                  weight_decay=args.weight_decay, fused=True)
    make_schedule = get_cosine_schedule_with_warmup if args.schedule == "cosine" else get_linear_schedule_with_warmup
    scheduler = make_schedule(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    tbft = {"beta": args.tbft_beta, "alpha": args.tbft_alpha, "eps_low": args.tbft_eps_low, "eps_high": args.tbft_eps_high}

    log_file = wandb = None
    if rank == 0:
        print(f"{args.method}: {len(dataset)} samples, {total_steps} steps, {world} GPU(s)", flush=True)
        os.makedirs(args.output_dir, exist_ok=True)
        with open(f"{args.output_dir}/args.json", "w") as f:
            json.dump({**vars(args), "gpus": world}, f, indent=2)
        log_file = open(f"{args.output_dir}/metrics.jsonl", "w")
        if args.wandb_project:
            import wandb
            options = dict(project=args.wandb_project, name=args.run_name or None, config=vars(args))
            try:
                wandb.init(**options)
            except Exception as e:  # not logged in or no network: do not lose the run
                print(f"wandb online failed ({type(e).__name__}), logging offline; upload later with `wandb sync`", flush=True)
                wandb.init(**options, mode="offline")

    for step, samples in enumerate(loader, 1):
        start = time.time()
        micros = [samples[i : i + args.micro_batch_size] for i in range(0, len(samples), args.micro_batch_size)]
        totals = train_step(model, reference_model, cache, micros, args, tbft, device)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norm = float(grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm)
        lr = scheduler.get_last_lr()[0]
        if grad_norm < float("inf"):
            optimizer.step()
        elif rank == 0:
            print(f"step {step}: grad_norm {grad_norm}, update skipped", flush=True)
        optimizer.zero_grad()
        scheduler.step()

        dist.all_reduce(totals)
        tokens, ce, weight, zero, below, above = totals.tolist()
        if rank == 0:
            row = {"step": step, "ce": ce / tokens, "weight_mean": weight / tokens, "weight_zero": zero / tokens,
                   "grad_norm": grad_norm, "lr": lr, "seconds": round(time.time() - start, 2),
                   "memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            if args.method == "tbft":
                row.update(clip_below=below / tokens, clip_above=above / tokens)
            log_file.write(json.dumps(row) + "\n")
            log_file.flush()
            if wandb:
                wandb.log(row, step=step)
            if step == 1 or step % 10 == 0 or step == total_steps:
                print("  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
        if step == args.max_steps:
            break

    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        partial = f"{args.output_dir}/ckpt.partial"  # renamed when complete, so an interrupted save is never evaluated
        model.save_pretrained(partial, state_dict=state)
        tokenizer.save_pretrained(partial)
        os.rename(partial, f"{args.output_dir}/ckpt")
        if wandb:
            wandb.finish()
        print(f"saved {args.output_dir}/ckpt", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
