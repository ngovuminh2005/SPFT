"""Cache of the frozen base model's per-token statistics (log p_ref(y), PriFT-mass score).

The base model never changes, so one forward over the training set replaces a second model during training. The cache
is keyed by model, data file and tokenisation, and is shared by every method, seed and hyper-parameter."""
import hashlib
import json
import os
import shutil

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from data import build_pack, plan_packs
from losses import reference_stats


class ReferenceCache:
    def __init__(self, directory):
        self.offsets = np.load(f"{directory}/offsets.npy")
        self.values = np.load(f"{directory}/values.npy", mmap_mode="r")

    def lookup(self, pack):
        rows = [self.values[self.offsets[i] : self.offsets[i + 1]] for i in pack["index"]]
        if [len(r) for r in rows] != pack["counts"]:
            raise RuntimeError("reference cache does not match the training data")
        return torch.from_numpy(np.concatenate(rows)).to(pack["labels"].device, non_blocking=True)


def cache_directory(root, model, data_file, max_length, prompt_format):
    with open(data_file, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()
    key = json.dumps([str(model), digest, max_length, prompt_format])
    return os.path.join(root, f"{os.path.basename(str(model).rstrip('/'))}-{hashlib.sha256(key.encode()).hexdigest()[:12]}")


@torch.no_grad()
def load_or_build(directory, model, dataset, budget, device, micro=8, chunk=256):
    """``model`` must still hold the base weights. Every rank scores its share; rank 0 merges the parts."""
    rank, world = dist.get_rank(), dist.get_world_size()
    done = torch.tensor(int(os.path.isfile(f"{directory}/offsets.npy")), device=device)
    dist.broadcast(done, 0)
    if not done:
        tmp = directory + ".tmp"
        if rank == 0:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
        dist.barrier()
        # ceil(size / world) samples on every rank (the last ones wrap around), so all ranks run the same loop.
        mine = [i % len(dataset) for i in range(rank, -(-len(dataset) // world) * world, world)]
        loader = torch.utils.data.DataLoader(dataset, batch_size=chunk, sampler=mine, num_workers=8, collate_fn=list)
        index, counts, values = [], [], []
        model.eval()
        for samples in tqdm(loader, desc="reference cache", disable=rank != 0):
            micros = [samples[i : i + micro] for i in range(0, len(samples), micro)]
            n_packs = torch.tensor(len(plan_packs(micros, budget)), device=device)
            dist.all_reduce(n_packs, dist.ReduceOp.MAX)
            for group in plan_packs(micros, budget, int(n_packs)):
                pack = build_pack(group, device)
                with torch.autocast("cuda", torch.bfloat16):
                    logits = model(**pack["inputs"]).logits[0]
                values.append(reference_stats(logits, pack["labels"]).cpu().numpy())
                index += pack["index"]
                counts += pack["counts"]
        model.train()
        np.savez(f"{tmp}/part{rank}.npz", index=index, counts=counts, values=np.concatenate(values))
        dist.barrier()
        if rank == 0:
            rows = [None] * len(dataset)
            for r in range(world):
                part = np.load(f"{tmp}/part{r}.npz")
                for i, v in zip(part["index"], np.split(part["values"], np.cumsum(part["counts"])[:-1])):
                    rows[i] = v
                os.remove(f"{tmp}/part{r}.npz")
            np.save(f"{tmp}/values.npy", np.concatenate(rows))
            np.save(f"{tmp}/offsets.npy", np.cumsum([0] + [len(r) for r in rows]))
            os.replace(tmp, directory)
        dist.barrier()
    if rank == 0:
        print(f"reference cache: {directory}", flush=True)
    return ReferenceCache(directory)
