"""SFT data: tokenisation, the GPU-count independent batch order, and padding-free packing."""
import pandas as pd
import torch

ALPACA = ("Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
          "### Instruction:\n{}\n\n### Response:\n")
DEEPSEEK = "User: {}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"


def format_prompt(tokenizer, prompt, prompt_format):
    """chat: the tokenizer's chat template. alpaca / deepseek: plain text, for the base models without a template
    (LLaMA-2 / DeepSeekMath; the latter is the evaluation prompt deepseek-math)."""
    if prompt_format == "alpaca":
        return (tokenizer.bos_token or "") + ALPACA.format(prompt)
    if prompt_format == "deepseek":
        return tokenizer.bos_token + DEEPSEEK.format(prompt)
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)


class SFTData(torch.utils.data.Dataset):
    """Parquet file with string columns ``prompt`` and ``response``; items are (index, token ids, prompt length)."""

    def __init__(self, path, tokenizer, max_length, prompt_format):
        frame = pd.read_parquet(path, columns=["prompt", "response"])
        self.prompts, self.responses = frame["prompt"].tolist(), frame["response"].tolist()
        self.tokenizer, self.max_length, self.prompt_format = tokenizer, max_length, prompt_format

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, i):
        text = format_prompt(self.tokenizer, self.prompts[i], self.prompt_format)
        prompt = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        space = " " if self.prompt_format == "deepseek" else ""  # "Assistant: <answer>"
        response = self.tokenizer(space + self.responses[i], add_special_tokens=False)["input_ids"]
        ids = (prompt + response + [self.tokenizer.eos_token_id])[: self.max_length]
        return i, torch.tensor(ids), len(prompt)


class StepSampler:
    """Yields the micro-batches of one optimizer step for this rank: rank r takes the r-th contiguous block of the
    global batch. Micro-batches (the unit of loss normalisation) are therefore the same for every number of GPUs."""

    def __init__(self, size, batch_size, rank, world, seed, epochs):
        self.size, self.batch_size, self.rank, self.world, self.seed, self.epochs = size, batch_size, rank, world, seed, epochs

    def __len__(self):
        return self.size // self.batch_size * self.epochs

    def __iter__(self):
        local = self.batch_size // self.world
        for epoch in range(self.epochs):
            order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
            for start in range(0, self.size - self.batch_size + 1, self.batch_size):
                first = start + self.rank * local
                yield order[first : first + local]


def plan_packs(micros, budget, min_packs=1):
    """Groups consecutive micro-batches into forwards of at most ``budget`` tokens, then splits the largest groups
    until there are ``min_packs`` (FSDP needs the same number of forwards on every rank)."""
    packs, tokens = [], 0
    for micro in micros:
        n = sum(len(ids) for _, ids, _ in micro)
        if packs and tokens + n <= budget:
            packs[-1].append(micro)
            tokens += n
        else:
            packs.append([micro])
            tokens = n
    while len(packs) < min_packs:
        i = max(range(len(packs)), key=lambda j: len(packs[j]))
        half = len(packs[i]) // 2
        if half == 0:
            raise ValueError("cannot split packs further")
        packs[i : i + 1] = [packs[i][:half], packs[i][half:]]
    return packs


def build_pack(micros, device):
    """Concatenates samples without padding (position_ids restart per sample, which is how flash attention separates
    them). ``keep`` are the positions that predict a response token; scale = 1 / #response tokens of the micro-batch."""
    ids, positions, keep, labels, seq, scale, index, counts = [], [], [], [], [], [], [], []
    offset = 0
    for micro in micros:
        n_micro = sum(max(len(t) - max(p, 1), 0) for _, t, p in micro)
        for i, tokens, prompt_len in micro:
            first = max(prompt_len, 1)
            n = max(len(tokens) - first, 0)
            ids.append(tokens)
            positions.append(torch.arange(len(tokens)))
            keep.append(torch.arange(offset + first - 1, offset + first - 1 + n))
            labels.append(tokens[first:])
            seq.append(torch.full((n,), len(seq)))
            scale.append(torch.full((n,), 1.0 / max(n_micro, 1)))
            index.append(i)
            counts.append(n)
            offset += len(tokens)
    cat = lambda parts: torch.cat(parts).to(device, non_blocking=True)  # noqa: E731
    inputs = {"input_ids": cat(ids)[None], "position_ids": cat(positions)[None], "logits_to_keep": cat(keep), "use_cache": False}
    return {"inputs": inputs, "labels": cat(labels), "seq": cat(seq), "scale": cat(scale), "index": index, "counts": counts}
