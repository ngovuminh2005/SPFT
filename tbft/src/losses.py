"""Per-token losses. Every method is a weighted cross-entropy: loss_t = m_t * CE_t with a detached weight m_t.

method       m_t
-----------  ------------------------------------------------------------------------------------------------
sft          1
dft          p(y)                                                   p = online model
eaft         H_top20(p) / 3                                         H = entropy (top-20, renormalised)
idft         p(y) ^ clip(exp(-(log p(y) + H(p))), 0.1, 2)
talr         max(p(y) ^ (1 / tau), 0.01)                            tau = median per-sequence mean CE of the pack
asft         p(y), plus 0.05 * KL(p_ref || p)                       p_ref = frozen base model
prift_prob   p_ref(y)
prift_mass   1[ sum_{v: p_ref(v) <= p_ref(y)} p_ref(v) >= 0.5 ]
tbft         beta (R^(1+alpha) + R^-alpha) / (1 - p(y)) inside the clip, 0 outside,
             R = clip((odds p_ref(y) / odds p(y)) ^ beta, 1 - eps_low, 1 + eps_high)
"""
import math

import torch
import triton
import triton.language as tl

METHODS = ("sft", "dft", "eaft", "idft", "talr", "asft", "prift_prob", "prift_mass", "tbft")
CACHED_REFERENCE = ("prift_prob", "prift_mass", "tbft")  # need only per-token reference statistics
BLOCK = 4096


# ---------------------------------------------------------------- cross-entropy (fused fp32 kernels on bf16 logits)
@triton.jit
def _ce_forward(logits, stride, labels, lse_out, loss_out, entropy_out, n_cols, BLOCK: tl.constexpr, ENTROPY: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * stride
    offsets = tl.arange(0, BLOCK)
    run_max = tl.full([BLOCK], float("-inf"), tl.float32)
    run_sum = tl.zeros([BLOCK], tl.float32)
    run_ex = tl.zeros([BLOCK], tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + offsets
        inside = cols < n_cols
        x = tl.load(base + cols, mask=inside, other=float("-inf")).to(tl.float32)
        new_max = tl.maximum(run_max, x)
        scale = tl.where(run_max == float("-inf"), 0.0, tl.exp(run_max - new_max))
        e = tl.where(x == float("-inf"), 0.0, tl.exp(x - new_max))
        run_sum = run_sum * scale + e
        if ENTROPY:
            run_ex = run_ex * scale + tl.where(inside, e * x, 0.0)
        run_max = new_max
    row_max = tl.max(run_max, axis=0)
    rescale = tl.where(run_max == float("-inf"), 0.0, tl.exp(run_max - row_max))
    total = tl.sum(run_sum * rescale, axis=0)
    lse = row_max + tl.log(total)
    target = tl.load(base + tl.load(labels + row)).to(tl.float32)
    tl.store(lse_out + row, lse)
    tl.store(loss_out + row, lse - target)
    if ENTROPY:
        tl.store(entropy_out + row, lse - tl.sum(run_ex * rescale, axis=0) / total)


@triton.jit
def _ce_backward(logits, stride, labels, lse_in, grad_in, n_cols, BLOCK: tl.constexpr):
    # Overwrites the logits with d loss / d logits = (softmax - onehot) * grad.
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * stride
    lse = tl.load(lse_in + row)
    grad = tl.load(grad_in + row).to(tl.float32)
    label = tl.load(labels + row)
    offsets = tl.arange(0, BLOCK)
    for start in range(0, n_cols, BLOCK):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        g = (tl.exp(x - lse) - tl.where(cols == label, 1.0, 0.0)) * grad
        tl.store(base + cols, g.to(logits.dtype.element_ty), mask=mask)


@triton.jit
def _reference_stats(logits, stride, labels, logp_out, mass_out, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * stride
    target = tl.load(base + tl.load(labels + row)).to(tl.float32)
    offsets = tl.arange(0, BLOCK)
    run_max = tl.full([BLOCK], float("-inf"), tl.float32)
    total = tl.zeros([BLOCK], tl.float32)
    lower = tl.zeros([BLOCK], tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + offsets
        x = tl.load(base + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        new_max = tl.maximum(run_max, x)
        scale = tl.where(run_max == float("-inf"), 0.0, tl.exp(run_max - new_max))
        e = tl.where(x == float("-inf"), 0.0, tl.exp(x - new_max))
        total = total * scale + e
        lower = lower * scale + tl.where(x < target, e, 0.0)
        run_max = new_max
    row_max = tl.max(run_max, axis=0)
    rescale = tl.where(run_max == float("-inf"), 0.0, tl.exp(run_max - row_max))
    total_sum = tl.sum(total * rescale, axis=0)
    logp = target - row_max - tl.log(total_sum)
    tl.store(logp_out + row, logp)
    tl.store(mass_out + row, tl.sum(lower * rescale, axis=0) / total_sum + tl.exp(logp))


class _TokenCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, inplace, entropy):
        logits = logits.contiguous()
        n, vocab = logits.shape
        lse = torch.empty(n, dtype=torch.float32, device=logits.device)
        loss = torch.empty_like(lse)
        if n:
            _ce_forward[(n,)](logits, logits.stride(0), labels, lse, loss, lse if entropy is None else entropy, vocab,
                              BLOCK=BLOCK, ENTROPY=entropy is not None, num_warps=16)
        ctx.save_for_backward(logits, labels, lse)
        ctx.inplace = inplace
        return loss

    @staticmethod
    def backward(ctx, grad):
        logits, labels, lse = ctx.saved_tensors
        out = logits if ctx.inplace else logits.clone()
        if len(lse):
            _ce_backward[(len(lse),)](out, out.stride(0), labels, lse, grad.contiguous(), out.shape[1],
                                      BLOCK=BLOCK, num_warps=16)
        return out, None, None, None


def token_ce(logits, labels, inplace=True, entropy=None):
    """fp32 CE per token. ``inplace``: backward reuses the logits buffer for its gradient (logits are then gone).
    ``entropy``: optional (N,) fp32 buffer that receives the predictive entropy."""
    return _TokenCE.apply(logits, labels, inplace, entropy)


def reference_stats(logits, labels):
    """(N, 2) fp32: log p_ref(y) and the PriFT-mass score sum_{v: p_ref(v) < p_ref(y)} p_ref(v) + p_ref(y)."""
    logits = logits.contiguous()
    n, vocab = logits.shape
    logp = torch.empty(n, dtype=torch.float32, device=logits.device)
    mass = torch.empty_like(logp)
    if n:
        _reference_stats[(n,)](logits, logits.stride(0), labels, logp, mass, vocab, BLOCK=BLOCK, num_warps=16)
    return torch.stack([logp, mass], dim=-1)


class _KLToReference(torch.autograd.Function):
    """KL(p_ref || p) per token, fp32, computed CHUNK rows at a time."""
    CHUNK = 2048

    @staticmethod
    def forward(ctx, logits, ref_logits):
        out = torch.empty(len(logits), dtype=torch.float32, device=logits.device)
        for s in range(0, len(logits), _KLToReference.CHUNK):
            rows = slice(s, s + _KLToReference.CHUNK)
            log_p = torch.log_softmax(logits[rows].float(), -1)
            log_ref = torch.log_softmax(ref_logits[rows].float(), -1)
            out[rows] = (log_ref.exp() * (log_ref - log_p)).sum(-1)
        ctx.save_for_backward(logits, ref_logits)
        return out

    @staticmethod
    def backward(ctx, grad):
        logits, ref_logits = ctx.saved_tensors
        out = torch.empty_like(logits)
        for s in range(0, len(logits), _KLToReference.CHUNK):
            rows = slice(s, s + _KLToReference.CHUNK)
            diff = torch.softmax(logits[rows].float(), -1) - torch.softmax(ref_logits[rows].float(), -1)
            out[rows] = (diff * grad[rows, None]).to(out.dtype)
        return out, None


def kl_to_reference(logits, ref_logits):
    return _KLToReference.apply(logits, ref_logits.detach())


@torch.no_grad()
def topk_entropy(logits, k=20, chunk=4096):
    out = torch.empty(len(logits), dtype=torch.float32, device=logits.device)
    for s in range(0, len(logits), chunk):
        log_p = torch.log_softmax(torch.topk(logits[s:s + chunk], k, dim=-1).values.float(), -1)
        out[s:s + chunk] = -(log_p.exp() * log_p).sum(-1)
    return out


# ------------------------------------------------------------------------------------------------- token weights
P_FLOOR = 2.0 ** -24  # fp32 log p rounds to 0 below this 1 - p


def _one_minus_p(log_p):
    return (-torch.expm1(log_p.double().clamp(max=0.0))).clamp_min(P_FLOOR)


def _logit(log_p):
    q = _one_minus_p(log_p)
    return torch.log1p(-q) - torch.log(q)


def tbft_weight(log_p, ref_log_p, beta, alpha, eps_low, eps_high):
    """Returns (m, below, above). m * CE has exactly the gradient of the TBFT loss (proposal Eq. 14);
    below: p ran ahead of p_ref past the cap (R <= 1 - eps_low); above: p fell behind (R >= 1 + eps_high)."""
    log_r = beta * (_logit(ref_log_p) - _logit(log_p))
    low, high = math.log1p(-eps_low), math.log1p(eps_high)
    below, above = log_r <= low, log_r >= high
    log_r = log_r.clamp(low, high)
    m = beta * (torch.exp((1 + alpha) * log_r) + torch.exp(-alpha * log_r)) / _one_minus_p(log_p)
    return torch.where(below | above, 0.0, m).float(), below, above


@torch.no_grad()
def token_weights(method, ce, seq=None, entropy=None, ref=None, tbft=None):
    """ce: (N,) CE; seq: (N,) sequence id; entropy: full (idft) or top-20 (eaft); ref: (N, 2) reference_stats.
    Returns (weights, below, above); the last two are None except for tbft."""
    ce = ce.detach()
    if method == "tbft":
        return tbft_weight(-ce, ref[:, 0], **tbft)
    if method == "sft":
        m = torch.ones_like(ce)
    elif method in ("dft", "asft"):
        m = torch.exp(-ce)
    elif method == "eaft":
        m = entropy / 3.0
    elif method == "idft":
        m = torch.exp(-ce * torch.exp(ce - entropy).clamp(0.1, 2.0))
    elif method == "talr":
        count = torch.bincount(seq).float()
        mean_ce = torch.zeros_like(count).index_add(0, seq, ce)[count > 0] / count[count > 0]
        tau = torch.quantile(mean_ce, 0.5).clamp_min(1e-6)
        m = torch.exp(-ce / tau).clamp_min(0.01)
    elif method == "prift_prob":
        m = ref[:, 0].exp()
    elif method == "prift_mass":
        m = (ref[:, 1] >= 0.5).float()
    else:
        raise ValueError(method)
    return m, None, None
