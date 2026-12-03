"""Tempered Bregman Preference Fine-Tuning (beta-BPFT), see ``beta_bpft_theory.md``.

Per target position t with expert token a* (theory Sec. 2.3):

    l = (1/beta) softplus(-beta (log p_t - log p_t^ref) + log kappa)        # f_+
        + sum_v pi_ref(v) phi_{beta,kappa}(pi(v) / pi_ref(v))               # f_-

with phi'(r) = kappa / (kappa + r^beta). Closed-form phi exists for beta = 1/m
(m a positive integer), which is the supported family; beta = 1 and beta = 1/2
are the logistic and square-root variants.

The exact logit gradient (Theorem 2) is

    grad_z l = pi * (w - w_bar + w(a*)) - w(a*) e_{a*},
    w(v) = sigmoid(-beta (log pi(v) - log pi_ref(v)) + log kappa),  w_bar = E_pi[w].

``BetaBPFTLoss`` returns this gradient analytically and processes the vocabulary
tensors in token chunks, so it never stores [N, V] float32 intermediates for
backward. All math runs in float32 regardless of the logits dtype.
"""

import math

import torch
import torch.nn.functional as F

# Below this x = r^beta / kappa the closed form of phi suffers catastrophic
# cancellation (phi ~ r), so the Taylor tail of log1p is used instead.
_SERIES_THRESHOLD = 0.25
_SERIES_TERMS = 16  # 0.25**16 ~ 2e-10 relative truncation error


def beta_to_order(beta: float) -> int:
    """Return m with beta = 1/m, or raise if beta is outside the supported family."""
    beta = float(beta)
    if not math.isfinite(beta) or not 0.0 < beta <= 1.0:
        raise ValueError(f"BPFT beta must be in (0, 1], got {beta}")
    m = round(1.0 / beta)
    if abs(1.0 / m - beta) > 1e-6:
        raise ValueError(f"BPFT beta must be 1/m for a positive integer m (e.g. 1, 0.5, 0.25), got {beta}")
    return m


def _validate_kappa(kappa: float) -> float:
    kappa = float(kappa)
    if not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError(f"BPFT kappa must be finite and positive, got {kappa}")
    return kappa


def _ref_weighted_phi(log_p: torch.Tensor, log_p_ref: torch.Tensor, m: int, kappa: float) -> torch.Tensor:
    """Elementwise pi_ref(v) * phi_{1/m,kappa}(pi(v)/pi_ref(v)), computed in log space.

    With x = r^{1/m} / kappa, phi = m kappa^m B_m(x), where
    B_m(x) = (-1)^{m-1} [log1p(x) - sum_{j<m} (-1)^{j+1} x^j / j]
           = sum_{k>=0} (-1)^k x^{m+k} / (m+k)    (tail of the log1p series).
    """
    log_kappa = math.log(kappa)
    log_x = (log_p - log_p_ref) / m - log_kappa

    # Direct closed form, each term kept as exp(log pi_ref + j log x) to avoid overflow.
    direct = torch.exp(log_p_ref) * F.softplus(log_x)
    if m > 1:
        direct = direct * (1.0 if (m - 1) % 2 == 0 else -1.0)
        for j in range(1, m):
            sign = 1.0 if (m - 1 - j) % 2 == 0 else -1.0
            direct = direct + (sign / j) * torch.exp(log_p_ref + j * log_x)
    direct = direct * (m * kappa**m)

    if m == 1:
        # kappa * pi_ref * log1p(x) has no cancellation.
        return direct

    # pi_ref * m kappa^m x^m = m * pi, so the series branch is m * pi * S(x).
    x = torch.exp(log_x.clamp(max=math.log(_SERIES_THRESHOLD)))
    series = torch.full_like(x, 1.0 / (m + _SERIES_TERMS - 1))
    for k in range(_SERIES_TERMS - 2, -1, -1):
        series = 1.0 / (m + k) - x * series
    series = m * torch.exp(log_p) * series
    return torch.where(log_x < math.log(_SERIES_THRESHOLD), series, direct)


def _chunk_forward(logits, ref_logits, targets, m, kappa):
    beta = 1.0 / m
    log_kappa = math.log(kappa)
    log_p = F.log_softmax(logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    idx = targets.unsqueeze(-1)
    log_ratio_target = (log_p.gather(-1, idx) - log_p_ref.gather(-1, idx)).squeeze(-1)
    pos_arg = -beta * log_ratio_target + log_kappa
    pos = F.softplus(pos_arg) / beta
    neg = _ref_weighted_phi(log_p, log_p_ref, m, kappa).sum(dim=-1)
    return pos, neg, torch.sigmoid(pos_arg), log_ratio_target


def _chunk_grad(logits, ref_logits, targets, m, kappa):
    beta = 1.0 / m
    log_p = F.log_softmax(logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    p = torch.exp(log_p)
    w = torch.sigmoid(-beta * (log_p - log_p_ref) + math.log(kappa))
    w_bar = (p * w).sum(dim=-1, keepdim=True)
    idx = targets.unsqueeze(-1)
    w_target = w.gather(-1, idx)
    grad = p * (w - w_bar + w_target)
    grad.scatter_add_(-1, idx, -w_target)
    return grad


class BetaBPFTLoss(torch.autograd.Function):
    """Per-token beta-BPFT loss with an exact, chunked analytic backward.

    Inputs: logits [N, V] (requires grad), ref_logits [N, V] (treated as constant),
    targets [N]. Outputs (all float32, shape [N]): loss, positive term f_+,
    target preference weight w(a*), target log ratio log p_t - log p_t^ref.
    Only ``loss`` is differentiable.
    """

    @staticmethod
    def forward(ctx, logits, ref_logits, targets, beta, kappa, chunk_size):
        if logits.dim() != 2 or logits.shape != ref_logits.shape or targets.shape != logits.shape[:1]:
            raise ValueError("BPFT expects logits/ref_logits [N, V] and targets [N]")
        m = beta_to_order(beta)
        kappa = _validate_kappa(kappa)
        chunk_size = max(1, int(chunk_size))
        ref_logits = ref_logits.detach()
        targets = targets.to(device=logits.device, dtype=torch.long)

        outputs = [], [], [], []
        with torch.no_grad():
            for start in range(0, logits.shape[0], chunk_size):
                sl = slice(start, start + chunk_size)
                pos, neg, w_target, log_ratio = _chunk_forward(logits[sl], ref_logits[sl], targets[sl], m, kappa)
                for out, value in zip(outputs, (pos + neg, pos, w_target, log_ratio)):
                    out.append(value)
        loss, pos, w_target, log_ratio = (torch.cat(o) for o in outputs)

        ctx.save_for_backward(logits, ref_logits, targets)
        ctx.m, ctx.kappa, ctx.chunk_size = m, kappa, chunk_size
        ctx.mark_non_differentiable(pos, w_target, log_ratio)
        return loss, pos, w_target, log_ratio

    @staticmethod
    def backward(ctx, grad_loss, *_unused):
        logits, ref_logits, targets = ctx.saved_tensors
        grad_logits = None
        if ctx.needs_input_grad[0]:
            grad_logits = torch.empty_like(logits)
            with torch.no_grad():
                for start in range(0, logits.shape[0], ctx.chunk_size):
                    sl = slice(start, start + ctx.chunk_size)
                    grad = _chunk_grad(logits[sl], ref_logits[sl], targets[sl], ctx.m, ctx.kappa)
                    grad_logits[sl] = (grad * grad_loss[sl].float().unsqueeze(-1)).to(logits.dtype)
        return grad_logits, None, None, None, None, None


def beta_bpft_token_loss(logits, ref_logits, targets, beta=0.5, kappa=1.0, chunk_size=1024):
    """Return unreduced per-token loss and detached diagnostics; callers apply the mask."""
    loss, pos, w_target, log_ratio = BetaBPFTLoss.apply(logits, ref_logits, targets, beta, kappa, chunk_size)
    return loss, {"pos": pos, "neg": loss.detach() - pos, "w_target": w_target, "log_ratio": log_ratio}
