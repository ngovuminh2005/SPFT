import math

import pytest
import torch
import torch.nn.functional as F

from verl.trainer.bpft import beta_bpft_token_loss, beta_to_order


def _reference_loss(logits, ref_logits, targets, beta, kappa):
    """Naive float64 beta-BPFT from beta_bpft_theory.md, differentiated by autograd."""
    m = beta_to_order(beta)
    log_p = F.log_softmax(logits.double(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.double(), dim=-1)
    idx = targets.unsqueeze(-1)
    log_ratio = (log_p.gather(-1, idx) - log_p_ref.gather(-1, idx)).squeeze(-1)
    pos = F.softplus(-beta * log_ratio + math.log(kappa)) / beta
    x = torch.exp((log_p - log_p_ref) / m) / kappa  # r^{1/m} / kappa
    bracket = sum((-1) ** (m - 1 - j) * x**j / j for j in range(1, m)) + (-1) ** (m - 1) * torch.log1p(x)
    neg = (log_p_ref.exp() * m * kappa**m * bracket).sum(-1)
    return pos + neg


def _doc_sqrt_loss(logits, ref_logits, targets, kappa):
    """Section 4.1 formula for beta = 1/2."""
    log_p = F.log_softmax(logits.double(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.double(), dim=-1)
    idx = targets.unsqueeze(-1)
    lk = math.log(kappa)
    pos = 2 * F.softplus(0.5 * (log_p_ref.gather(-1, idx) - log_p.gather(-1, idx)).squeeze(-1) + lk)
    neg = 2 * (
        kappa * torch.exp(0.5 * (log_p + log_p_ref))
        - kappa**2 * log_p_ref.exp() * F.softplus(0.5 * (log_p - log_p_ref) - lk)
    ).sum(-1)
    return pos + neg


def _inputs(n=7, v=11, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    logits = (scale * torch.randn(n, v, generator=g, dtype=torch.float64)).float()
    ref_logits = (scale * torch.randn(n, v, generator=g, dtype=torch.float64)).float()
    targets = torch.randint(0, v, (n,), generator=g)
    return logits, ref_logits, targets


@pytest.mark.parametrize("beta", [1.0, 0.5, 1 / 3, 0.25])
@pytest.mark.parametrize("kappa", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("chunk_size", [1, 3, 1024])
def test_bpft_value_and_gradient_match_autograd(beta, kappa, chunk_size):
    logits, ref_logits, targets = _inputs()
    logits.requires_grad_(True)
    weights = torch.linspace(0.5, 1.5, logits.shape[0])

    loss, parts = beta_bpft_token_loss(logits, ref_logits, targets, beta, kappa, chunk_size)
    (loss * weights).sum().backward()

    ref_logits64 = logits.detach().double().requires_grad_(True)
    expected = _reference_loss(ref_logits64, ref_logits, targets, beta, kappa)
    (expected * weights.double()).sum().backward()

    torch.testing.assert_close(loss.double(), expected.detach(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(logits.grad.double(), ref_logits64.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(parts["pos"] + parts["neg"], loss.detach())
    assert ((parts["w_target"] > 0) & (parts["w_target"] < 1)).all()


def test_bpft_sqrt_matches_doc_formula():
    logits, ref_logits, targets = _inputs(seed=3)
    for kappa in (0.5, 1.0, 2.0):
        loss, _ = beta_bpft_token_loss(logits, ref_logits, targets, beta=0.5, kappa=kappa)
        torch.testing.assert_close(loss.double(), _doc_sqrt_loss(logits, ref_logits, targets, kappa), rtol=1e-4, atol=1e-5)


def test_bpft_gradient_matches_theorem2_closed_form():
    logits, ref_logits, targets = _inputs(seed=5)
    logits.requires_grad_(True)
    beta, kappa = 0.5, 2.0
    beta_bpft_token_loss(logits, ref_logits, targets, beta, kappa)[0].sum().backward()

    p = logits.detach().softmax(-1)
    w = torch.sigmoid(-beta * (logits.detach().log_softmax(-1) - ref_logits.log_softmax(-1)) + math.log(kappa))
    w_bar = (p * w).sum(-1, keepdim=True)
    w_a = w.gather(-1, targets[:, None])
    expected = -w_a * (F.one_hot(targets, p.shape[-1]) - p) + p * (w - w_bar)
    torch.testing.assert_close(logits.grad, expected, rtol=1e-5, atol=1e-6)


def test_bpft_expected_gradient_vanishes_at_expert():
    """Theorem 1: with pi_theta = pi_E, the expected gradient over a* ~ pi_E is zero."""
    v = 9
    torch.manual_seed(0)
    logits = torch.randn(1, v).repeat(v, 1).requires_grad_(True)
    ref_logits = torch.randn(1, v).repeat(v, 1)
    targets = torch.arange(v)
    pi_e = logits.detach()[0].softmax(-1)
    loss, _ = beta_bpft_token_loss(logits, ref_logits, targets, beta=0.5, kappa=1.0)
    (loss * pi_e).sum().backward()
    torch.testing.assert_close(logits.grad.sum(0), torch.zeros(v), atol=1e-6, rtol=0)


def test_bpft_is_finite_at_extremes_and_in_bf16():
    logits = torch.tensor([[60.0, -60.0, 0.0], [-80.0, 80.0, 0.0]], dtype=torch.bfloat16, requires_grad=True)
    ref_logits = torch.tensor([[-60.0, 60.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.bfloat16)
    targets = torch.tensor([0, 2])
    for beta in (1.0, 0.5, 0.25):
        logits.grad = None
        loss, _ = beta_bpft_token_loss(logits, ref_logits, targets, beta=beta, kappa=1.0)
        loss.sum().backward()
        assert torch.isfinite(loss).all()
        assert logits.grad.dtype == torch.bfloat16 and torch.isfinite(logits.grad).all()


def test_bpft_small_ratio_branch_is_accurate():
    """phi(r) ~ r for small r; the closed form alone would cancel catastrophically in fp32."""
    logits = torch.tensor([[0.0, -12.0, -18.0]])
    ref_logits = torch.tensor([[0.0, 0.0, 0.0]])
    targets = torch.tensor([0])
    for beta in (0.5, 0.25):
        loss, _ = beta_bpft_token_loss(logits, ref_logits, targets, beta=beta, kappa=1.0)
        expected = _reference_loss(logits, ref_logits, targets, beta, 1.0)
        torch.testing.assert_close(loss.double(), expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("beta", [0.0, 0.4, 1.5, float("nan")])
def test_bpft_rejects_unsupported_beta(beta):
    with pytest.raises(ValueError, match="beta"):
        beta_to_order(beta)


def test_bpft_rejects_nonpositive_kappa():
    logits, ref_logits, targets = _inputs()
    with pytest.raises(ValueError, match="kappa"):
        beta_bpft_token_loss(logits, ref_logits, targets, beta=0.5, kappa=0.0)
