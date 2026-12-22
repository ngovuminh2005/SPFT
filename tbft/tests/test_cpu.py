"""CPU checks of batching, packing and token weights.   Run: python -m pytest -q tests/test_cpu.py"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import StepSampler, build_pack, plan_packs  # noqa: E402
from losses import token_weights  # noqa: E402


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_micro_batches_do_not_depend_on_gpu_count(world):
    def steps(w):
        ranks = [list(StepSampler(1000, 64, r, w, seed=2, epochs=2)) for r in range(w)]
        return [sum((rank[s] for rank in ranks), []) for s in range(len(ranks[0]))]

    assert steps(world) == steps(1)
    assert len(steps(world)) == 2 * (1000 // 64)


def test_pack_positions_labels_and_scale():
    a, b, c = torch.arange(10, 15), torch.arange(20, 24), torch.arange(30, 33)
    pack = build_pack([[(0, a, 2), (1, b, 3)], [(2, c, 3)]], "cpu")  # c: the prompt fills max_length, no response
    ids = pack["inputs"]["input_ids"][0]
    assert pack["labels"].tolist() == [12, 13, 14, 23]
    assert ids[pack["inputs"]["logits_to_keep"]].tolist() == [11, 12, 13, 22]
    assert pack["inputs"]["position_ids"][0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2]
    assert pack["seq"].tolist() == [0, 0, 0, 1] and pack["counts"] == [3, 1, 0]
    assert pack["scale"].tolist() == [0.25] * 4


def test_plan_packs():
    micros = [[(0, torch.zeros(n), 1)] for n in (5, 5, 5, 20, 5)]
    assert [len(p) for p in plan_packs(micros, 10)] == [2, 1, 1, 1]
    assert [len(p) for p in plan_packs(micros, 100, min_packs=3)] == [1, 1, 3] or len(plan_packs(micros, 100, min_packs=3)) == 3


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_tbft_weight_gives_the_gradient_of_the_loss(alpha):
    """autograd of proposal Eq. 12 / 13 with the clip of Eq. 11, versus m * (softmax - onehot)."""
    beta, eps_low, eps_high = 0.15, 0.5, 4.0
    torch.manual_seed(0)
    z = (3 * torch.randn(500, 7, dtype=torch.float64)).requires_grad_()
    ref = torch.log_softmax(3 * torch.randn(500, 7, dtype=torch.float64), -1)[:, 0]
    log_p = torch.log_softmax(z, -1)[:, 0]
    p, q = log_p.exp(), ref.exp()
    r = (((1 - p) * q) / ((1 - q) * p)) ** beta
    r = r.clamp(1 - eps_low, 1 + eps_high)
    loss = r + r.log() - 1 if alpha == 0 else r ** (1 + alpha) / (1 + alpha) - r ** -alpha / alpha
    grad = torch.autograd.grad(loss.sum(), z, retain_graph=True)[0]
    m, below, above = token_weights("tbft", -log_p, ref=ref[:, None],
                                    tbft=dict(beta=beta, alpha=alpha, eps_low=eps_low, eps_high=eps_high))
    assert below.any() and above.any() and (m[below | above] == 0).all()
    ours = torch.autograd.grad((m.double() * -log_p).sum(), z)[0]
    torch.testing.assert_close(ours, grad, rtol=1e-5, atol=1e-7)


def test_weights_match_the_definitions():
    p = torch.tensor([0.5, 0.01, 0.9, 0.2])
    ref = torch.stack([torch.tensor([0.3, 0.6, 0.05, 0.2]).log(), torch.tensor([0.49, 0.5, 1.0, 0.1])], -1)
    weight = lambda method, **kw: token_weights(method, -p.log(), **kw)[0].tolist()  # noqa: E731
    assert weight("sft") == [1, 1, 1, 1]
    assert weight("dft") == pytest.approx(p.tolist())
    assert weight("prift_prob", ref=ref) == pytest.approx([0.3, 0.6, 0.05, 0.2])
    assert weight("prift_mass", ref=ref) == [0, 1, 1, 0]
    assert weight("eaft", entropy=torch.full((4,), 1.5)) == pytest.approx([0.5] * 4)
    h = torch.tensor([0.7, 0.1, 0.4, 1.0])
    assert weight("idft", entropy=h) == pytest.approx((p ** torch.exp(-(p.log() + h)).clamp(0.1, 2)).tolist())
    seq = torch.tensor([0, 0, 1, 1])
    tau = ((-p.log())[:2].mean().item() + 0) , (-p.log())[2:].mean().item()
    tau = sum(tau) / 2  # median of two = their mean
    assert weight("talr", seq=seq) == pytest.approx((p ** (1 / tau)).clamp_min(0.01).tolist())
