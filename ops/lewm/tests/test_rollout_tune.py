"""Tests of rollout_tune.py (prereg LEWM-R §10). Toy models on CPU, plus one
check on the real LeWM that the encoder's scales receive a gradient."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

import rollout_tune as RT


class Toy(nn.Module):
    """enc -> bn (eval) -> 5 autoregressive steps of pred, with actions."""

    def __init__(self, d=12, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.enc = nn.Linear(6, d)
        self.bn = nn.BatchNorm1d(d)
        self.pred = nn.Linear(d, d)
        self.act = nn.Linear(2, d, bias=False)
        for m in (self.enc, self.pred, self.act):
            m.weight.data = torch.randn(m.weight.shape, generator=g) / math.sqrt(m.weight.shape[1])
            if m.bias is not None:
                m.bias.data = 0.1 * torch.randn(m.bias.shape, generator=g)
        self.bn.running_mean.uniform_(-0.1, 0.1, generator=g)
        self.bn.running_var.uniform_(0.9, 1.1, generator=g)
        self.eval()

    def forward(self, x, a):  # x (B, 6), a (B, 5, 2) -> (B, 5, d)
        z = self.bn(self.enc(x))
        out = []
        for t in range(a.shape[1]):
            z = torch.tanh(self.pred(z) + self.act(a[:, t]))
            out.append(z)
        return torch.stack(out, 1)


NAMES = ["enc", "pred"]


def data(n=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 6, generator=g), torch.randn(n, 5, 2, generator=g)


def test_tune_split_rule():
    calib = list(range(1000, 3000))
    tr, va = RT.tune_split(calib)
    assert len(tr) == 1800 and len(va) == 200
    assert not set(tr) & set(va) and set(tr) | set(va) == set(calib)
    assert RT.tune_split(reversed(calib)) == (tr, va)


def test_step_weights_and_loss():
    w = RT.step_weights(5)
    assert torch.allclose(w, torch.tensor([1, 2, 3, 4, 5.0]) / 15)
    pred = torch.zeros(2, 5, 3)
    teach = torch.zeros(2, 5, 3)
    teach[:, 4, 0] = 1.0  # only step 5 differs, squared norm 1 per window
    assert float(RT.rollout_loss(pred, teach, w)) == pytest.approx(5 / 15)


def test_identity_at_zero_steps():
    m = Toy()
    bare = {k: v.clone() for k, v in m.state_dict().items()}
    th = RT.attach_row_scales(m, NAMES)
    new = RT.fold(bare, th)
    assert set(new) == set(bare)
    assert all(torch.equal(new[k], bare[k]) for k in bare)


def test_only_theta_gets_gradient_and_all_of_them():
    m = Toy()
    th = RT.attach_row_scales(m, NAMES)
    x, a = data(16)
    m(x, a).pow(2).sum().backward()
    for n in NAMES:
        assert th[n].grad is not None and bool((th[n].grad != 0).any()), n
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert sorted(trainable) == sorted(f"{n}.parametrizations.weight.0.theta" for n in NAMES)
    for n, p in m.named_parameters():
        if not n.endswith("theta"):
            assert p.grad is None, n


def test_fold_and_control2():
    m = Toy()
    bare = {k: v.clone() for k, v in m.state_dict().items()}
    th = RT.attach_row_scales(m, NAMES)
    with torch.no_grad():
        for t in th.values():
            t.uniform_(-0.2, 0.2)
    new = RT.fold(bare, th)
    c = RT.check_fold(bare, new, th)
    assert c["pass"] and c["theta_moved"] == 2
    # the parametrized module computes the same weight as the fold
    assert torch.allclose(m.enc.weight, new["enc.weight"], rtol=1e-6, atol=0)
    # another tensor changed: control 2 fails
    bad = dict(new)
    bad["bn.running_mean"] = bad["bn.running_mean"] + 1e-3
    assert not RT.check_fold(bare, bad, th)["pass"]
    # a matrix that is not the fold: fails
    bad = dict(new)
    bad["pred.weight"] = bad["pred.weight"] * 1.01
    assert not RT.check_fold(bare, bad, th)["pass"]
    # a theta that never moved: fails
    with torch.no_grad():
        th["enc"].zero_()
    assert not RT.check_fold(bare, RT.fold(bare, th), th)["pass"]


def _fit(student, teacher, steps=400, lr=0.05, seed=0):
    th = RT.attach_row_scales(student, NAMES)
    x, a = data(256)
    with torch.no_grad():
        tgt = teacher(x, a)
    w = RT.step_weights(5)

    def loss_fn(idx):
        i = torch.from_numpy(idx)
        return RT.rollout_loss(student(x[i], a[i]), tgt[i], w)

    RT.train_scales(th, loss_fn, len(x), 32, steps, lr, seed, log_every=1000)
    return th


def test_planted_row_scale_recovered():
    teacher = Toy()
    student = Toy()
    with torch.no_grad():
        student.pred.weight[3] *= 1.3
        student.enc.weight[5] *= 0.8
    th = _fit(student, teacher)
    assert float(th["pred"][3]) == pytest.approx(-math.log(1.3), abs=0.02)
    assert float(th["enc"][5]) == pytest.approx(-math.log(0.8), abs=0.02)
    others = torch.cat([th["pred"][torch.arange(12) != 3], th["enc"][torch.arange(12) != 5]])
    assert float(others.abs().max()) < 0.02


def test_deterministic_on_cpu():
    t1 = _fit(Toy(seed=2), Toy(), steps=50)
    t2 = _fit(Toy(seed=2), Toy(), steps=50)
    for n in NAMES:
        assert torch.equal(t1[n], t2[n])


def test_real_lewm_encoder_scales_get_gradient():
    """Prereg LEWM-R review B1: upstream rollout detaches the context
    embedding; rollout_pred_grad must not. Every one of the 96 thetas gets a
    nonzero gradient. Needs the pinned checkpoint (fails naming it if absent)."""
    import lewm_data as D

    ck = D.CKPT_DIR / "weights.pt"
    if not ck.exists():
        pytest.fail(f"missing checkpoint {ck}")
    model, _ = D.load_lewm(None, "cpu")
    names = RT.quantized_names()
    th = RT.attach_row_scales(model, names)
    g = torch.Generator().manual_seed(0)
    px = torch.randn(2, 1, 3, 224, 224, generator=g)
    act = torch.randn(2, 5, 10, generator=g)
    pred = RT.rollout_pred_grad(model, px, act)
    assert pred.shape == (2, 5, 192)
    pred.pow(2).sum().backward()
    zero = [n for n in names if th[n].grad is None or not bool((th[n].grad != 0).any())]
    assert not zero, zero[:5]
    assert not any(m.training for m in model.modules())
    # with theta = 0 the gradient path predicts what latent_error does
    from latent_error import rollout_pred
    with torch.no_grad():
        ref = rollout_pred(model, px, act, 1, 5)
    assert torch.allclose(pred.detach(), ref, rtol=1e-5, atol=1e-5)
