"""Prereg LEWM-G control 6: sequential capture on a two-block toy model.

Block 2's Hessian must be built from block 1's QUANTIZED output. The fake
quantizer rounds every weight to a multiple of 0.1. `run_mutants.py` applies
two mutants to lewm_quant.py that must turn these tests red.
"""

import torch

from lewm_quant import StageDone, sequential_quantize

D, N, BATCH = 8, 240, 48


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = torch.nn.Linear(D, D)
        self.lin2 = torch.nn.Linear(D, D)

    def forward(self, x):
        return self.lin2(torch.relu(self.lin1(x)))


def fake_q(w):
    return torch.round(w * 10) / 10


def run(stop_early):
    torch.manual_seed(0)
    model = Toy().eval()
    with torch.no_grad():
        model.lin1.weight.mul_(3.0)  # weights far from multiples of 0.1
        model.lin2.weight.mul_(3.0)
    x = torch.randn(N, D)
    w1 = model.lin1.weight.detach().clone()
    b1 = model.lin1.bias.detach().clone()
    stages = [("b1", ["lin1"]), ("b2", ["lin2"])]
    got = {}

    def run_stage(_si):
        with torch.no_grad():
            for i in range(0, N, BATCH):
                try:
                    model(x[i : i + BATCH])
                except StageDone:
                    assert stop_early

    def quantize(_sname, pairs):
        out = {}
        for n, (w, h, rows) in pairs.items():
            got[n] = (h, rows)
            out[n] = fake_q(w)
        return out

    sequential_quantize(model, stages, run_stage, quantize, stop_early=stop_early, log=lambda s: None)
    got["x"] = x
    a1 = x.double()
    h1_ref = a1.T @ a1 / N
    a2 = torch.relu(torch.nn.functional.linear(x, fake_q(w1), b1)).double()
    h2_ref = a2.T @ a2 / N
    return model, got, h1_ref, h2_ref, w1


def check(stop_early):
    model, got, h1_ref, h2_ref, w1 = run(stop_early)
    assert got["lin1"][1] == N and got["lin2"][1] == N
    torch.testing.assert_close(got["lin1"][0], h1_ref, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(got["lin2"][0], h2_ref, rtol=1e-10, atol=1e-12)
    # the two wrong answers are far from the reference, so a mutant cannot pass by tolerance
    x = got["x"]
    a2_dense = torch.relu(torch.nn.functional.linear(x, w1, model.lin1.bias)).double()
    h2_dense = a2_dense.T @ a2_dense / N
    assert (h2_dense - h2_ref).norm() > 1e-3 * h2_ref.norm()
    assert (h1_ref - h2_ref).norm() > 1e-3 * h2_ref.norm()
    assert torch.equal(model.lin1.weight, fake_q(w1))


def test_capture_reads_the_quantized_earlier_block():
    check(stop_early=False)


def test_capture_with_early_stop_reads_the_quantized_earlier_block():
    check(stop_early=True)


def test_accumulator_reads_mps_activations():
    """A single .to("cpu", float64) from MPS returns zeros on torch 2.14.1;
    the accumulator must see the real rows."""
    import pytest

    from lewm_quant import HessianAccumulator

    if not torch.backends.mps.is_available():
        pytest.fail("MPS not available: this test guards the Mac path")
    torch.manual_seed(1)
    x = torch.randn(64, D)
    acc = HessianAccumulator(D)
    acc.add(x.to("mps"))
    ref = x.double().T @ x.double() / 64
    torch.testing.assert_close(acc.hessian(), ref, rtol=1e-6, atol=1e-9)
