"""composition_report: planted effects are recovered, table C reads its rows in order, inputs are checked."""

import numpy as np
import pytest

from composition_report import MARGIN, analyse, decide, gate, seed_of

H = 5
SPEC = {"tetra": (1.0, 0), "leech1c12": (0.9, 0), "gptq2g64": (1.5, 1), "gptq2g192": (2.0, 1), "gptq3g64": (0.4, 1)}


def synth(gamma, beta, seed=0, n_ep=200, per_ep=4, noise=0.02, seed_sd=0.03, spec=SPEC, offset=None):
    """Added error a1 at h = 1 and a1 * exp(0.7 + beta ln a1 + gamma s) at h = 5, on both metrics."""
    rng = np.random.default_rng(seed)
    win = np.array([[e, k] for e in range(n_ep) for k in range(per_ep)], dtype=np.int64)
    n = len(win)
    e0 = np.outer(rng.uniform(0.5, 1.5, n), np.linspace(1.0, 9.0, H))
    arms = {}
    for a, (a1, s) in spec.items():
        es, ds = [], []
        for sd in range(3):
            a1s = a1 * np.exp(rng.normal(0, seed_sd))
            g = np.exp(0.7 + beta * np.log(a1s) + gamma * s)
            curve = a1s * g ** (np.arange(H) / (H - 1))
            if offset is not None and a in offset:
                curve = curve + offset[a]
            mult = 1 + noise * rng.normal(size=(n, 1))
            es.append(e0 + curve[None, :] * mult)
            ds.append(curve[None, :] * mult)
        arms[a] = {"seeds": [3, 4, 5], "e": np.stack(es), "d": np.stack(ds)}
    return arms, e0, win


def run(arms, e0, win, failed=frozenset(), resamples=300):
    return analyse(arms, win, e0, {"gptq2g64", "gptq2g192", "gptq3g64"}, {"tetra", "leech1c12"}, "gptq3g64",
                   "tetra", ("gptq2g192", "tetra"), 1, 5, resamples, 0, set(failed))


def test_planted_family_effect_is_recovered_on_both_metrics():
    r = run(*synth(gamma=np.log(1.6), beta=0.2))
    for k in ("A", "D"):
        assert abs(r["metrics"][k]["fit"]["exp_gamma"] - 1.6) < 0.06, r["metrics"][k]["fit"]
        assert abs(r["metrics"][k]["fit"]["beta"] - 0.2) < 0.1
        assert all(r["metrics"][k]["matched_dose_gt_ref_per_seed"])
    assert r["table_C"] == "C2"


def test_magnitude_only_reads_c3():
    r = run(*synth(gamma=0.0, beta=0.5))
    assert abs(r["metrics"]["A"]["fit"]["exp_gamma"] - 1.0) < 0.05
    assert r["table_C"] == "C3", r["metrics"]["A"]["fit"]


def test_small_but_significant_family_effect_is_not_c2():
    r = run(*synth(gamma=np.log(1.08), beta=0.2, seed_sd=0.005, noise=0.005))
    assert r["metrics"]["A"]["fit"]["exp_gamma_ci95"][0] > 1  # significant ...
    assert r["metrics"]["A"]["fit"]["exp_gamma"] < MARGIN  # ... but under the margin
    assert r["table_C"] != "C2"


def test_no_overlap_reads_c5():
    arms, e0, win = synth(gamma=np.log(1.6), beta=0.2)
    arms["gptq3g64"] = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in arms["gptq2g192"].items()}
    r = run(arms, e0, win)
    assert not r["control5_overlap"]
    assert r["table_C"] == "C5"


def test_dose_must_sit_below_every_lattice_arm():
    # dose between leech (0.9) and tetra (1.0): below tetra, not below the lattice minimum
    spec = dict(SPEC, gptq3g64=(0.95, 1))
    r = run(*synth(gamma=np.log(1.6), beta=0.2, spec=spec, seed_sd=0.0))
    assert not r["control5_overlap"] and r["table_C"] == "C5"


def test_unfittable_resamples_read_c5():
    # an arm whose added error is negative at h = 1: the fit cannot take logs
    arms, e0, win = synth(gamma=np.log(1.6), beta=0.2)
    arms["leech1c12"]["e"] = arms["leech1c12"]["e"] - 5.0
    r = run(arms, e0, win)
    assert r["table_C"] == "C5"


def test_matched_condition_gates_c2():
    # the dose arm grows slower than tetra on every seed while gamma is planted high on the rest
    arms, e0, win = synth(gamma=np.log(1.6), beta=0.2)
    for k in ("e", "d"):
        x = arms["gptq3g64"][k]
        base = x[:, :, :1] if k == "d" else None
        if k == "d":
            arms["gptq3g64"][k] = np.repeat(base, H, axis=2) * 1.05
        else:
            arms["gptq3g64"][k] = e0[None] + np.repeat(arms["gptq3g64"]["d"][:, :, :1], H, axis=2)
    r = run(arms, e0, win)
    assert not any(r["metrics"]["A"]["matched_dose_gt_ref_per_seed"])
    assert r["table_C"] != "C2"


def test_failed_control_reads_c1():
    assert run(*synth(gamma=np.log(1.6), beta=0.2), failed={3})["table_C"] == "C1"


def test_seeds_must_agree_across_arms():
    arms, e0, win = synth(gamma=np.log(1.6), beta=0.2)
    arms["tetra"]["seeds"] = [3, 4, 6]
    with pytest.raises(SystemExit):
        run(arms, e0, win)


def test_seed_is_read_from_the_state_dict_path():
    assert seed_of({"state_dict": "/x/quant/tetra-s4-c/state_dict.pt"}, "f") == 4
    assert seed_of({"state_dict": "/x/quant/gptq3g64-s12/state_dict.pt"}, "f") == 12
    with pytest.raises(SystemExit):
        seed_of({"state_dict": None}, "f")


def test_decide_rows_in_order():
    ok = {"eg95": [1.3, 2.0], "eg90": [1.35, 1.9], "g_t95": [0.1, 0.6], "eg": 1.6, "matched": [True] * 3}
    eq = {"eg95": [0.85, 1.2], "eg90": [0.9, 1.15], "g_t95": [-0.1, 0.1], "eg": 1.0, "matched": [True] * 3}
    neg = {"eg95": [0.5, 0.9], "eg90": [0.55, 0.85], "g_t95": [-0.6, -0.1], "eg": 0.7, "matched": [False] * 3}
    assert decide({2}, True, {"A": ok, "D": ok}) == "C1"
    assert decide(set(), False, {"A": ok, "D": ok}) == "C5"
    assert decide(set(), True, {"A": ok, "D": ok}) == "C2"
    assert decide(set(), True, {"A": ok, "D": dict(ok, matched=[True, False, True])}) == "C5"
    assert decide(set(), True, {"A": ok, "D": dict(ok, g_t95=[-0.01, 0.6])}) == "C5"
    assert decide(set(), True, {"A": ok, "D": dict(ok, eg=1.2)}) == "C5"
    assert decide(set(), True, {"A": eq, "D": eq}) == "C3"
    assert decide(set(), True, {"A": eq, "D": ok}) == "C5"
    assert decide(set(), True, {"A": neg, "D": neg}) == "C4"


def test_unfittable_share_above_one_percent_reads_c5_even_when_the_point_fits():
    # gptq2g64's added error at h = 5 is barely positive with wide window noise (a scalar arm, so the
    # overlap control is untouched): the point fit works, a few percent of resamples see it negative
    arms, e0, win = synth(gamma=np.log(1.6), beta=0.2)
    rng = np.random.default_rng(7)
    n = len(win)
    for i in range(3):
        noise = rng.normal(0, 1.0, n)
        noise -= noise.mean()
        arms["gptq2g64"]["e"][i, :, 4] = e0[:, 4] + 0.06 + noise
    r = run(arms, e0, win)
    assert r["control5_overlap"]
    assert "fit" in r["metrics"]["A"]
    assert r["unfittable_share"] > 0.01, r["unfittable_share"]
    assert r["table_C"] == "C5"


def test_gate():
    assert gate(True, 2, 0.0, 3)
    assert gate(True, 2, 0.01, 3)
    assert not gate(True, 2, 0.011, 3)
    assert not gate(False, 2, 0.0, 3)
    assert not gate(True, 1, 0.0, 3)
    assert not gate(True, 2, 0.0, 2)
