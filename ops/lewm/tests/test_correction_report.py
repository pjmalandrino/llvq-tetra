"""correction_report (prereg LEWM-R): the interaction is recovered, table R reads its rows in order,
and its bare effect reproduces composition_report's on the same data."""

import json
from pathlib import Path

import numpy as np
import pytest

from composition_report import analyse
from correction_report import decide_r, report
from test_composition_report import SPEC, synth

SC, LA = {"gptq2g64", "gptq2g192", "gptq3g64"}, {"tetra", "leech1c12"}


def halves(g_bare, g_corr, scale_corr=0.5, quiet=False, corr_spec=None):
    kw = dict(noise=0.003, seed_sd=0.005) if quiet else {}
    bare, e0, win = synth(gamma=g_bare, beta=0.2, seed=0, **kw)
    spec = corr_spec or {a: (a1 * scale_corr, s) for a, (a1, s) in SPEC.items()}
    corr, _, _ = synth(gamma=g_corr, beta=0.2, seed=1, spec=spec, **kw)
    for a in corr:  # both halves share the f32 error, as real files do
        corr[a]["e"] = e0[None] + corr[a]["d"]
    return bare, corr, e0, win


def rep(bare, corr, e0, win, failed=frozenset(), resamples=300):
    return report(bare, corr, win, e0, SC, LA, set(failed), resamples, 0)


def test_bare_effect_equals_composition_report():
    bare, corr, e0, win = halves(np.log(1.6), np.log(1.6))
    r = rep(bare, corr, e0, win)
    c = analyse(bare, win, e0, SC, LA, "gptq3g64", "tetra", ("gptq2g192", "tetra"), 1, 5, 50, 0, set())
    for k in ("A", "D"):
        assert r["interaction"]["metrics"][k]["exp_gamma_C"] == pytest.approx(c["metrics"][k]["fit"]["exp_gamma"], rel=1e-12)


def test_planted_shrink_reads_r4():
    bare, corr, e0, win = halves(np.log(1.6), 0.0, quiet=True)
    r = rep(bare, corr, e0, win)
    for k in ("A", "D"):
        assert r["interaction"]["metrics"][k]["I"] == pytest.approx(1 / 1.6, rel=0.06)
    assert r["control4"]["pass"]
    assert r["table_R"] == "R4", r["interaction"]["metrics"]
    assert r["table_S"] == "S3"


def test_unchanged_gap_reads_r5():
    bare, corr, e0, win = halves(np.log(1.6), np.log(1.6), quiet=True)
    r = rep(bare, corr, e0, win)
    assert r["table_R"] == "R5", r["interaction"]["metrics"]
    assert r["table_S"] == "S2"


def test_widened_gap_reads_r6():
    bare, corr, e0, win = halves(np.log(1.3), np.log(2.2), scale_corr=0.2, quiet=True)
    r = rep(bare, corr, e0, win)
    assert r["control4"]["pass"], r["control4"]
    assert r["table_R"] == "R6", r["interaction"]["metrics"]


def test_failed_control_reads_r1_before_anything():
    bare, corr, e0, win = halves(np.log(1.6), 0.0)
    for c in (1, 2, 3, 6):
        r = rep(bare, corr, e0, win, failed={c})
        assert r["table_R"] == "R1" and r["table_S"] is None


def test_weak_correction_reads_r2():
    bare, corr, e0, win = halves(np.log(1.6), np.log(1.6), scale_corr=0.95)
    r = rep(bare, corr, e0, win)
    assert not r["control4"]["pass"]
    assert r["table_R"] == "R2" and r["table_S"] is None


def test_lost_overlap_reads_r3():
    spec = dict({a: (a1 * 0.5, s) for a, (a1, s) in SPEC.items()}, gptq3g64=(0.6, 1))  # above tetra 0.5, ball 0.45
    bare, corr, e0, win = halves(np.log(1.6), 0.0, corr_spec=spec)
    r = rep(bare, corr, e0, win)
    assert r["control4"]["pass"] and not r["control5_corrected"]
    assert r["table_R"] == "R3"


def test_decide_r_rows_and_margin():
    m = lambda i, i95, i90: {"A": {"I": i, "I95": i95, "I90": i90}, "D": {"I": i, "I95": i95, "I90": i90}}  # noqa: E731
    ok = dict(ctl4=True, ctl5=True, unfittable_share=0.0, n_seeds=3)
    assert decide_r(set(), m=m(0.6, [0.5, 0.7], [0.52, 0.68]), **ok) == "R4"
    # significant shrink but point above 0.80: not R4
    assert decide_r(set(), m=m(0.85, [0.8, 0.95], [0.81, 0.93]), **ok) == "R5"
    assert decide_r(set(), m=m(0.9, [0.7, 1.1], [0.75, 1.05]), **ok) == "R7"
    assert decide_r(set(), m=m(1.5, [1.2, 1.9], [1.25, 1.8]), **ok) == "R6"
    assert decide_r(set(), m=m(0.6, [0.5, 0.7], [0.52, 0.68]), **dict(ok, unfittable_share=0.02)) == "R3"
    assert decide_r(set(), m=m(0.6, [0.5, 0.7], [0.52, 0.68]), **dict(ok, n_seeds=2)) == "R3"
    one = {"A": {"I": 0.6, "I95": [0.5, 0.7], "I90": [0.52, 0.68]}}
    assert decide_r(set(), m=one, **ok) == "R3"
    # R4 needs both metrics
    mixed = {"A": {"I": 0.6, "I95": [0.5, 0.7], "I90": [0.52, 0.68]}, "D": {"I": 0.95, "I95": [0.8, 1.1], "I90": [0.82, 1.08]}}
    assert decide_r(set(), m=mixed, **ok) == "R7"


LATENT = Path.home() / "lewm-work" / "latent" / "lewmc"


def test_reproduces_lewmc_point_effect_from_its_files():
    """Prereg LEWM-R §9: e^gamma_C = 1.567 on A, 1.304 on D, from LEWM-C's latent files."""
    from correction_report import read_half, interaction

    arms = ["tetra", "leech1c12", "gptq2g64", "gptq2g192", "gptq3g64"]
    files = {a: [LATENT / f"{a}-s{s}.json" for s in (3, 4, 5)] for a in arms}
    missing = [str(f) for fs in files.values() for f in fs if not f.exists()]
    if missing:
        pytest.fail(f"missing LEWM-C latent files: {missing[:3]}")
    specs = [f"{a}=" + ",".join(map(str, fs)) for a, fs in files.items()]
    bare, win, e0 = read_half(specs, False, 1, 1, 5)
    it = interaction(bare, bare, win, e0, SC, 1, 5, 20, 0)
    assert round(it["metrics"]["A"]["exp_gamma_C"], 3) == 1.567
    assert round(it["metrics"]["D"]["exp_gamma_C"], 3) == 1.304
    for k in ("A", "D"):  # paired bootstrap: a half against itself has a degenerate interval
        assert it["metrics"][k]["I"] == pytest.approx(1.0)
        assert it["metrics"][k]["I95"] == pytest.approx([1.0, 1.0], abs=1e-12)


def test_control4_needs_both_d_and_a():
    from correction_report import control4

    one = lambda v: {"gptq2g192": np.full((3, 5), v)}  # noqa: E731
    assert control4({"D": one(1.0), "A": one(1.0)}, {"D": one(0.5), "A": one(0.9)})["pass"]
    assert not control4({"D": one(1.0), "A": one(1.0)}, {"D": one(0.5), "A": one(1.1)})["pass"]
    assert not control4({"D": one(1.0), "A": one(1.0)}, {"D": one(0.85), "A": one(0.5)})["pass"]


def test_overlap_is_against_the_lattice_minimum():
    from correction_report import overlap

    M = {"tetra": np.full((3, 5), 0.50), "leech1c12": np.full((3, 5), 0.45), "gptq3g64": np.full((3, 5), 0.47)}
    assert not overlap(M, {"tetra", "leech1c12"})
    M["gptq3g64"] = np.full((3, 5), 0.40)
    assert overlap(M, {"tetra", "leech1c12"})
