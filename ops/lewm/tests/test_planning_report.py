"""planning_report (prereg LEWM-P): controls catch bad dumps, contrasts are recovered, table P reads in order."""

import json
from pathlib import Path

import numpy as np
import pytest

import planning_report as pr


def write_runs(tmp: Path, rates: dict, ref_hash="h", seed=0, bad_hash=None, bad_prefix=None, drop=None):
    """rates[(arm, half)] = success probability; one dump per (arm, seed, half), common episode draws."""
    rng = np.random.default_rng(seed)
    u = rng.random(pr.N_EP)  # shared episode difficulty: paired runs
    ref = tmp / "ref.jsonl"
    ref.write_text("".join(json.dumps({"episode": e, "start_hash": f"s{e}", "goal_hash": f"g{e}", "success": True}) + "\n"
                           for e in range(pr.N_EP)))
    runs = tmp / "runs"
    runs.mkdir()
    for a in pr.ARMS:
        for s in pr.SEEDS:
            for h in pr.HALVES:
                n = pr.run_name(a, s, h)
                if n == drop:
                    continue
                p = rates[(a, h)]
                lines = []
                for e in range(pr.N_EP):
                    sh = "X" if (n == bad_hash and e == 7) else f"s{e}"
                    lines.append(json.dumps({"episode": e, "start_hash": sh, "goal_hash": f"g{e}", "success": bool(u[e] < p)}))
                (runs / f"{n}.jsonl").write_text("\n".join(lines) + "\n")
                sha = "0" * 64 if n == bad_prefix else pr.prefix_of(a, s, h) + "0" * 52
                (runs / f"{n}.jsonl.meta.json").write_text(json.dumps({"state_dict_sha256": sha}))
    return runs, ref


def base_rates(tc=0.84, gc=0.77, tr=0.85, gr=0.84):
    r = {(a, h): 0.8 for a in pr.ARMS for h in pr.HALVES}
    r[("tetra", "c")], r[("gptq2g192", "c")] = tc, gc
    r[("tetra", "r")], r[("gptq2g192", "r")] = tr, gr
    return r


def test_contrast_recovered_exactly(tmp_path):
    runs, ref = write_runs(tmp_path, base_rates())
    out = pr.report(runs, ref, None, None, 200, 1)
    c = out["contrasts"]["tetra-gptq2g192"]
    # shared thresholds: S = share of u below p, identical across seeds
    assert c["c"]["point"] == pytest.approx(out["success"]["tetra"]["c"]["mean"] - out["success"]["gptq2g192"]["c"]["mean"])
    assert c["c"]["point"] > 4 and abs(c["r"]["point"]) < 3
    assert c["J"]["point"] == pytest.approx(c["r"]["point"] - c["c"]["point"])


def test_row_p2_when_gap_survives(tmp_path):
    runs, ref = write_runs(tmp_path, base_rates(tr=0.85, gr=0.77))
    assert pr.report(runs, ref, None, None, 300, 1)["row"] == "P2"


def test_row_p3_when_gap_closes(tmp_path):
    runs, ref = write_runs(tmp_path, base_rates(tc=0.84, gc=0.74, tr=0.84, gr=0.84))
    assert pr.report(runs, ref, None, None, 300, 1)["row"] == "P3"


def test_row_p4_when_scalar_wins(tmp_path):
    runs, ref = write_runs(tmp_path, base_rates(tr=0.75, gr=0.85))
    assert pr.report(runs, ref, None, None, 300, 1)["row"] == "P4"


@pytest.mark.parametrize("kw", [{"bad_hash": "tetra-s4-r"}, {"bad_prefix": "gptq2g64-s5-c"}, {"drop": "leech1c12-s3-r"}])
def test_controls_fail_to_p1(tmp_path, kw):
    runs, ref = write_runs(tmp_path, base_rates(), **kw)
    out = pr.report(runs, ref, None, None, 50, 1)
    assert out["row"] == "P1"


def test_decide_reads_in_order():
    ok = {"1": True, "2": True, "3": True}
    mk = lambda r, r90, J: {"r": {"point": r, "ci95": r90[0], "ci90": r90[1]}, "J": {"ci95": J}}
    assert pr.decide({**ok, "2": False}, mk(5, ([1, 9], [2, 8]), [-1, 1])) == "P1"
    assert pr.decide(ok, mk(5, ([1, 9], [2, 8]), [-1, 1])) == "P2"
    assert pr.decide(ok, mk(2.5, ([0.5, 4.5], [1, 4]), [-5, -1])) == "P5"  # above 0 but point < 3, 90 % leaves [-3, 3]
    assert pr.decide(ok, mk(0.5, ([-2, 3.5], [-1.5, 2.5]), [-6, -1])) == "P3"
    assert pr.decide(ok, mk(0.5, ([-2, 3.5], [-1.5, 2.5]), [-6, 0.5])) == "P5"  # J interval crosses 0
    assert pr.decide(ok, mk(-5, ([-9, -1], [-8, -2]), [-9, -2])) == "P4"


def test_spearman():
    assert pr.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert pr.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert pr.spearman([1, 1, 2], [1, 1, 2]) == pytest.approx(1.0)
    assert pr.spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(np.sqrt(3) / 2)  # ties averaged


def test_bootstrap_deterministic(tmp_path):
    runs, ref = write_runs(tmp_path, base_rates())
    a = pr.report(runs, ref, None, None, 100, 7)["contrasts"]
    b = pr.report(runs, ref, None, None, 100, 7)["contrasts"]
    assert a == b
