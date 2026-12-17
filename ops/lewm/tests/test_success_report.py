"""success_report.py on hand-built dumps whose answers are worked out by hand."""

import copy
import math

import numpy as np
import pytest

import success_report as S


def dump(successes, planner_seed_base=0, actions=None):
    rows = []
    for i, s in enumerate(successes):
        rows.append({
            "episode": i, "start_hash": f"s{i}", "goal_hash": f"g{i}",
            "planner_seed": 1000 * planner_seed_base + i, "success": bool(s),
            "actions_hash": (actions[i] if actions else f"a{i}"),
        })
    return rows


F32 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]       # 9 / 10
FLOOR = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1]     # differs on episodes 7 and 9: d = 0.2
T = [[1, 1, 1, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 1, 1, 1, 1, 1]]
L = [[1, 1, 1, 0, 0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0, 1, 1, 1, 1]]


def build(**kw):
    arms = {"tetra": [dump(x) for x in T], "leech1c12": [dump(x) for x in L]}
    a = dict(f32=dump(F32), floor=dump(FLOOR, planner_seed_base=1), arms=arms, pilot=dump(F32)[:4],
             pairs=[("tetra", "leech1c12")], mcnemar_pairs=[("tetra", "leech1c12")])
    a.update(kw)
    return S.analyse(**a), a


def test_wilson_known_value():
    lo, hi = S.wilson(9, 10)
    assert lo == pytest.approx(0.5958, abs=1e-4) and hi == pytest.approx(0.9821, abs=1e-4)


def test_runs_floor_and_controls():
    rep, _ = build()
    assert rep["runs"]["f32-p0"]["success"] == 90.0
    assert rep["controls"]["1_f32_reproduces"]["pass"]
    assert rep["controls"]["4_pairing"]["pass"]
    nf = rep["noise_floor"]
    assert nf["discordance"] == pytest.approx(0.2)
    assert nf["paired_se_per_seed_points"] == pytest.approx(100 * math.sqrt(0.2 / 10))
    assert nf["halfwidth90_three_seed_points"] == pytest.approx(100 * 1.6448536 * math.sqrt(0.2 / 30), rel=1e-6)


def test_arm_means_and_paired_d():
    rep, _ = build()
    assert rep["arms"]["tetra"]["success_seed_mean"] == pytest.approx(100 * 23 / 30)
    assert rep["arms"]["leech1c12"]["success_seed_mean"] == pytest.approx(100 * 19 / 30)
    # per-episode seed-averaged differences, in points: episode 5 +100, episode 6 +100/3
    diff = np.zeros(10)
    diff[5], diff[6] = 100.0, 100.0 / 3
    m = diff.mean()
    se = diff.std(ddof=1) / math.sqrt(10)
    q = 2.2621571627409915  # t_0.975, df 9
    d = rep["D"]["tetra/leech1c12"]
    assert d["D_points"] == pytest.approx(m)
    assert d["ci95"][0] == pytest.approx(m - q * se) and d["ci95"][1] == pytest.approx(m + q * se)


def test_mcnemar_exact():
    rep, _ = build()
    m = rep["mcnemar"]["tetra/leech1c12"]
    assert [(x["a_only"], x["b_only"]) for x in m] == [(2, 0), (1, 0), (1, 0)]
    assert m[0]["p_exact"] == pytest.approx(0.5)
    assert m[1]["p_exact"] == pytest.approx(1.0)


def test_control4_catches_a_moved_triple_and_a_pilot_mismatch():
    _, a = build()
    arms = copy.deepcopy(a["arms"])
    arms["leech1c12"][2][3]["planner_seed"] += 1
    rep, _ = build(arms=arms)
    assert not rep["controls"]["4_pairing"]["pass"]
    assert rep["controls"]["4_pairing"]["runs_with_other_triples"] == ["leech1c12-s2"]
    pilot = copy.deepcopy(a["pilot"])
    pilot[1]["actions_hash"] = "zz"
    rep, _ = build(pilot=pilot)
    assert not rep["controls"]["4_pairing"]["pass"]


def test_control1_and_table_b():
    rep, _ = build()
    b = S.table_b(rep)
    assert not b["B1_void"] and not b["B2_too_low"]
    assert not b["B4_tetra_ball_equivalent"]  # 90 % interval far wider than ±5 on 10 episodes
    assert b["fires"] == ["B5"]
    rep, _ = build(f32=dump([1] * 8 + [0, 0]))  # 80 %: control 1 fails
    assert not rep["controls"]["1_f32_reproduces"]["pass"]
    assert S.table_b(rep)["fires"] == ["B1"]


def test_table_b_b4_on_identical_arms():
    same = [dump(x) for x in T]
    rep, _ = build(arms={"tetra": same, "leech1c12": copy.deepcopy(same)})
    assert S.table_b(rep)["B4_tetra_ball_equivalent"]


def test_table_b_reads_the_90_interval_for_b4_and_the_95_for_b3():
    rep = {
        "controls": {"1_f32_reproduces": {"pass": True}, "4_pairing": {"pass": True}},
        "arms": {"tetra": {"success_seed_mean": 80.0}, "leech1c12": {"success_seed_mean": 80.0}},
        "D": {"tetra/leech1c12": {"ci95": [-5.5, 4.0], "ci90": [-4.8, 3.5]},
              "tetra/gptq2g64": {"ci95": [-0.1, 6.0], "ci90": [0.5, 5.5]}},
    }
    b = S.table_b(rep)
    assert b["B4_tetra_ball_equivalent"] and not b["B3_lattice_beats_g64"]
    assert b["fires"] == ["B4", "B5"]
