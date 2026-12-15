"""Planning-success analysis of prereg LEWM-G (§5.1, §5.3, §6 controls 1 and 4, §8 B).

    success_report.py --f32 f32-p0.jsonl --f32-floor f32-p1.jsonl \
        --arm tetra=s0.jsonl,s1.jsonl,s2.jsonl --arm leech1c12=... --arm gptq2g64=... --arm gptq2g192=... \
        [--pilot f32-pilot.jsonl] [--out report.json]

Inputs are `eval_local.py` dumps, one JSON line per episode.

- Control 4 (pairing): every planner-seed-0 dump (f32, the pilot, every arm) holds the
  same (start_hash, goal_hash, planner_seed) triples in the same order; the floor run
  (planner seed 1) holds the same (start_hash, goal_hash) pairs. The pilot, a prefix of
  the f32 run, has bit-identical `actions_hash` on its episodes.
- Control 1: f32 success (planner seed 0) in [86 %, 100 %].
- Per run: success rate and Wilson 95 % interval.
- Noise floor: discordance d between the two f32 runs, the fraction of episodes whose
  success differs; per-seed paired SE sqrt(d / N); 90 % half-width of a three-seed
  average, z_0.95 * sqrt(d / (3 N)).
- Per arm: success of an episode = its mean over the seeds; arm success = mean of that.
- D(a, b): paired difference over episodes of the seed-averaged success, in points,
  with 95 % and 90 % t intervals (df N - 1).
- McNemar per seed for the `--mcnemar` pairs: discordant counts and the exact two-sided
  binomial p-value.
- Table B of §8, applied mechanically.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

Z95 = 1.959963984540054
Z90 = 1.6448536269514722


def load_dump(path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: r["episode"])
    return rows


def triples(rows):
    return [(r["start_hash"], r["goal_hash"], r["planner_seed"]) for r in rows]


def pairs_sg(rows):
    return [(r["start_hash"], r["goal_hash"]) for r in rows]


def success_vec(rows) -> np.ndarray:
    return np.array([1.0 if r["success"] else 0.0 for r in rows])


def wilson(k: int, n: int, z: float = Z95):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def paired_t(diff: np.ndarray, level: float):
    """Mean of `diff` and its two-sided t interval at `level`."""
    n = len(diff)
    m = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else float("nan")
    q = float(stats.t.ppf(0.5 + level / 2, n - 1)) if n > 1 else float("nan")
    return m, (m - q * se, m + q * se), se


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: 0/1 success vectors on the same episodes. n10 = a succeeds, b fails."""
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    p = float(stats.binomtest(n10, n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_only": n10, "b_only": n01, "discordant": n, "p_exact": p}


def analyse(f32, floor, arms: dict, pilot=None, pairs=(), mcnemar_pairs=()) -> dict:
    """f32, floor, pilot: lists of dump rows; arms: {name: [rows per seed]}."""
    rep = {"controls": {}, "runs": {}, "arms": {}, "D": {}, "mcnemar": {}}
    N = len(f32)
    ref = triples(f32)

    # control 4
    bad = []
    for name, runs in arms.items():
        for i, r in enumerate(runs):
            if triples(r) != ref:
                bad.append(f"{name}-s{i}")
    floor_ok = pairs_sg(floor) == pairs_sg(f32) if floor is not None else None
    pilot_ok = None
    if pilot is not None:
        n = len(pilot)
        pilot_ok = (triples(pilot) == ref[:n]
                    and all(p.get("actions_hash") is not None for p in pilot)
                    and [p.get("actions_hash") for p in pilot] == [x.get("actions_hash") for x in f32[:n]])
        rep["controls"]["pilot_episodes"] = n
    c4 = not bad and floor_ok is not False and pilot_ok is not False
    rep["controls"]["4_pairing"] = {
        "pass": c4, "runs_with_other_triples": bad, "floor_same_start_goal": floor_ok,
        "pilot_actions_bit_identical": pilot_ok, "episodes": N,
    }

    def run_entry(rows):
        s = success_vec(rows)
        k = int(s.sum())
        lo, hi = wilson(k, len(s))
        return {"n": len(s), "successes": k, "success": 100 * k / len(s), "wilson95": [100 * lo, 100 * hi]}

    rep["runs"]["f32-p0"] = run_entry(f32)
    s32 = success_vec(f32)
    rep["controls"]["1_f32_reproduces"] = {"pass": 86.0 <= rep["runs"]["f32-p0"]["success"] <= 100.0,
                                           "success": rep["runs"]["f32-p0"]["success"], "range": [86, 100]}
    if floor is not None:
        rep["runs"]["f32-p1"] = run_entry(floor)
        s1 = success_vec(floor)
        d = float((s32 != s1).mean())
        se = math.sqrt(d / N)
        rep["noise_floor"] = {
            "discordance": d, "discordant_episodes": int((s32 != s1).sum()), "N": N,
            "paired_se_per_seed_points": 100 * se,
            "halfwidth90_three_seed_points": 100 * Z90 * math.sqrt(d / (3 * N)),
            "halfwidth95_three_seed_points": 100 * Z95 * math.sqrt(d / (3 * N)),
            "D_f32_p0_minus_p1_points": 100 * float((s32 - s1).mean()),
        }

    per_ep = {}
    for name, runs in arms.items():
        S = np.stack([success_vec(r) for r in runs])  # (seeds, N)
        for i, r in enumerate(runs):
            rep["runs"][f"{name}-s{i}"] = run_entry(r)
        per_ep[name] = S.mean(0)
        rep["arms"][name] = {"seeds": len(runs), "success_seed_mean": 100 * float(S.mean()),
                             "success_per_seed": [100 * float(x) for x in S.mean(1)]}

    for a, b in pairs:
        diff = 100 * (per_ep[a] - per_ep[b])
        m, ci95, se = paired_t(diff, 0.95)
        _, ci90, _ = paired_t(diff, 0.90)
        rep["D"][f"{a}/{b}"] = {"D_points": m, "se": se, "ci95": list(ci95), "ci90": list(ci90), "N": len(diff)}
    for a, b in mcnemar_pairs:
        rep["mcnemar"][f"{a}/{b}"] = [mcnemar(success_vec(x), success_vec(y)) for x, y in zip(arms[a], arms[b])]
    return rep


def table_b(rep: dict, lattice=("tetra", "leech1c12"), g64="gptq2g64") -> dict:
    """§8 B, mechanically. B3 and B4 are read independently."""
    t, l = lattice
    c1 = rep["controls"]["1_f32_reproduces"]["pass"]
    c4 = rep["controls"]["4_pairing"]["pass"]
    out = {"B1_void": not (c1 and c4)}
    out["B2_too_low"] = (rep["arms"][t]["success_seed_mean"] < 10 and rep["arms"][l]["success_seed_mean"] < 10)
    d_g = rep["D"].get(f"{t}/{g64}")
    d_l = rep["D"].get(f"{t}/{l}")
    out["B3_lattice_beats_g64"] = bool(d_g and d_g["ci95"][0] > 0)
    out["B4_tetra_ball_equivalent"] = bool(d_l and d_l["ci90"][0] >= -5 and d_l["ci90"][1] <= 5)
    if out["B1_void"]:
        fires = ["B1"]
    elif out["B2_too_low"]:
        fires = ["B2"]
    else:
        fires = [k for k, v in (("B3", out["B3_lattice_beats_g64"]), ("B4", out["B4_tetra_ball_equivalent"])) if v]
        # B5 per comparison that settles nothing
        out["B5_for"] = [c for c, v in ((f"{t}/{g64} (B3)", out["B3_lattice_beats_g64"]),
                                        (f"{t}/{l} (B4)", out["B4_tetra_ball_equivalent"])) if not v]
        if out["B5_for"]:
            fires.append("B5")
    out["fires"] = fires
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f32", required=True, type=Path, help="f32 dump, planner seed 0")
    ap.add_argument("--f32-floor", type=Path, default=None, help="f32 dump, planner seed 1")
    ap.add_argument("--pilot", type=Path, default=None, help="f32 planner-seed-0 rerun on a prefix of episodes")
    ap.add_argument("--arm", action="append", default=[], help="name=d0,d1,d2 (one dump per rotation seed)")
    ap.add_argument("--pair", action="append", default=None, help="a/b for D(a, b); default: the prereg's four")
    ap.add_argument("--mcnemar", action="append", default=None, help="a/b; default tetra/leech1c12")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    arms = {}
    for spec in args.arm:
        name, files = spec.split("=", 1)
        arms[name] = [load_dump(f) for f in files.split(",")]
    pairs = [tuple(p.split("/")) for p in (args.pair or
             ["tetra/leech1c12", "tetra/gptq2g64", "tetra/gptq2g192", "leech1c12/gptq2g64"])]
    pairs = [p for p in pairs if p[0] in arms and p[1] in arms]
    mc = [tuple(p.split("/")) for p in (args.mcnemar or ["tetra/leech1c12"])]
    mc = [p for p in mc if p[0] in arms and p[1] in arms]
    rep = analyse(load_dump(args.f32), load_dump(args.f32_floor) if args.f32_floor else None, arms,
                  pilot=load_dump(args.pilot) if args.pilot else None, pairs=pairs, mcnemar_pairs=mc)
    if {"tetra", "leech1c12"} <= set(arms):
        rep["table_B"] = table_b(rep)

    for k, v in rep["controls"].items():
        print(f"control {k}: {v}")
    if "noise_floor" in rep:
        print(f"noise floor: {rep['noise_floor']}")
    for k, v in rep["runs"].items():
        print(f"  {k:16s} {v['success']:6.2f} %  ({v['successes']}/{v['n']})  Wilson95 [{v['wilson95'][0]:.2f}, {v['wilson95'][1]:.2f}]")
    for k, v in rep["arms"].items():
        print(f"  arm {k:12s} seed mean {v['success_seed_mean']:.2f} %  per seed " +
              " ".join(f"{x:.2f}" for x in v["success_per_seed"]))
    for k, v in rep["D"].items():
        print(f"  D({k}) = {v['D_points']:+.3f} pts  95% [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
              f"90% [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}]")
    for k, v in rep["mcnemar"].items():
        print(f"  McNemar {k}: " + "; ".join(f"s{i} {m['a_only']}/{m['b_only']} p={m['p_exact']:.3g}" for i, m in enumerate(v)))
    if "table_B" in rep:
        print(f"table B: {rep['table_B']}")
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
