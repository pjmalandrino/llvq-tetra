"""Analysis of the LEWM-P planning dumps (prereg proofs/preregistration-lewm-planning-2026-12-16.md).

    planning_report.py --runs ~/lewm-work/runs/lewmp --ref ~/lewm-work/runs/final/f32-p0.jsonl \
        --latent-c ~/lewm-work/latent/lewmc --latent-r ~/lewm-work/latent/lewmr [--out report.json]

Primary (§6, §8): Δ_bare = mean_s [S(tetra-s-c) - S(gptq2g192-s-c)], Δ_corr the same on the -r runs,
J = Δ_corr - Δ_bare, in points. Bootstrap two stages: seed indices with replacement shared by every run,
then the 500 episodes with replacement shared by every run. Table P read in order.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["tetra", "leech1c12", "gptq2g64", "gptq2g192", "gptq3g64"]
SEEDS = [3, 4, 5]
HALVES = ["c", "r"]
N_EP = 500
PREFIX = {  # prereg §2
    "tetra": ["492cea3f45dc", "08fe4997bba0", "ec7ef99ef27a", "aa92b24fa9dc", "619406a7c521", "9b33485aeb8d"],
    "leech1c12": ["c108b920486b", "6df59b03097e", "1551f4cb1b1a", "62c0e0fc7d0a", "d112b59b1472", "f71e2388d521"],
    "gptq2g64": ["7547dd44c695", "ab1cb44a6db4", "0d0e9dc1eb51", "1535a1a97d1d", "cb520ec76cc2", "8f9fa71aacd9"],
    "gptq2g192": ["6e320b2af26c", "e3972d0e5efe", "dd9308768869", "2e5329469e3e", "37e9b5125d2e", "e668c782d1d3"],
    "gptq3g64": ["47daf4591ad1", "0f3f99dc6cdb", "402b1ad88369", "e72bbc6984f9", "b0b9ffbd10d6", "e6e3de688e34"],
}


def prefix_of(arm: str, seed: int, half: str) -> str:
    return PREFIX[arm][2 * SEEDS.index(seed) + HALVES.index(half)]


def run_name(arm: str, seed: int, half: str) -> str:
    return f"{arm}-s{seed}-{half}"


def read_dump(path: Path) -> dict[int, dict]:
    return {r["episode"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def controls(runs: dict[str, dict], metas: dict[str, dict], ref: dict[int, dict]) -> dict:
    """§7: (1) 500 episodes with the reference start/goal hashes, (2) state dict prefix, (3) none missing."""
    bad1, bad2, missing = [], [], []
    for a in ARMS:
        for s in SEEDS:
            for h in HALVES:
                n = run_name(a, s, h)
                if n not in runs:
                    missing.append(n)
                    continue
                d = runs[n]
                if len(d) != N_EP or any(
                    e not in d or d[e]["start_hash"] != ref[e]["start_hash"] or d[e]["goal_hash"] != ref[e]["goal_hash"]
                    for e in range(N_EP)
                ):
                    bad1.append(n)
                sha = (metas.get(n) or {}).get("state_dict_sha256") or ""
                if not sha.startswith(prefix_of(a, s, h)):
                    bad2.append(n)
    return {"1": not bad1, "2": not bad2, "3": not missing, "bad1": bad1, "bad2": bad2, "missing": missing}


def matrix(runs: dict[str, dict]) -> dict[str, np.ndarray]:
    """run name -> (500,) success 0/1 by episode index."""
    return {n: np.array([float(d[e]["success"]) for e in range(N_EP)]) for n, d in runs.items()}


def contrast(m: dict[str, np.ndarray], a: str, b: str, half: str, seeds_idx, eps) -> float:
    """Mean over the drawn seeds of S(a) - S(b), in points."""
    v = [m[run_name(a, SEEDS[i], half)][eps].mean() - m[run_name(b, SEEDS[i], half)][eps].mean() for i in seeds_idx]
    return 100.0 * float(np.mean(v))


def bootstrap(m: dict[str, np.ndarray], resamples: int, seed: int, pairs: list[tuple[str, str]]) -> dict:
    rng = np.random.default_rng(seed)
    allep = np.arange(N_EP)
    out = {f"{a}-{b}": {"c": [], "r": [], "J": []} for a, b in pairs}
    for _ in range(resamples):
        si = rng.integers(0, len(SEEDS), len(SEEDS))
        ep = rng.integers(0, N_EP, N_EP)
        for a, b in pairs:
            c = contrast(m, a, b, "c", si, ep)
            r = contrast(m, a, b, "r", si, ep)
            k = out[f"{a}-{b}"]
            k["c"].append(c)
            k["r"].append(r)
            k["J"].append(r - c)
    point = {}
    for a, b in pairs:
        c = contrast(m, a, b, "c", range(len(SEEDS)), allep)
        r = contrast(m, a, b, "r", range(len(SEEDS)), allep)
        point[f"{a}-{b}"] = {"c": c, "r": r, "J": r - c}
    iv = {}
    for key, v in out.items():
        iv[key] = {}
        for q, xs in v.items():
            xs = np.array(xs)
            iv[key][q] = {
                "point": point[key][q],
                "ci95": [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))],
                "ci90": [float(np.percentile(xs, 5)), float(np.percentile(xs, 95))],
            }
    return iv


def arm_effect(m: dict[str, np.ndarray], resamples: int, seed: int) -> dict:
    """§9: per arm, seed mean of S(-r) - S(-c) in points, with the same two-stage bootstrap."""
    rng = np.random.default_rng(seed + 1)
    eff = {a: [] for a in ARMS}
    for _ in range(resamples):
        si = rng.integers(0, len(SEEDS), len(SEEDS))
        ep = rng.integers(0, N_EP, N_EP)
        for a in ARMS:
            eff[a].append(100.0 * float(np.mean(
                [m[run_name(a, SEEDS[i], "r")][ep].mean() - m[run_name(a, SEEDS[i], "c")][ep].mean() for i in si])))
    return {a: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for a, v in eff.items()}


def decide(ctrl: dict, prim: dict) -> str:
    """Table P (§8), read in order. prim = bootstrap entry for tetra-gptq2g192."""
    if not (ctrl["1"] and ctrl["2"] and ctrl["3"]):
        return "P1"
    r, j = prim["r"], prim["J"]
    if r["ci95"][0] > 0 and r["point"] >= 3:
        return "P2"
    if r["ci90"][0] >= -3 and r["ci90"][1] <= 3 and j["ci95"][1] < 0:
        return "P3"
    if r["ci95"][1] < 0:
        return "P4"
    return "P5"


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):  # average ties
        idx = x == v
        r[idx] = r[idx].mean()
    return r


def spearman(x, y) -> float:
    rx, ry = rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float))
    return float(np.corrcoef(rx, ry)[0, 1])


def latent_h5(path: Path) -> dict:
    rows = json.loads(path.read_text())["rows"]
    d = np.mean([r["sqdev"][4] for r in rows])
    a = np.mean([r["sqerr"][4] - r["sqerr_f32"][4] for r in rows])
    return {"D5": float(d), "A5": float(a)}


def report(runs_dir: Path, ref_path: Path, lat_c: Path | None, lat_r: Path | None, resamples: int, boot_seed: int) -> dict:
    ref = read_dump(ref_path)
    runs, metas = {}, {}
    for a in ARMS:
        for s in SEEDS:
            for h in HALVES:
                n = run_name(a, s, h)
                p = runs_dir / f"{n}.jsonl"
                if p.exists():
                    runs[n] = read_dump(p)
                    mp = Path(str(p) + ".meta.json")
                    metas[n] = json.loads(mp.read_text()) if mp.exists() else {}
    ctrl = controls(runs, metas, ref)
    out = {"controls": ctrl}
    if not ctrl["3"] or not ctrl["1"]:
        out["row"] = "P1"
        return out
    m = matrix(runs)
    pairs = [("tetra", "gptq2g192"), ("leech1c12", "gptq2g64"), ("gptq3g64", "tetra")]
    iv = bootstrap(m, resamples, boot_seed, pairs)
    out["contrasts"] = iv
    out["row"] = decide(ctrl, iv["tetra-gptq2g192"])
    per = {}
    for a in ARMS:
        per[a] = {}
        for h in HALVES:
            per[a][h] = {str(s): 100.0 * float(m[run_name(a, s, h)].mean()) for s in SEEDS}
            per[a][h]["mean"] = float(np.mean([per[a][h][str(s)] for s in SEEDS]))
        per[a]["corr_minus_bare"] = per[a]["r"]["mean"] - per[a]["c"]["mean"]
    out["success"] = per
    out["corr_effect"] = arm_effect(m, resamples, boot_seed)
    out["f32"] = 100.0 * float(np.mean([r["success"] for r in ref.values()]))
    if lat_c and lat_r:
        pts = []
        for a in ARMS:
            for s in SEEDS:
                for h, d in (("c", lat_c), ("r", lat_r)):
                    lt = latent_h5(d / f"{a}-s{s}.json")
                    pts.append({"run": run_name(a, s, h), "S": per[a][h][str(s)], **lt})
        out["points"] = pts
        out["spearman_D5"] = spearman([p["D5"] for p in pts], [p["S"] for p in pts])
        out["spearman_A5"] = spearman([p["A5"] for p in pts], [p["S"] for p in pts])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--latent-c", type=Path, default=None)
    ap.add_argument("--latent-r", type=Path, default=None)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=20261216)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = report(a.runs, a.ref, a.latent_c, a.latent_r, a.resamples, a.boot_seed)
    s = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(s + "\n")
    print(f"row {out['row']}")
    print(json.dumps(out["controls"]))
    if "contrasts" in out:
        for k, v in out["contrasts"].items():
            for q in ("c", "r", "J"):
                x = v[q]
                print(f"{k:22s} {q}  {x['point']:+6.2f}  95 % [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
                      f"  90 % [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}]")
        for arm, v in out["success"].items():
            print(f"{arm:10s} bare {v['c']['mean']:5.1f} {[round(v['c'][str(s)], 1) for s in SEEDS]}"
                  f"  corr {v['r']['mean']:5.1f} {[round(v['r'][str(s)], 1) for s in SEEDS]}"
                  f"  corr-bare {v['corr_minus_bare']:+.1f}  95 % {[round(x, 1) for x in out['corr_effect'][arm]['ci95']]}")
        print(f"f32 {out['f32']:.1f}")
        if "spearman_D5" in out:
            print(f"spearman D5 {out['spearman_D5']:+.3f}  A5 {out['spearman_A5']:+.3f}")


if __name__ == "__main__":
    main()
