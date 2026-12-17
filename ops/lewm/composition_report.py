"""Analysis of `latent_error.py` outputs for prereg LEWM-C (§7, §8 table C).

    composition_report.py --arm tetra=s3.json,s4.json,s5.json --arm leech1c12=... \
        --arm gptq2g64=... --arm gptq2g192=... --arm gptq3g64=... \
        --scalar gptq2g64,gptq2g192,gptq3g64 --lattice tetra,leech1c12 --dose gptq3g64 --ref tetra \
        [--failed-control 3 ...] [--out report.json]

Two metrics per (arm, seed) and h, both means over windows:
  A(h) = E_arm(h) - E_f32(h): added error against the f32 model's embedding of
         the true frame, the planner's cost geometry;
  D(h) = mean ||pred_arm - pred_f32||^2: the arm's drift from the f32 rollout
         itself, no target (`sqdev` in the files).
Growth G = M(h_hi) / M(h_lo), h_lo = 1, h_hi = 5.

Fit per metric, one point per (arm, seed): ln G = alpha + beta ln M(h_lo) + gamma s,
s = 1 for the --scalar arms. OLS. Also reported: the classical OLS t interval
of gamma (df = points - 3), and the slope fitted on the scalar arms alone.

Bootstrap, --resamples draws, --boot-seed fixed, two stages: one vector of seed
indices drawn with replacement and applied to EVERY arm (seed k is the same
rotation in every arm), then the latent episodes with replacement (all windows
of an episode together), shared by every run. Percentile intervals.

Matched reading, model-free: per seed, G of --dose against G of --ref, paired
by seed value. Replication of LEWM-G, description only: Q(h) = M_a(h) / M_b(h)
for --q-pair, and Q(h_hi) / Q(h_lo) per seed.

Table C (§8), rows in order:
  C1 a control named by --failed-control among 2, 3, 4, 6;
  C5 control 5 fails (dose arm's seed-mean M(h_lo) not below the minimum over
     the --lattice arms, on A or on D), or more than 1 % of resamples cannot be
     fitted (some M <= 0), or fewer than 3 seeds;
  C2 on BOTH metrics: bootstrap 95 % interval of e^gamma above 1, OLS t 95 %
     interval of gamma above 0, point e^gamma >= 1.25, and G_dose > G_ref on
     every seed;
  C3 on BOTH metrics: bootstrap 90 % interval of e^gamma inside [0.80, 1.25];
  C4 on BOTH metrics: bootstrap 95 % interval of e^gamma below 1;
  C5 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from latent_report import episode_sums

MARGIN = 1.25
METRICS = ("A", "D")


def load(path: Path):
    d = json.loads(Path(path).read_text())
    rows = d["rows"]
    win = np.array([[r["episode"], r["start"]] for r in rows], dtype=np.int64)
    e = np.array([r["sqerr"] for r in rows], dtype=np.float64)
    e0 = np.array([r["sqerr_f32"] for r in rows], dtype=np.float64)
    if "sqdev" not in rows[0]:
        raise SystemExit(f"{path}: no 'sqdev' column; written by a latent_error.py older than LEWM-C")
    dv = np.array([r["sqdev"] for r in rows], dtype=np.float64)
    return d["meta"], win, e, e0, dv


def seed_of(meta: dict, path: str) -> int:
    sd = meta.get("state_dict") or ""
    m = re.search(r"-s(\d+)(?:-[^/]*)?/state_dict\.pt$", sd)
    if not m:
        raise SystemExit(f"{path}: cannot read the rotation seed from state_dict {sd!r}")
    return int(m.group(1))


def ols(x: np.ndarray, s: np.ndarray, y: np.ndarray):
    """(coef, se) of y = alpha + beta x + gamma s, classical OLS standard errors."""
    X = np.column_stack([np.ones_like(x), x, s])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    dof = len(y) - 3
    sigma2 = float(r @ r) / dof if dof > 0 else float("nan")
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    return coef, np.sqrt(np.diag(cov))


def t975(dof: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
             10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
             18: 2.101, 19: 2.093, 20: 2.086}
    return table.get(dof, 1.96)


def gate(overlap: bool, metrics_fitted: int, unfittable_share: float, n_seeds: int) -> bool:
    """Control 5 and the conditions without which table C reads C5."""
    return overlap and metrics_fitted == len(METRICS) and unfittable_share <= 0.01 and n_seeds >= 3


def decide(failed: set[int], gate_ok: bool, m: dict) -> str:
    """m: per metric {'eg95': [lo, hi], 'eg90': [lo, hi], 'g_t95': [lo, hi], 'eg': point, 'matched': [bool...]}."""
    if failed & {2, 3, 4, 6}:
        return "C1"
    if not gate_ok:
        return "C5"
    if all(v["eg95"][0] > 1 and v["g_t95"][0] > 0 and v["eg"] >= MARGIN and all(v["matched"]) for v in m.values()):
        return "C2"
    if all(1 / MARGIN <= v["eg90"][0] and v["eg90"][1] <= MARGIN for v in m.values()):
        return "C3"
    if all(v["eg95"][1] < 1 for v in m.values()):
        return "C4"
    return "C5"


def analyse(arms: dict[str, dict], win: np.ndarray, e0: np.ndarray, scalar: set[str], lattice: set[str],
            dose: str, ref: str, q_pair: tuple[str, str], h_lo: int, h_hi: int, resamples: int,
            boot_seed: int, failed: set[int]) -> dict:
    """arms[name] = {'seeds': [int...], 'e': (S, W, H) sqerr, 'd': (S, W, H) sqdev}, seeds sorted, equal sets."""
    names = list(arms)
    seeds = arms[names[0]]["seeds"]
    for a in names:
        if arms[a]["seeds"] != seeds:
            raise SystemExit(f"{a}: seeds {arms[a]['seeds']} differ from {names[0]}'s {seeds}")
    n_s = len(seeds)
    episodes = np.unique(win[:, 0])
    n_ep = len(episodes)
    cnt = episode_sums(win[:, 0], np.ones((len(win), 1)), episodes)[:, 0]
    S0 = episode_sums(win[:, 0], e0, episodes)
    SE = {a: np.stack([episode_sums(win[:, 0], x, episodes) for x in arms[a]["e"]]) for a in names}
    SD = {a: np.stack([episode_sums(win[:, 0], x, episodes) for x in arms[a]["d"]]) for a in names}
    lo, hi = h_lo - 1, h_hi - 1

    def metric(weights):  # -> {"A": {arm: (S, H)}, "D": {...}}
        den = weights @ cnt
        E0 = (weights @ S0) / den
        A = {a: np.einsum("e,seh->sh", weights, SE[a]) / den - E0 for a in names}
        D = {a: np.einsum("e,seh->sh", weights, SD[a]) / den for a in names}
        return {"A": A, "D": D}

    def fit(M: dict, pick: list[int]):
        xs, ss, ys = [], [], []
        for a in names:
            for i in pick:
                m1, m5 = M[a][i, lo], M[a][i, hi]
                if m1 <= 0 or m5 <= 0:
                    return None
                xs.append(math.log(m1)); ys.append(math.log(m5 / m1)); ss.append(1.0 if a in scalar else 0.0)
        return np.array(xs), np.array(ss), np.array(ys)

    ident = list(range(n_s))
    pt = metric(np.ones(n_ep))
    rng = np.random.default_rng(boot_seed)
    boot = {k: [] for k in METRICS}
    bad = 0
    for _ in range(resamples):
        pick = rng.integers(0, n_s, n_s).tolist()
        w = np.bincount(rng.integers(0, n_ep, n_ep), minlength=n_ep).astype(np.float64)
        Mb = metric(w)
        got = {k: fit(Mb[k], pick) for k in METRICS}
        if any(v is None for v in got.values()):
            bad += 1
            continue
        for k, (x, s, y) in got.items():
            # a resample whose seeds collapse to one value still fits (5 x-values, 2 families)
            boot[k].append(ols(x, s, y)[0])

    def pct(v, level):
        a = (1 - level) / 2
        return np.quantile(v, [a, 1 - a]).tolist()

    out_metrics, decide_in, overlap_all = {}, {}, True
    for k in METRICS:
        M = pt[k]
        f = fit(M, ident)
        per_arm = {a: {
            "scalar": a in scalar,
            "per_seed": M[a].tolist(),
            "lo_seed_mean": float(M[a][:, lo].mean()),
            "growth_per_seed": (M[a][:, hi] / M[a][:, lo]).tolist(),
            "growth_of_seed_means": float(M[a][:, hi].mean() / M[a][:, lo].mean()),
        } for a in names}
        lat_min = min(per_arm[a]["lo_seed_mean"] for a in lattice)
        overlap = per_arm[dose]["lo_seed_mean"] < lat_min
        overlap_all &= overlap
        matched = [bool(per_arm[dose]["growth_per_seed"][i] > per_arm[ref]["growth_per_seed"][i]) for i in range(n_s)]
        qa, qb = q_pair
        q_ratio = [float((M[qa][i, hi] / M[qb][i, hi]) / (M[qa][i, lo] / M[qb][i, lo])) for i in range(n_s)]
        res = {"arms": per_arm, "overlap": {"pass": bool(overlap), "dose_lo": per_arm[dose]["lo_seed_mean"],
                                              "lattice_min_lo": lat_min},
               "matched_dose_gt_ref_per_seed": matched, "q_pair": f"{qa}/{qb}", "q_ratio_per_seed": q_ratio}
        if f is not None:
            x, s, y = f
            coef, se = ols(x, s, y)
            dof = len(y) - 3
            g_t95 = [float(coef[2] - t975(dof) * se[2]), float(coef[2] + t975(dof) * se[2])]
            sc = s == 1
            slope_scalar = float(np.polyfit(x[sc], y[sc], 1)[0]) if sc.sum() >= 2 and np.ptp(x[sc]) > 0 else None
            B = np.array(boot[k])
            eg95 = [float(math.exp(v)) for v in pct(B[:, 2], 0.95)] if len(B) else [float("nan")] * 2
            eg90 = [float(math.exp(v)) for v in pct(B[:, 2], 0.90)] if len(B) else [float("nan")] * 2
            res["fit"] = {"alpha": float(coef[0]), "beta": float(coef[1]), "gamma": float(coef[2]),
                          "exp_gamma": float(math.exp(coef[2])), "points": int(len(y)), "dof": dof,
                          "gamma_t95": g_t95, "exp_gamma_ci95": eg95, "exp_gamma_ci90": eg90,
                          "beta_ci95": pct(B[:, 1], 0.95) if len(B) else None,
                          "slope_scalar_only": slope_scalar}
            decide_in[k] = {"eg95": eg95, "eg90": eg90, "g_t95": g_t95, "eg": float(math.exp(coef[2])),
                            "matched": matched}
        out_metrics[k] = res

    unfittable_share = bad / resamples
    gate_ok = gate(overlap_all, len(decide_in), unfittable_share, n_s)
    row = decide(failed, gate_ok, decide_in)
    return {
        "windows": int(len(win)), "episodes": int(n_ep), "seeds": seeds, "h_lo": h_lo, "h_hi": h_hi,
        "resamples": resamples, "boot_seed": boot_seed, "resamples_unfittable": bad,
        "unfittable_share": unfittable_share, "margin": MARGIN,
        "E_f32": ((np.ones(n_ep) @ S0) / (np.ones(n_ep) @ cnt)).tolist(),
        "metrics": out_metrics, "control5_overlap": bool(overlap_all),
        "failed_controls": sorted(failed), "table_C": row,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="name=file[,file...] (one file per seed)")
    ap.add_argument("--scalar", required=True)
    ap.add_argument("--lattice", required=True)
    ap.add_argument("--dose", default="gptq3g64")
    ap.add_argument("--ref", default="tetra")
    ap.add_argument("--q-pair", default="gptq2g192/tetra")
    ap.add_argument("--h-lo", type=int, default=1)
    ap.add_argument("--h-hi", type=int, default=5)
    ap.add_argument("--window-seed", type=int, default=1, help="every file must carry this window seed")
    ap.add_argument("--context", type=int, default=1)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--failed-control", type=int, action="append", default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    arms, win0, e00 = {}, None, None
    for spec in args.arm:
        name, files = spec.split("=", 1)
        recs = []
        for f in files.split(","):
            meta, win, e, e0, dv = load(Path(f))
            if meta.get("window_seed") != args.window_seed or meta.get("context") != args.context \
                    or meta.get("horizon", 0) < args.h_hi:
                raise SystemExit(f"{f}: window_seed {meta.get('window_seed')}, context {meta.get('context')}, "
                                 f"horizon {meta.get('horizon')}; expected {args.window_seed}, {args.context}, >= {args.h_hi}")
            sd = meta.get("state_dict") or ""
            if f"/{name}-s" not in sd:
                raise SystemExit(f"{f}: labelled {name!r} but its state_dict is {sd!r}")
            if win0 is None:
                win0, e00 = win, e0
            if not np.array_equal(win, win0):
                raise SystemExit(f"{f}: windows differ from the first file")
            if not np.allclose(e0, e00, rtol=1e-6, atol=0):
                raise SystemExit(f"{f}: f32 rollout error differs from the first file")
            recs.append((seed_of(meta, f), e, dv))
        recs.sort(key=lambda r: r[0])
        arms[name] = {"seeds": [r[0] for r in recs], "e": np.stack([r[1] for r in recs]),
                      "d": np.stack([r[2] for r in recs])}
    scalar, lattice = set(args.scalar.split(",")), set(args.lattice.split(","))
    unknown = (scalar | lattice | {args.dose, args.ref, *args.q_pair.split("/")}) - set(arms)
    if unknown:
        raise SystemExit(f"arms named but not given: {sorted(unknown)}")
    rep = analyse(arms, win0, e00, scalar, lattice, args.dose, args.ref, tuple(args.q_pair.split("/")),
                  args.h_lo, args.h_hi, args.resamples, args.boot_seed, set(args.failed_control))
    print(f"{rep['windows']} windows, {rep['episodes']} episodes, seeds {rep['seeds']}, "
          f"unfittable resamples {rep['resamples_unfittable']}")
    for k, v in rep["metrics"].items():
        print(f"[{k}]")
        for a, w in v["arms"].items():
            print(f"  {a:10s} {k}(h{args.h_lo}) {w['lo_seed_mean']:.4f}  growth per seed "
                  + " ".join(f"{g:.3f}" for g in w["growth_per_seed"]) + f"  of seed means {w['growth_of_seed_means']:.3f}")
        if "fit" in v:
            f = v["fit"]
            print(f"  beta {f['beta']:.3f}  e^gamma {f['exp_gamma']:.3f}  boot95 {f['exp_gamma_ci95']}  "
                  f"boot90 {f['exp_gamma_ci90']}  gamma t95 {f['gamma_t95']}  scalar-only slope {f['slope_scalar_only']}")
        print(f"  overlap {v['overlap']}  matched {v['matched_dose_gt_ref_per_seed']}  "
              f"Q ratio {v['q_pair']} " + " ".join(f"{q:.3f}" for q in v["q_ratio_per_seed"]))
    print(f"table C row {rep['table_C']}")
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
