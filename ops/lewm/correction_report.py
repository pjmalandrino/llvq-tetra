"""Table R and table S of prereg LEWM-R (§9, §11, §12).

    correction_report.py --bare tetra=f3,f4,f5 ... --corr tetra=g3,g4,g5 ... \
        --scalar gptq2g64,gptq2g192,gptq3g64 --lattice tetra,leech1c12 [--failed-control N] --out r.json

The bare files are LEWM-C's latent files, the corrected files those of the
rollout-aware corrected models; every file must carry window seed 1,
context 1, horizon >= 5, the same windows and the same f32 rollout error
(the checks of composition_report.main, plus: each corrected file names a
state dict under a `-r/` directory, each bare file one that does not).

Per metric M in {A, D}, the family effect gamma is the coefficient of s in
the OLS ln(M(5)/M(1)) = alpha + beta ln M(1) + gamma s over the 15
(arm, seed) points, as composition_report. The interaction is
I = exp(gamma_R) / exp(gamma_C): corrected over bare.

Bootstrap, one loop for both halves: per resample, one vector of seed
indices (shared across arms and halves) and one episode resample (shared
across files and halves); both halves are fitted on it. A resample that
cannot be fitted on either half is dropped for both. Percentile intervals.

Table R (rows in order, first match applies):
  R1 control 1, 2, 3 or 6 failed (passed as --failed-control);
  R2 control 4 failed: gptq2g192 corrected seed-mean D(5) > 0.8 x bare, or
     corrected seed-mean A(5) >= bare;
  R3 control 5 failed on the corrected models (gptq3g64 seed-mean M(1) not
     below the lattice minimum on A or D), or more than 1 % of paired
     resamples unfittable, or fewer than 3 seeds;
  R4 on BOTH metrics: 95 % interval of I below 1 and point I <= 0.80;
  R5 on BOTH metrics: 90 % interval of I inside [0.80, 1.25];
  R6 on BOTH metrics: 95 % interval of I above 1;
  R7 otherwise.
Table S is composition_report's table C on the corrected files, renamed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from composition_report import METRICS, analyse, load, ols, seed_of
from latent_report import episode_sums

MARGIN = 1.25
CONTROL4_D = 0.8
DOSE_ARM, REF_ARM, CTRL4_ARM = "gptq3g64", "tetra", "gptq2g192"


def control4(bare: dict, corr: dict, arm: str = CTRL4_ARM, h: int = 5) -> dict:
    """bare/corr: {'A': {arm: (S, H)}, 'D': {...}} point metrics."""
    d_b, d_c = bare["D"][arm][:, h - 1].mean(), corr["D"][arm][:, h - 1].mean()
    a_b, a_c = bare["A"][arm][:, h - 1].mean(), corr["A"][arm][:, h - 1].mean()
    return {"arm": arm, "D5_ratio": float(d_c / d_b), "A5_ratio": float(a_c / a_b),
            "pass": bool(d_c <= CONTROL4_D * d_b and a_c < a_b)}


def overlap(M: dict, lattice: set[str], dose: str = DOSE_ARM, lo: int = 0) -> bool:
    lat_min = min(M[a][:, lo].mean() for a in lattice)
    return bool(M[dose][:, lo].mean() < lat_min)


def decide_r(failed: set[int], ctl4: bool, ctl5: bool, unfittable_share: float, n_seeds: int, m: dict) -> str:
    """m: per metric {'I': point, 'I95': [lo, hi], 'I90': [lo, hi]}."""
    if failed & {1, 2, 3, 6}:
        return "R1"
    if not ctl4:
        return "R2"
    if not ctl5 or unfittable_share > 0.01 or n_seeds < 3 or len(m) != len(METRICS):
        return "R3"
    if all(v["I95"][1] < 1 and v["I"] <= 1 / MARGIN for v in m.values()):
        return "R4"
    if all(1 / MARGIN <= v["I90"][0] and v["I90"][1] <= MARGIN for v in m.values()):
        return "R5"
    if all(v["I95"][0] > 1 for v in m.values()):
        return "R6"
    return "R7"


S_OF_C = {"C1": "S1", "C2": "S2", "C3": "S3", "C4": "S4", "C5": "S5"}


class Half:
    """Episode sums of one half (bare or corrected) of the 2x2."""

    def __init__(self, arms: dict, win: np.ndarray, e0: np.ndarray, episodes: np.ndarray):
        self.names = list(arms)
        self.cnt = episode_sums(win[:, 0], np.ones((len(win), 1)), episodes)[:, 0]
        self.S0 = episode_sums(win[:, 0], e0, episodes)
        self.SE = {a: np.stack([episode_sums(win[:, 0], x, episodes) for x in arms[a]["e"]]) for a in arms}
        self.SD = {a: np.stack([episode_sums(win[:, 0], x, episodes) for x in arms[a]["d"]]) for a in arms}

    def metric(self, w: np.ndarray) -> dict:
        den = w @ self.cnt
        E0 = (w @ self.S0) / den
        A = {a: np.einsum("e,seh->sh", w, self.SE[a]) / den - E0 for a in self.names}
        D = {a: np.einsum("e,seh->sh", w, self.SD[a]) / den for a in self.names}
        return {"A": A, "D": D}


def gamma(M: dict, scalar: set[str], pick: list[int], lo: int, hi: int):
    xs, ss, ys = [], [], []
    for a in M:
        for i in pick:
            m1, m5 = M[a][i, lo], M[a][i, hi]
            if m1 <= 0 or m5 <= 0:
                return None
            xs.append(math.log(m1)); ys.append(math.log(m5 / m1)); ss.append(1.0 if a in scalar else 0.0)
    return float(ols(np.array(xs), np.array(ss), np.array(ys))[0][2])


def interaction(bare: dict, corr: dict, win: np.ndarray, e0: np.ndarray, scalar: set[str], h_lo: int, h_hi: int,
                resamples: int, boot_seed: int) -> dict:
    episodes = np.unique(win[:, 0])
    n_ep = len(episodes)
    hb, hc = Half(bare, win, e0, episodes), Half(corr, win, e0, episodes)
    n_s = len(bare[next(iter(bare))]["seeds"])
    lo, hi = h_lo - 1, h_hi - 1
    ident = list(range(n_s))
    pb, pc = hb.metric(np.ones(n_ep)), hc.metric(np.ones(n_ep))
    point = {}
    for k in METRICS:
        gb, gc = gamma(pb[k], scalar, ident, lo, hi), gamma(pc[k], scalar, ident, lo, hi)
        point[k] = None if gb is None or gc is None else {"exp_gamma_C": math.exp(gb), "exp_gamma_R": math.exp(gc),
                                                         "I": math.exp(gc - gb)}
    rng = np.random.default_rng(boot_seed)
    boot = {k: [] for k in METRICS}
    bad = 0
    for _ in range(resamples):
        pick = rng.integers(0, n_s, n_s).tolist()
        w = np.bincount(rng.integers(0, n_ep, n_ep), minlength=n_ep).astype(np.float64)
        mb, mc = hb.metric(w), hc.metric(w)
        got = {}
        for k in METRICS:
            gb, gc = gamma(mb[k], scalar, pick, lo, hi), gamma(mc[k], scalar, pick, lo, hi)
            if gb is None or gc is None:
                got = None
                break
            got[k] = gc - gb
        if got is None:
            bad += 1
            continue
        for k, v in got.items():
            boot[k].append(v)

    def pct(v, level):
        a = (1 - level) / 2
        return [float(math.exp(q)) for q in np.quantile(v, [a, 1 - a])] if len(v) else [float("nan")] * 2

    out = {}
    for k in METRICS:
        if point[k] is None:
            continue
        out[k] = dict(point[k], I95=pct(boot[k], 0.95), I90=pct(boot[k], 0.90))
    return {"metrics": out, "resamples": resamples, "boot_seed": boot_seed, "unfittable": bad,
            "unfittable_share": bad / resamples, "seeds": n_s, "point_bare": pb, "point_corr": pc}


def describe(pb: dict, pc: dict, h_max: int) -> dict:
    """Per arm, corrected over bare M(1), M(5); growth to h_max; equal-rate pairs."""
    out = {}
    for k in METRICS:
        per = {}
        for a in pb[k]:
            b, c = pb[k][a].mean(0), pc[k][a].mean(0)
            per[a] = {"corr_over_bare_h1": float(c[0] / b[0]), "corr_over_bare_h5": float(c[4] / b[4]),
                      "growth5_bare": float(b[4] / b[0]), "growth5_corr": float(c[4] / c[0])}
            if len(b) >= h_max:
                per[a].update({f"growth{h_max}_bare": float(b[h_max - 1] / b[0]),
                               f"growth{h_max}_corr": float(c[h_max - 1] / c[0])})
        out[k] = per
    for k in METRICS:
        g, t = pc[k].get("gptq2g192"), pb[k].get("tetra")
        if g is not None and t is not None:
            out[k]["corr_gptq2g192_h5_over_bare_tetra_h5"] = float(g.mean(0)[4] / t.mean(0)[4])
            out[k]["corr_gptq2g192_h5_over_corr_tetra_h5"] = float(g.mean(0)[4] / pc[k]["tetra"].mean(0)[4])
    return out


def read_half(specs: list[str], want_corrected: bool, window_seed: int, context: int, h_hi: int, ref=None):
    arms, win0, e00 = {}, None, None
    if ref is not None:
        win0, e00 = ref
    for spec in specs:
        name, files = spec.split("=", 1)
        recs = []
        for f in files.split(","):
            meta, win, e, e0, dv = load(Path(f))
            if meta.get("window_seed") != window_seed or meta.get("context") != context \
                    or meta.get("horizon", 0) < h_hi:
                raise SystemExit(f"{f}: window seed, context or horizon not as required")
            sd = meta.get("state_dict") or ""
            if f"/{name}-s" not in sd:
                raise SystemExit(f"{f}: labelled {name!r} but its state_dict is {sd!r}")
            if want_corrected != sd.endswith("-r/state_dict.pt"):
                raise SystemExit(f"{f}: state dict {sd!r} is not a {'corrected' if want_corrected else 'bare'} model")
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
    return arms, win0, e00


def report(bare: dict, corr: dict, win: np.ndarray, e0: np.ndarray, scalar: set[str], lattice: set[str],
           failed: set[int], resamples: int = 2000, boot_seed: int = 0, h_lo: int = 1, h_hi: int = 5) -> dict:
    if sorted(bare) != sorted(corr):
        raise SystemExit(f"arms differ: {sorted(bare)} vs {sorted(corr)}")
    for a in bare:
        if bare[a]["seeds"] != corr[a]["seeds"] or bare[a]["seeds"] != bare[next(iter(bare))]["seeds"]:
            raise SystemExit(f"{a}: seeds differ between halves or arms")
    it = interaction(bare, corr, win, e0, scalar, h_lo, h_hi, resamples, boot_seed)
    pb, pc = it.pop("point_bare"), it.pop("point_corr")
    ctl4 = control4(pb, pc)
    ctl5 = all(overlap(pc[k], lattice, lo=h_lo - 1) for k in METRICS)
    row_r = decide_r(failed, ctl4["pass"], ctl5, it["unfittable_share"], it["seeds"], it["metrics"])
    # table S: composition_report on the corrected half; LEWM-R controls 1, 2, 3, 6 -> its 2, 3, 4, 6
    fmap = {1: 2, 2: 3, 3: 4, 6: 6}
    s = analyse(corr, win, e0, scalar, lattice, DOSE_ARM, REF_ARM, ("gptq2g192", "tetra"), h_lo, h_hi,
                resamples, boot_seed, {fmap[c] for c in failed if c in fmap})
    row_s = S_OF_C[s["table_C"]] if row_r not in ("R1", "R2", "R3") else None
    return {"table_R": row_r, "table_S": row_s, "interaction": it, "control4": ctl4, "control5_corrected": ctl5,
            "failed_controls": sorted(failed), "table_S_detail": {k: s["metrics"][k].get("fit") for k in METRICS},
            "description": describe(pb, pc, h_max=min(pb["A"]["tetra"].shape[1], 10))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bare", action="append", required=True)
    ap.add_argument("--corr", action="append", required=True)
    ap.add_argument("--scalar", required=True)
    ap.add_argument("--lattice", required=True)
    ap.add_argument("--window-seed", type=int, default=1)
    ap.add_argument("--context", type=int, default=1)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--failed-control", type=int, action="append", default=[])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    bare, win, e0 = read_half(args.bare, False, args.window_seed, args.context, 5)
    corr, _, _ = read_half(args.corr, True, args.window_seed, args.context, 5, ref=(win, e0))
    rep = report(bare, corr, win, e0, set(args.scalar.split(",")), set(args.lattice.split(",")),
                 set(args.failed_control), args.resamples, args.boot_seed)
    it = rep["interaction"]
    print(f"seeds {it['seeds']}, unfittable paired resamples {it['unfittable']}")
    for k, v in it["metrics"].items():
        print(f"[{k}] e^gamma bare {v['exp_gamma_C']:.3f}  corrected {v['exp_gamma_R']:.3f}  "
              f"I {v['I']:.3f}  95 {v['I95']}  90 {v['I90']}")
    print(f"control 4 {rep['control4']}  control 5 (corrected) {rep['control5_corrected']}")
    print(f"table R row {rep['table_R']}  table S row {rep['table_S']}")
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
