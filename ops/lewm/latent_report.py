"""Analysis of `latent_error.py` outputs (prereg LEWM-G §5.2, §8 A).

    latent_report.py --arm tetra=s0.json,s1.json,s2.json --arm leech1c12=s0.json,... \
                     [--ratio tetra/leech1c12 ...] [--out report.json]

Per arm, per seed and seed-averaged, per h:
- E(h): mean over windows of the squared error (summed over dims);
- X(h) = E_arm(h) / E_f32(h) - 1, E_f32 the f32 model's own rollout error on
  the same windows (every file carries it; they must agree);
- for each `--ratio a/b`: R(h) = X_a(h) / X_b(h), per seed (seed i of a
  with seed i of b) and on the seed-averaged X.

Intervals: percentile bootstrap clustered by episode, `--resamples` (2,000)
draws of the latent episodes with replacement, `--boot-seed` fixed. One
draw is shared by every arm, seed and h, so the intervals of a ratio are
paired. Reported at 95 % and 90 % (the 90 % one serves the TOST rows).
Seed-averaged X is the mean of the per-seed X.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def load(path: Path):
    d = json.loads(Path(path).read_text())
    rows = d["rows"]
    win = np.array([[r["episode"], r["start"]] for r in rows], dtype=np.int64)
    e = np.array([r["sqerr"] for r in rows], dtype=np.float64)
    e0 = np.array([r["sqerr_f32"] for r in rows], dtype=np.float64)
    return d["meta"], win, e, e0


def episode_sums(ep_of_window: np.ndarray, x: np.ndarray, episodes: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(episodes, ep_of_window)
    out = np.zeros((len(episodes), x.shape[1]))
    np.add.at(out, idx, x)
    return out


def seed_of(meta: dict, path: str) -> int:
    """The rotation seed of a latent file, read from the state dict it names (`<arm>-s<seed>[-x]/state_dict.pt`)."""
    sd = meta.get("state_dict") or ""
    m = re.search(r"-s(\d+)(?:-[^/]*)?/state_dict\.pt$", sd)
    if not m:
        raise SystemExit(f"{path}: cannot read the rotation seed from state_dict {sd!r}")
    return int(m.group(1))


def interval(samples: np.ndarray, level: float):
    """Percentile interval per h of bootstrap samples (B, H): [[lo, hi], ...]."""
    a = (1 - level) / 2
    return np.quantile(samples, [a, 1 - a], axis=0).T.tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="name=file[,file...] (one file per seed)")
    ap.add_argument("--ratio", action="append", default=[], help="a/b: R = X_a / X_b")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    arms = {}
    ref_win = ref_e0 = ref_seeds = None
    for spec in args.arm:
        name, files = spec.split("=", 1)
        per_seed = []
        loaded = [(f, *load(Path(f))) for f in files.split(",")]
        # R_per_seed pairs index i of one arm with index i of the other: order every arm by its
        # rotation seed, so the pairing does not depend on the order of the command line.
        loaded.sort(key=lambda t: seed_of(t[1], t[0]))
        seeds = [seed_of(t[1], t[0]) for t in loaded]
        if ref_seeds is None:
            ref_seeds = seeds
        if args.ratio and seeds != ref_seeds:
            raise SystemExit(f"{name}: rotation seeds {seeds} differ from the first arm's {ref_seeds}")
        for f, meta, win, e, e0 in loaded:
            if ref_win is None:
                ref_win, ref_e0 = win, e0
            if not np.array_equal(win, ref_win):
                raise SystemExit(f"{f}: windows differ from the first file")
            if not np.allclose(e0, ref_e0, rtol=1e-6, atol=0):
                raise SystemExit(f"{f}: f32 rollout error differs from the first file")
            per_seed.append(e)
        arms[name] = np.stack(per_seed)  # (seeds, windows, H)

    episodes = np.unique(ref_win[:, 0])
    n_ep = len(episodes)
    counts_w = episode_sums(ref_win[:, 0], np.ones((len(ref_win), 1)), episodes)[:, 0]
    S0 = episode_sums(ref_win[:, 0], ref_e0, episodes)
    S = {a: np.stack([episode_sums(ref_win[:, 0], e, episodes) for e in v]) for a, v in arms.items()}

    rng = np.random.default_rng(args.boot_seed)
    draws = np.stack([np.bincount(rng.integers(0, n_ep, n_ep), minlength=n_ep) for _ in range(args.resamples)])
    draws = draws.astype(np.float64)  # (B, n_ep)

    def E_of(sums, weights):  # weights (B or 1, n_ep)
        return (weights @ sums) / (weights @ counts_w)[:, None]

    one = np.ones((1, n_ep))
    E0_pt, E0_bs = E_of(S0, one)[0], E_of(S0, draws)
    H = ref_e0.shape[1]
    report = {"windows": int(len(ref_win)), "episodes": int(n_ep), "resamples": args.resamples,
              "boot_seed": args.boot_seed, "E_f32": E0_pt.tolist(), "arms": {}, "ratios": {}}
    X_pt, X_bs = {}, {}
    for a, s in S.items():
        xs_pt = np.stack([E_of(si, one)[0] / E0_pt - 1 for si in s])  # (seeds, H)
        xs_bs = np.stack([E_of(si, draws) / E0_bs - 1 for si in s])  # (seeds, B, H)
        X_pt[a], X_bs[a] = xs_pt, xs_bs
        report["arms"][a] = {
            "E_per_seed": [E_of(si, one)[0].tolist() for si in s],
            "X_per_seed": xs_pt.tolist(),
            "X_per_seed_ci95": [interval(x, 0.95) for x in xs_bs],
            "X_mean": xs_pt.mean(0).tolist(),
            "X_mean_ci95": interval(xs_bs.mean(0), 0.95),
            "X_mean_ci90": interval(xs_bs.mean(0), 0.90),
        }
    for r in args.ratio:
        a, b = r.split("/")
        k = min(len(X_pt[a]), len(X_pt[b]))
        per_seed = [(X_pt[a][i] / X_pt[b][i]).tolist() for i in range(k)]
        per_seed_ci = [interval(X_bs[a][i] / X_bs[b][i], 0.95) for i in range(k)]
        mean_bs = X_bs[a].mean(0) / X_bs[b].mean(0)
        report["ratios"][r] = {
            "R_per_seed": per_seed,
            "R_per_seed_ci95": per_seed_ci,
            "R_mean": (X_pt[a].mean(0) / X_pt[b].mean(0)).tolist(),
            "R_mean_ci95": interval(mean_bs, 0.95),
            "R_mean_ci90": interval(mean_bs, 0.90),
        }

    print(f"{len(ref_win)} windows, {n_ep} episodes; E_f32(h) = " + " ".join(f"{v:.4g}" for v in E0_pt))
    for a, v in report["arms"].items():
        for h in range(H):
            lo, hi = v["X_mean_ci95"][h]
            print(f"  X[{a}] h={h + 1}: {v['X_mean'][h]:+.4f}  [{lo:+.4f}, {hi:+.4f}]  per seed "
                  + " ".join(f"{x[h]:+.4f}" for x in v["X_per_seed"]))
    for r, v in report["ratios"].items():
        for h in range(H):
            lo, hi = v["R_mean_ci95"][h]
            print(f"  R[{r}] h={h + 1}: {v['R_mean'][h]:.4f}  [{lo:.4f}, {hi:.4f}]  per seed "
                  + " ".join(f"{x[h]:.4f}" for x in v["R_per_seed"]))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
