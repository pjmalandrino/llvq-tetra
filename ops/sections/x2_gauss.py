"""X2: Gaussian rate-distortion of an equal split, paired against Tetra.

Both codebooks read the same N(0,1) blocks, the same scales and the same gain
centroids. The split is read at the two row budgets of `rows_around` and
interpolated to 47 bits. Prereg: proofs/preregistration-sections-x2-*.md.

    python ops/sections/x2_gauss.py --config 6x4 --seed 1 --workers 6 --out <dir>
    python ops/sections/x2_gauss.py --config 6x4 --dry-run     # builds, prints the bits, reads no error
"""

from __future__ import annotations

import argparse
import math
import os
from multiprocessing import Pool

import numpy as np

import sectionbench as sb

FACTORS = (0.86, 0.93, 1.00, 1.07, 1.14, 1.21, 1.28)
CONFIGS = {"12x2": 12, "8x3": 8, "6x4": 6, "4x6": 4, "3x8": 3, "2x12": 2}
_BOOKS = None


def books(config: str):
    d = CONFIGS[config]
    lo, hi = sb.rows_around(d)
    return [
        ("tetra", sb.Codebook(sb.tetra_sections())),
        ("below", sb.Codebook(sb.split_sections(d, lo))),
        ("above", sb.Codebook(sb.split_sections(d, hi))),
    ]


def _init(config: str):
    global _BOOKS
    os.nice(10)
    _BOOKS = books(config)


def _work(x):
    return [b.encode(x, FACTORS, chunk=len(x)).max(axis=1) for _, b in _BOOKS]


def paired_db(e: np.ndarray, e0: np.ndarray):
    """`10 log10(mean e / mean e0)` and its standard error, by the delta method."""
    m, m0 = e.mean(), e0.mean()
    se = (10 / math.log(10)) * (e / m - e0 / m0).std(ddof=1) / math.sqrt(len(e))
    return 10 * math.log10(m / m0), se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--blocks", type=int, default=20000)
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    bk = books(a.config)
    d = CONFIGS[a.config]
    lo, hi = sb.rows_around(d)
    if a.dry_run:
        for (name, b), rows in zip(bk, (None, lo, hi)):
            print(f"{name:<6} {b.bits():.4f} bits, rows {rows}, patterns {[p.n_patterns for p in b.plans]}")
        x = np.random.default_rng(0).standard_normal((8, sb.DIM))
        assert all(np.isfinite(b.encode(x, FACTORS[:1])).all() for _, b in bk)
        print("dry run: the three codebooks encode 8 blocks; no error was read")
        return
    assert a.out, "--out is required outside a dry run"

    clock = sb.Clock()
    os.makedirs(a.out, exist_ok=True)
    lines = [sb.run_header("x2", a.seed, a.workers), f"{'config':<12} {a.config}", f"{'blocks':<12} {a.blocks} ({a.train} train)", ""]
    x = np.random.default_rng(a.seed).standard_normal((a.blocks, sb.DIM))
    parts = [x[i : i + a.chunk] for i in range(0, a.blocks, a.chunk)]
    with Pool(a.workers, initializer=_init, initargs=(a.config,)) as pool:
        res = pool.map(_work, parts, chunksize=1)
    t = [np.concatenate([r[i] for r in res]) for i in range(3)]

    c = sb.fit_gain_centroids(np.linalg.norm(x[: a.train], axis=1))
    xe = x[a.train :]
    err = [sb.block_sq_error(xe, ti[a.train :], c, "norm") / sb.DIM for ti in t]
    np.save(os.path.join(a.out, f"x2-{a.config}-s{a.seed}-blocks.npy"), np.stack(err).astype(np.float32))

    rows = []
    for i in (1, 2):
        db, se = paired_db(err[i], err[0])
        rows.append((bk[i][0], bk[i][1].bits() + 1, err[i].mean(), db, se))
    (_, b1, _, d1, s1), (_, b2, _, d2, s2) = rows
    w = 0.0 if b2 == b1 else (48.0 - b1) / (b2 - b1)
    rows.append(("at48", 48.0, float("nan"), d1 + w * (d2 - d1), math.hypot((1 - w) * s1, w * s2)))

    lines.append(f"{'arm':<8}{'bits/block':>11}{'MSE/dim':>10}{'dB vs Tetra':>13}{'paired SE':>11}")
    lines.append(f"{'tetra':<8}{bk[0][1].bits() + 1:>11.4f}{err[0].mean():>10.5f}{0:>13.3f}{'':>11}")
    for name, b, m, db, se in rows:
        lines.append(f"{name:<8}{b:>11.4f}{m:>10.5f}{db:>+13.3f}{se:>11.3f}")
    lines += ["", clock.line()]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, f"x2-{a.config}-s{a.seed}.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(a.out, f"x2-{a.config}-s{a.seed}.csv"), "w") as f:
        f.write("config,seed,n_blocks,arm,bits_block,mse_dim,mse_dim_tetra,delta_db,paired_se_db\n")
        for name, b, m, db, se in rows:
            f.write(f"{a.config},{a.seed},{len(xe)},{name},{b:.4f},{m:.6f},{err[0].mean():.6f},{db:.4f},{se:.4f}\n")


if __name__ == "__main__":
    main()
