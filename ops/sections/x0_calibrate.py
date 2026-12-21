"""X0: the common bench reads Tetra's Gaussian error where the journals put it.

Target: MSE 0.08506 a dimension at 2.000 b/dim, N(0,1) blocks, one gain bit,
norm rule (`docs/mesures/innovation-tetra-v2-forme-2026-11-11.txt`, section 1;
the Rust encoder reads 0.0851). Protocol of that note: two Lloyd centroids
fitted on the training blocks, the error read on the others.

    python ops/sections/x0_calibrate.py --blocks 20000 --seed 2 --workers 6 --out <dir>
"""

from __future__ import annotations

import argparse
import math
import os
from multiprocessing import Pool

import numpy as np

import sectionbench as sb

TARGET = 0.08506
FACTORS = (0.86, 0.93, 1.00, 1.07, 1.14, 1.21, 1.28)
RUST_PAIR = (2, 4)  # the factors 1.00 and 1.14 of `Encoder::encode`
_BOOK = None


def _init():
    global _BOOK
    os.nice(10)
    _BOOK = sb.Codebook(sb.tetra_sections())


def _work(x):
    return _BOOK.encode(x, FACTORS)


def mse(x, t, train):
    c = sb.fit_gain_centroids(np.linalg.norm(x[:train], axis=1))
    return {rule: sb.block_sq_error(x[train:], t[train:], c, rule) / sb.DIM for rule in ("norm", "projection", "ideal")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=20000)
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    clock = sb.Clock()
    os.makedirs(a.out, exist_ok=True)
    book = sb.Codebook(sb.tetra_sections())
    lines = [sb.run_header("x0", a.seed, a.workers), f"{'blocks':<12} {a.blocks} ({a.train} train)", ""]
    lines.append(f"codebook     {book.bits():.6f} bits a block, {len(book.sections)} sections")

    x = np.random.default_rng(a.seed).standard_normal((a.blocks, sb.DIM))
    parts = [x[i : i + 256] for i in range(0, a.blocks, 256)]
    with Pool(a.workers, initializer=_init) as pool:
        t_all = np.concatenate(pool.map(_work, parts, chunksize=1))
    np.save(os.path.join(a.out, "t_by_factor.npy"), t_all)

    rows = []
    for name, cols in (("all seven scales", list(range(len(FACTORS)))), ("the Rust pair", list(RUST_PAIR))):
        t = t_all[:, cols].max(axis=1)
        for rule, e in mse(x, t, a.train).items():
            m, se = e.mean(), e.std(ddof=1) / math.sqrt(len(e))
            rows.append((name, rule, m, se, 10 * math.log10(m / TARGET), 0.5 * math.log2(1 / m) / 2))
    lines.append("")
    lines.append(f"{'scales':<18}{'gain rule':<12}{'MSE/dim':>10}{'SE':>10}{'dB vs target':>14}{'retention':>11}")
    for name, rule, m, se, db, ret in rows:
        lines.append(f"{name:<18}{rule:<12}{m:>10.5f}{se:>10.5f}{db:>+14.3f}{ret:>10.2%}")
    share = np.bincount(t_all.argmax(axis=1), minlength=len(FACTORS)) / a.blocks
    lines.append("")
    lines.append("winning factor   " + "  ".join(f"{f:.2f}: {s:.1%}" for f, s in zip(FACTORS, share)))
    lines.append(f"target           {TARGET} (innovation-tetra-v2-forme, section 1)")
    lines.append("")
    lines.append(clock.line())
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "x0.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(a.out, "x0-calibrage.csv"), "w") as f:
        f.write("config,seed,n_blocks,bits_block,scales,gain_rule,mse_dim,se,delta_db_target\n")
        for name, rule, m, se, db, _ in rows:
            f.write(f"8x3,{a.seed},{a.blocks - a.train},{book.bits() + 1:.4f},{name.replace(' ', '_')},{rule},{m:.6f},{se:.6f},{db:.4f}\n")


if __name__ == "__main__":
    main()
