"""Tetra-k on a Gaussian source: Tetra with each rank field narrowed to k bits.

Tetra-k keeps, in each section, the 2^k cheapest rank vectors: per class in
sections 1 and 3, both classes ranked together in section 2, as Tetra does.
k = 11 is the served Tetra. The search is `ops/sections/sectionbench.py`.

    python3 ops/sub1bit/tetra_k_gauss.py --workers 2 --out <dir>

Every fitted quantity (scale, centroids, constant) comes from the training
blocks, the first `--train` rows; the errors are read on the others.

Gain treatments:
  a_norm    the rule of x0_calibrate.py: |x|-relative scales, best t of a
            seven-scale window, two centroids fitted on |x|, picked by |x|
  a_ls      same point, two centroids fitted on t and picked by t (one bit)
  b_point   no gain bit: c * y, y nearest to x / s at one absolute scale s
  b_dir     no gain bit: c * y / |y|, the point of a_norm
  c_floor   the least-squares gain of each block, the point of a_norm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sections"))
import sectionbench as sb  # noqa: E402
from x0_calibrate import FACTORS, TARGET  # noqa: E402

KS = (11, 0, 1, 2, 3, 4, 5, 6, 7, 9)
CHUNK = 256
COARSE = tuple(np.geomspace(0.6, 8.0, 15))
N_COARSE, N_FINE = 512, 1024
_BOOKS: dict[int, sb.Codebook] = {}


def member(k: int) -> list[sb.Section]:
    o = sb.trio_order()
    end = tuple(sb.bound_for_rows(8, 1 << k, q) for q in (0, 1))
    mid = sb.bound_for_rows(8, 1 << k, None)
    return [sb.Section(tuple(o[:8]), end), sb.Section(tuple(o[8:16]), (mid, mid)), sb.Section(tuple(o[16:]), end)]


def book_of(k: int) -> sb.Codebook:
    if k not in _BOOKS:
        _BOOKS[k] = sb.Codebook(member(k))
    return _BOOKS[k]


def _init():
    os.nice(10)


def _work(task):
    """`rel`: t of each block and factor. `abs`: (<x, y>, |y|^2) at each scale s."""
    k, kind, x, scales = task
    book = book_of(k)
    if kind == "rel":
        return book.encode(x, scales)
    out = np.zeros((len(x), len(scales), 2))
    for i, s in enumerate(scales):
        z = x / s
        e, n = (v.astype(np.float64) for v in book.search(z))
        out[:, i, 0] = s * ((z**2).sum(axis=1) + n - e) / 2
        out[:, i, 1] = n
    return out


def run(pool, k, kind, x, scales):
    parts = [(k, kind, x[i : i + CHUNK], tuple(scales)) for i in range(0, len(x), CHUNK)]
    return np.concatenate(pool.map(_work, parts, chunksize=1))


def gain_error(x, t, c, rule):
    """As `block_sq_error`; the origin (t = -inf) reconstructs to zero."""
    e = sb.block_sq_error(x, np.where(np.isfinite(t), t, 0.0), c, rule)
    return np.where(np.isfinite(t), e, (x**2).sum(axis=1))


def ls_const(d):
    return d[..., 0].sum(axis=0) / d[..., 1].sum(axis=0)


def stat(e):
    e = e / sb.DIM
    return {"mse": float(e.mean()), "se": float(e.std(ddof=1) / math.sqrt(len(e)))}


def pick_scale(pool, k, x, kind, cn):
    """Coarse then fine search on training blocks. Returns the scale and both curves."""

    def curve(xs, scales):
        r = run(pool, k, kind, xs, scales)
        if kind == "rel":
            m = [gain_error(xs, r[:, i], cn, "norm").mean() / sb.DIM for i in range(len(scales))]
        else:
            n2 = (xs**2).sum(axis=1).mean()
            m = [(n2 - r[:, i, 0].mean() ** 2 / max(r[:, i, 1].mean(), 1e-12)) / sb.DIM for i in range(len(scales))]
        return r, [float(v) for v in m]

    grid = COARSE if kind == "rel" else tuple(sb.ALPHA * f for f in COARSE)
    raw, mc = curve(x[:N_COARSE], grid)
    i = int(np.argmin(mc))
    assert 0 < i < len(grid) - 1, f"k={k} {kind}: the optimum sits on the edge of the coarse grid"
    fine = tuple(np.geomspace(grid[i - 1], grid[i + 1], 9))[1:-1]
    _, mf = curve(x[:N_FINE], fine)
    best = float(fine[int(np.argmin(mf))])
    return best, {"coarse": [[float(g), m] for g, m in zip(grid, mc)], "fine": [[float(g), m] for g, m in zip(fine, mf)]}, raw


def measure(pool, k, x_all, a):
    t0 = time.time()
    x = x_all if k == 11 else x_all[: a.blocks]
    tr, te = x[: a.train], x[a.train :]
    cn = sb.fit_gain_centroids(np.linalg.norm(tr, axis=1))
    bits = book_of(k).bits()
    f, curve_a, raw = pick_scale(pool, k, tr, "rel", cn)
    s, curve_b, _ = pick_scale(pool, k, tr, "abs", cn)
    window = FACTORS if k == 11 else tuple(f * v / FACTORS[3] for v in FACTORS)
    tw = run(pool, k, "rel", x, window)
    t = tw.max(axis=1)
    assert np.isfinite(t).all()
    ct = sb.fit_gain_centroids(t[: a.train])
    cdir = t[: a.train].mean()
    d = run(pool, k, "abs", x, (s,))[:, 0]
    c = ls_const(d[: a.train])
    n2 = (te**2).sum(axis=1)
    te_t = t[a.train :]
    err = {
        "a_norm": gain_error(te, te_t, cn, "norm"),
        "a_norm_one_scale": gain_error(te, tw[a.train :, 3], cn, "norm"),
        "a_ls": gain_error(te, te_t, ct, "projection"),
        "b_point": n2 - 2 * c * d[a.train :, 0] + c**2 * d[a.train :, 1],
        "b_dir": n2 - 2 * cdir * te_t + cdir**2,
        "c_floor": n2 - te_t**2,
    }
    res = {
        "k": k, "bits_point": bits, "nominal": 14 + 3 * k, "n_test": len(te), "factor": f, "scale_abs": s,
        "ls_const_over_scale": float(c / s), "window": list(map(float, window)), "centroids_norm": cn.tolist(),
        "centroids_t": ct.tolist(), "const_dir": float(cdir),
        "window_share": (np.bincount(tw.argmax(axis=1), minlength=7) / len(tw)).tolist(),
        # On the first training blocks: the floor with the window, and with every coarse scale added.
        "floor_window_512": stat((x[:N_COARSE] ** 2).sum(1) - t[:N_COARSE] ** 2)["mse"],
        "floor_window_and_coarse_512": stat((x[:N_COARSE] ** 2).sum(1) - np.maximum(t[:N_COARSE], raw.max(1)) ** 2)["mse"],
        "curve_rel": curve_a, "curve_abs": curve_b, "stats": {},
    }
    for name, e in err.items():
        b = bits + (1 if name.startswith("a") else 0)
        d_sh = 2.0 ** (-2 * b / sb.DIM)
        st = stat(e)
        res["stats"][name] = {**st, "bits": b, "shannon": d_sh, "db_above": 10 * math.log10(st["mse"] / d_sh)}
    res["wall_s"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=12000, help="blocks for k < 11, training included")
    ap.add_argument("--gate-blocks", type=int, default=20000, help="blocks for k = 11, as x0_calibrate.py")
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ks", type=lambda v: tuple(map(int, v.split(","))), default=KS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clock = sb.Clock()
    os.makedirs(a.out, exist_ok=True)
    print(sb.run_header("tetra_k_gauss", a.seed, a.workers), flush=True)
    assert member(11) == sb.tetra_sections(), "k = 11 is not the served codebook"
    x = np.random.default_rng(a.seed).standard_normal((a.gate_blocks, sb.DIM))
    with Pool(a.workers, initializer=_init) as pool:
        for k in a.ks:
            r = measure(pool, k, x, a)
            with open(os.path.join(a.out, f"k{k:02d}.json"), "w") as fh:
                json.dump(r, fh, indent=1)
            s = r["stats"]
            print(f"k={k:<2} bits={r['bits_point']:.4f} f*={r['factor']:.3f} s*={r['scale_abs']:.3f} " + " ".join(
                f"{n}={v['mse']:.5f}({v['se']:.5f},{v['db_above']:+.2f}dB)" for n, v in s.items()) + f" wall={r['wall_s']:.0f}", flush=True)
            if k == 11:
                g = s["a_norm"]
                ok = abs(g["mse"] - TARGET) <= 2 * g["se"]
                print(f"gate k=11: {g['mse']:.6f} se {g['se']:.6f} target {TARGET} diff {g['mse'] - TARGET:+.6f} "
                      f"({(g['mse'] - TARGET) / g['se']:+.2f} se) {'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    sys.exit("the bench does not reproduce Tetra; nothing else is read")
    print(clock.line())


if __name__ == "__main__":
    main()
