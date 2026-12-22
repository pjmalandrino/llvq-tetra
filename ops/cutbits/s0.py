"""Stage 0 of the cut-bits test: Tetra against the cut-bits codes on a set of blocks, paired, at 47 bits.

    python ops/cutbits/s0.py gauss <seed> <n> <out.csv>
    python ops/cutbits/s0.py real <blocks.f64> <rowscale.f64> <meta.csv> <out.csv>

`gauss` draws n N(0,1) blocks from `seed` and fits the two gain centroids on 20,000 other draws (seed + 1000):
the protocol that gave the Gaussian figures, rerun as control C1 of the prereg. `real` reads the dump of
`llvq-llm/examples/f1recdump.rs` (compensated rotated blocks and the row scale announced for each), divides
each block by its row scale, fits the centroids on the norms of those same blocks, and weights each block's
error by its row scale squared, so the error is in weight units (primary) and also reported unweighted.

Every set of `configs.json` is read at the two budgets whose bits bracket 47 and interpolated linearly in dB
to 47 bits, as are `joint(21)` and `joint(22)`. The dB are paired against Tetra (`sectionbench.tetra_sections`)
on the same blocks; se is the delta-method standard error of the paired dB.
"""

import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import FAC, N, build, joint, sb, scaled, tables  # noqa: E402

CF = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs.json")))
PRIMARY = {"S2c10": ([6, 10], 10), "S4c14": ([3, 7, 9, 14], 14)}


def sets():
    out = [("joint", joint(21)), ("joint", joint(22))]
    for e, cap, b1, b2 in CF:
        out += [(f"S{len(e)}c{cap}:" + "-".join(map(str, e)), build(tuple(e), cap, b)) for b in (b1, b2)]
    return out


TET = None


def work(x):
    global TET
    if TET is None:
        TET = sb.Codebook(sb.tetra_sections())
    z, s = scaled(x, FAC)
    T = tables(z)
    return np.stack([TET.encode(x, FAC, chunk=len(x)).max(1)] + [S.eval(T, z, s) for _, S in sets()])


def run(x, c, w, groups):
    with Pool(4) as p:
        t = np.concatenate(p.map(work, np.array_split(x, max(1, len(x) // 50)), chunksize=1), 1)
    E = [sb.block_sq_error(x, ti, c, "norm") / 24 for ti in t]
    rows = []
    for label, mask in groups:
        for weighted in (True, False):
            ww = w[mask] if weighted else np.ones(mask.sum())
            e0 = E[0][mask] * ww
            rows.append(dict(group=label, weighted=int(weighted), arm="tetra", bits1=47.0, bits2=47.0,
                             db1=0.0, db2=0.0, db47=0.0, se=0.0, top=-1, rows=4096,
                             mse=float(e0.mean() / ww.mean())))
            ss = sets()
            for k in range(0, len(ss), 2):
                (n, S1), (_, S2) = ss[k], ss[k + 1]
                b1, b2 = S1.bits(), S2.bits()
                d, se = [], []
                for e in (E[1 + k][mask] * ww, E[2 + k][mask] * ww):
                    d.append(10 * math.log10(e.mean() / e0.mean()))
                    se.append(4.343 * (e / e.mean() - e0 / e0.mean()).std() / math.sqrt(mask.sum()))
                f = (47 - b1) / (b2 - b1)
                top = max(S1.top(), S2.top())
                rows.append(dict(group=label, weighted=int(weighted), arm=n, bits1=b1, bits2=b2, db1=d[0],
                                 db2=d[1], db47=d[0] + f * (d[1] - d[0]), se=max(se), top=top,
                                 rows=int(np.cumsum(N)[top]), mse=float("nan")))
    return rows


def main():
    t0 = time.time()
    mode = sys.argv[1]
    if mode == "gauss":
        seed, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        x = np.random.default_rng(seed).standard_normal((n, 24))
        c = sb.fit_gain_centroids(np.linalg.norm(np.random.default_rng(seed + 1000).standard_normal((20000, 24)),
                                                 axis=1))
        w = np.ones(n)
        groups = [("all", np.ones(n, bool))]
        stats = {}
    else:
        xb, rb, mb, out = sys.argv[2:6]
        raw = np.fromfile(xb, dtype="<f8").reshape(-1, 24)
        rsc = np.fromfile(rb, dtype="<f8")
        meta = list(csv.DictReader(open(mb)))
        assert len(raw) == len(rsc) == len(meta)
        keep = rsc > 0
        x = raw[keep] / rsc[keep, None] * math.sqrt(24)
        w = (rsc[keep] / math.sqrt(24)) ** 2
        mats = np.array([m["matrix"] for m, k in zip(meta, keep) if k])
        c = sb.fit_gain_centroids(np.linalg.norm(x, axis=1))
        groups = [("all", np.ones(len(x), bool))] + [(m, mats == m) for m in sorted(set(mats))]
        nrm = np.linalg.norm(x, axis=1)
        v = x.ravel()
        stats = dict(n=int(len(x)), dropped_zero_scale=int((~keep).sum()),
                     norm_cv=float(nrm.std() / nrm.mean()),
                     norm_quartiles_over_sqrt24=[float(q) for q in np.quantile(nrm / math.sqrt(24), [.25, .5, .75])],
                     coord_kurtosis=float(((v - v.mean()) ** 4).mean() / v.var() ** 2),
                     centroids=[float(q) for q in c])
    rows = run(x, c, w, groups)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps(dict(mode=mode, stats=stats, wall_s=round(time.time() - t0, 1))))
    for r in rows:
        if r["group"] == "all" and r["weighted"] == 1 and (r["arm"] in ("tetra", "joint") or
                                                            r["arm"].split(":")[0] in PRIMARY):
            print(f"{r['arm']:22s} bits {r['bits1']:.3f}/{r['bits2']:.3f} dB at 47 {r['db47']:+.3f} "
                  f"se {r['se']:.3f} rows {r['rows']} mse {r['mse']:.5f}")


if __name__ == "__main__":
    main()
