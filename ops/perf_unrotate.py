"""Time `llvq_tetra.dequant.unrotate_rows` on a 2560 x 9728 float64 matrix (scorecard item U1).

    cd llvq-tetra && uv run --group dev python ../ops/perf_unrotate.py [--rounds 5] [--dequant PATH]

The inputs are the 2026-11-28 scorecard's (`card/u1_driver.py`): the same seed, the same draws in the same order,
and the same digest, the first 32 hex digits of the sha256 of the output's bytes, so a digest printed here can be
compared with the card's. The digest is checked at every round; a digest that moves fails the run.

It loads `dequant.py` from this checkout by its path rather than importing the package: the timing is then that of
the file in the tree (a regression check wants exactly that, not an installed wheel), it needs numpy alone, and it
never imports torch. `--dequant` times another copy of the file, a baseline checkout for instance. Nothing here
ships in the wheel.

Output: the 1-minute load before and after, one ROUND line per round and one RESULT line of `key value` pairs, with
the median and the range formed over the rounds. Every number is measured, on whatever machine ran it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

D_OUT, N = 2560, 9728
SEED = 20261128
MIN_ROUNDS = 5


def load() -> str:
    try:
        return ",".join(f"{x:.2f}" for x in os.getloadavg())
    except OSError:
        return "unavailable"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=MIN_ROUNDS)
    default = Path(__file__).resolve().parent.parent / "llvq-tetra" / "llvq_tetra" / "dequant.py"
    ap.add_argument("--dequant", type=Path, default=default, help="the dequant.py to time (default: this checkout's)")
    a = ap.parse_args()
    if a.rounds < MIN_ROUNDS:
        ap.error(f"--rounds {a.rounds}: at least {MIN_ROUNDS}, for a median and a range that mean something")

    spec = importlib.util.spec_from_file_location("dequant", a.dequant)
    if spec is None or spec.loader is None:
        ap.error(f"{a.dequant}: not a Python file")
    dq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dq)

    # The card's draws, in its order: the matrix, the signs, then the mix.
    m = N & (-N)
    k = N // m
    rng = np.random.default_rng(SEED)
    w0 = rng.standard_normal((D_OUT, N))
    signs = np.where(rng.random(N) < 0.5, -1.0, 1.0)
    small = rng.standard_normal((k, k))

    print(f"perf_unrotate: unrotate_rows of {a.dequant}, {D_OUT} x {N} float64, numpy {np.__version__}, {a.rounds} rounds")
    before = load()
    print(f"load_before {before}", flush=True)
    secs, digests = [], []
    for r in range(a.rounds):
        w = w0.copy()
        t = time.perf_counter()
        out = dq.unrotate_rows(w, signs, small)
        s = time.perf_counter() - t
        d = hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()[:32]
        print(f"ROUND unrotate round {r} s {s:.6f} digest {d}", flush=True)
        secs.append(s)
        if d not in digests:
            digests.append(d)
    after = load()
    print(f"load_after {after}")
    med = statistics.median(secs)
    lo, hi = min(secs), max(secs)
    stable = len(digests) == 1
    print(
        f"RESULT unrotate d_out {D_OUT} n {N} rounds {a.rounds} unit s median {med:.6f} min {lo:.6f} max {hi:.6f} "
        f"range {hi - lo:.6f} digest {','.join(digests)} digest_stable {str(stable).lower()} numpy {np.__version__} "
        f"label measured load_before {before} load_after {after}"
    )
    if not stable:
        print(f"perf_unrotate: the digest moved between rounds: {' '.join(digests)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
