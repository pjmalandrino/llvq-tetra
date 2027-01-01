#!/usr/bin/env python3
"""LINES-GEOMETRY (wgptq/): recipe_any.py blocks with one more option, --geom ID|ROT|SIG|OFF.

    recipe_geom.py --geom ARM <every argument of `recipe_any.py blocks`>

After every call of the coder (sandbox.Stage.matquant, as in recipe_twin.py) the output becomes W + s e T, with
e = W_hat - W and T a map of the INPUT directions of that call:
  ID   T = identity.
  ROT  T = Q, a dense random orthogonal matrix, one per input size, the same in every block (seed below).
  SIG  T = projector on the top eigenvectors of H, the fewest whose eigenvalues reach half of its trace.
  OFF  T = identity minus that projector.
s is one number a call, chosen so that tr(e' H e'^T) = tr(e H e^T), H being the matrix the coder was handed at that
call, undamped. Zero columns added by sandbox.pad_input are not inputs: they stay out of T, of H and of s.
--scope all (default, the frozen text) transforms every call; --scope mlp only gate, up and down, the matrices coded in one
call, q, k, v, o then keeping the true coder.
Switched on in Recipe._settle: the rule that finds S keeps the true coder. One line a call goes to <out>/geom.jsonl.
"""
import argparse
import json
import os
import sys
from pathlib import Path

CODE = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)      # as recipe_any.py: thread counts come before numpy and torch
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args()[0].threads)

sys.path.insert(0, str(CODE))
import recipe_any  # noqa: E402  (imports recipe, which imports sandbox before numpy)
import numpy as np  # noqa: E402

recipe, sb = recipe_any.recipe, recipe_any.sb
ARMS = ("ID", "ROT", "SIG", "OFF")
SEED, HALF = ("geometry", "rot", 0), 0.5
STATE = {"arm": None, "scope": "all", "calls": 0, "log": None}
_Q, _TOP = {}, {"H": None}


def real_inputs(W, H):
    """Number of columns that are inputs: the trailing columns pad_input adds are zero in W and coupled to nothing in H."""
    m = W.shape[1]
    while m > 1 and H[m - 1, m - 1] < 1e-6 * H[0:m, 0:m].trace() / m and not W[:, m - 1].any() and not H[m - 1, : m - 1].any():
        m -= 1
    return m


def rotation(m):
    if m not in _Q:
        _Q[m] = sb.fd.random_orthogonal(m, sb.fd.rng_for(*SEED, m))
    return _Q[m]


def top(H):
    """(U, k, share): orthonormal top eigenvectors of H holding at least HALF of its trace, the fewest that do."""
    if _TOP["H"] is None or not np.array_equal(_TOP["H"], H):      # gate and up, and the doses, share one H
        ev, U = np.linalg.eigh(H)
        ev, U = ev[::-1], U[:, ::-1]
        c = np.cumsum(ev) / np.trace(H)
        k = int(np.searchsorted(c, HALF)) + 1
        _TOP.update(H=H.copy(), got=(U[:, :k].copy(), k, float(c[k - 1])))
    return _TOP["got"]


def energy(e, H):
    return float(np.sum((e @ H) * e))


def transform(arm, e, H):
    """(e', numbers for the log). e and H on real inputs only, float64."""
    info = {}
    if arm == "ID":
        t = e
    elif arm == "ROT":
        t = e @ rotation(len(H))
    else:
        U, k, share = top(H)
        info = {"k": k, "share": share}
        t = (e @ U) @ U.T
        if arm == "OFF":
            t = e - t
    a, b = energy(e, H), energy(t, H)
    if not (b > 0 and np.isfinite(b)):
        raise SystemExit(f"geometry {arm}: the transformed error has no distortion ({b}), it cannot be rescaled")
    s = float(np.sqrt(a / b))
    out = s * t
    lam = 0.01 * np.trace(H) / len(H)
    fro = lambda x: float(np.sum(x * x))
    info |= {"m": len(H), "s": s, "dist": a, "dist_new": energy(out, H), "fro2_ratio": fro(out) / fro(e),
             "damped_ratio": (energy(out, H) + lam * fro(out)) / (a + lam * fro(e))}
    return out, info


def install(arm):
    plain = sb.Stage.matquant

    def matquant(stage, code, pairs):
        out = {}
        for n, (What, side) in plain(stage, code, pairs).items():
            if STATE["scope"] == "mlp" and n.split(".")[1] not in ("gate", "up", "down"):
                out[n] = (What, side)
                continue
            W, H = (np.asarray(x, dtype=np.float64) for x in pairs[n])
            Wh = np.asarray(What, dtype=np.float64)
            assert W.shape == Wh.shape, (n, W.shape, Wh.shape)
            m = real_inputs(W, H)
            e, info = transform(arm, Wh[:, :m] - W[:, :m], H[:m, :m])
            new = Wh.copy()
            new[:, :m] = W[:, :m] + e
            out[n] = (new.astype(np.float32), side)
            STATE["calls"] += 1
            if STATE["log"]:
                with open(STATE["log"], "a") as f:
                    f.write(json.dumps({"name": n, **info}) + "\n")
        return out
    sb.Stage.matquant = matquant


_settle = recipe.Recipe._settle


def settle(self):
    _settle(self)
    STATE["log"] = str(Path(self.out) / "geom.jsonl")
    install(STATE["arm"])
    self.log(f"geometry: every coder call returns W + s e T, arm {STATE['arm']}, scope {STATE['scope']}, from here on")


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--geom", choices=ARMS, required=True)
    p.add_argument("--scope", choices=("all", "mlp"), default="all")
    own, rest = p.parse_known_args(sys.argv[1:])
    STATE["arm"], STATE["scope"] = own.geom, own.scope
    recipe.Recipe._settle = settle
    recipe_any.main(["blocks", *rest])
    print(f"geometry: {STATE['calls']} coder outputs, arm {STATE['arm']}", flush=True)
