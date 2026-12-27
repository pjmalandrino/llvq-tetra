#!/usr/bin/env python3
"""LINES-STACK-DAMP, part B: recipe_any.py blocks with the coder's damping set to --damp L (default of the recipe: .01).

    recipe_damp.py --damp L <every argument of `recipe_any.py blocks`>

Where the damping lives (read in the code, 2026-12-27):
  * The coder is the Rust binary `matquant`. It damps the H it is handed by `damping * mean(diag H)` on the diagonal
    (llvq-quant/src/linalg.rs `damped`), with damping = 1e-2 fixed in Settings::sealed_recipe (llvq-llm/src/extq.rs);
    the binary reads no option or variable for it. THIS is the damping set here.
  * factor_duel.DAMP = .01 is a separate Python constant. In this recipe it enters GroupCtx.Hd, used (a) to solve the
    second factor of q, k, v, o against the coded first (sandbox.c_lr_mq) and (b) for down's compensation of the
    deleted neurons (neurons.py, K = Hd_II^-1 Hd_IJ). Both are solves, not the coder's metric. It is NOT changed.
  * channels.py and carto.py also read DAMP; neither is in this recipe.
How: each coder call (sandbox.Stage.matquant, every matrix) is handed H + delta I on its real inputs, with
    delta = (L - .01) * mu / (1 + .01 m / n),
mu the mean diagonal of the H it was handed (padding included, n columns, m real). The binary then adds .01 times the
new mean diagonal, so each real input gets exactly L * mu in all, as if its own damping were L. At L = .01, delta is 0
and the matrix is not touched (the call is the plain one). The H the rest of the recipe uses (row refit, E_fit, dose)
is not changed. Switched on in Recipe._settle, as in recipe_twin.py: the rule that finds S keeps the plain coder.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args()[0].threads)

sys.path.insert(0, str(HERE))
import recipe_geom as g1  # noqa: E402  (imports recipe_any, then recipe, then sandbox before numpy)
import numpy as np  # noqa: E402

recipe, sb = g1.recipe, g1.sb
BUILT_IN = 0.01
STATE = {"damp": None, "calls": 0}


def shifted(w, h, damp):
    """h + delta I on the real inputs of this call."""
    m, n = g1.real_inputs(np.asarray(w), np.asarray(h)), h.shape[0]
    mu = float(np.mean(np.diag(h)))
    delta = (damp - BUILT_IN) * mu / (1 + BUILT_IN * m / n)
    out = np.array(h, dtype=np.float64)
    out[np.arange(m), np.arange(m)] += delta
    return out


def install(damp):
    plain = sb.Stage.matquant

    def matquant(stage, code, pairs):
        STATE["calls"] += len(pairs)
        if damp == BUILT_IN:
            return plain(stage, code, pairs)
        return plain(stage, code, {n: (w, shifted(w, h, damp)) for n, (w, h) in pairs.items()})
    sb.Stage.matquant = matquant


_settle = recipe.Recipe._settle


def settle(self):
    _settle(self)
    install(STATE["damp"])
    self.log(f"damping: every coder call damped by {STATE['damp']} of the mean diagonal, from here on")


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--damp", type=float, required=True)
    own, rest = p.parse_known_args(sys.argv[1:])
    if not own.damp >= BUILT_IN:
        raise SystemExit("--damp below the built-in .01 cannot be set from outside the coder")
    STATE["damp"] = own.damp
    recipe.Recipe._settle = settle
    g1.recipe_any.main(["blocks", *rest])
    print(f"damping: {STATE['calls']} coder calls at {STATE['damp']}", flush=True)
