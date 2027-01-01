#!/usr/bin/env python3
"""K0 (design2/R/KILLS.md): recipe_any.py blocks with one more option, --twin F.

    recipe_twin.py --twin F <every argument of `recipe_any.py blocks`>

After every call of the coder (sandbox.Stage.matquant, the one place where products, neurons and dense matrices are
coded), the reconstruction becomes  W + F (W_hat - W),  W being the matrix the coder was handed (after deletion, the
refit of down, the dose and the metric's change of basis: whatever the method gave it). F = 0 is the float twin, F = 1
the recipe. The option is switched on in Recipe._settle, which runs once S is known: the rule that finds S (sink.py,
recipe.Recipe.rule) codes k and v with the true coder in every arm, so S and the bit account do not move.
The arithmetic is done in float64 and cast back to float32 with no shortcut for F = 1, so the F = 1 arm exercises it.
Nothing in the git worktree is edited: this file wraps recipe_any.py from outside.
"""
import argparse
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
TWIN = {"f": None, "calls": 0}


def install(f):
    plain = sb.Stage.matquant

    def matquant(stage, arm, pairs):
        got = plain(stage, arm, pairs)
        out = {}
        for n, (What, side) in got.items():
            W = np.asarray(pairs[n][0], dtype=np.float64)
            Wh = np.asarray(What, dtype=np.float64)
            assert W.shape == Wh.shape, (n, W.shape, Wh.shape)
            out[n] = ((W + f * (Wh - W)).astype(np.float32), side)
            TWIN["calls"] += 1
        return out
    sb.Stage.matquant = matquant


_settle = recipe.Recipe._settle


def settle(self):
    _settle(self)
    if TWIN["f"] is not None and not getattr(sb.Stage.matquant, "twin", False):
        install(TWIN["f"])
        sb.Stage.matquant.twin = True
        self.log(f"twin: every coder call returns W + {TWIN['f']} (W_hat - W), from here on")


recipe.Recipe._settle = settle

if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--twin", type=float, required=True)
    own, rest = p.parse_known_args(sys.argv[1:])
    TWIN["f"] = own.twin
    recipe_any.main(["blocks", *rest])
    print(f"twin: {TWIN['calls']} coder outputs scaled by f = {TWIN['f']}", flush=True)
