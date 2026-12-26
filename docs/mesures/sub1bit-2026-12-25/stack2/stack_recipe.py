#!/usr/bin/env python3
"""recipe.py with the attention ranks given by hand: --ranks q,k,v,o (multiples of 24), and optionally --mlp-arm of recipe_floor.py.
recipe.py sizes the ranks from --bpw alone and has no option for them; this wrapper replaces that one function in memory.
The MLP still takes all that is left of --bpw, so the total does not move. The repository files are only imported."""
import argparse, os, sys
sys.dont_write_bytecode = True
p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
p.add_argument("--ranks", required=True); p.add_argument("--mlp-arm")
own, rest = p.parse_known_args()
os.environ["HF_HUB_OFFLINE"] = "1"
q = argparse.ArgumentParser(add_help=False); q.add_argument("--threads", type=int, default=4)
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = str(q.parse_known_args(rest)[0].threads)
sys.path.insert(0, "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
import recipe_floor as rf
recipe = rf.recipe
R = dict(zip("qkvo", map(int, own.ranks.split(","))))
assert len(R) == 4 and all(r % 24 == 0 and r > 0 for r in R.values()), R
recipe.attention_ranks = lambda shapes, own: dict(R)
OWN, REST = recipe.parse_own(rest)
if own.mlp_arm: rf.use_arm(own.mlp_arm, OWN)
recipe.main(OWN, REST)
