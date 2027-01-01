#!/bin/bash
while kill -0 $1 2>/dev/null; do sleep 20; done
. $HOME/llvq-sub1bit-runs/stack2/lib.sh
grep -q "GATE FAILED" $S/q1.out && exit 9
[ -e $S/GATE_b0.5_g512/result.json ] || exit 9
block B15 1.0 $S/stack_recipe.py --ranks 384,312,312,384 && glob B15_g512 $S/B15/recon
block REF_b1.0 1.0 $W/ops/sub1bit/recipe.py && $PY $S/scale_down.py $S/REF_b1.0 $S/D10 1.10 && glob D10_g512 $S/D10/recon
block B30 1.0 $S/stack_recipe.py --ranks 432,360,360,432 && glob B30_g512 $S/B30/recon
