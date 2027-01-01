#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/design2/A/work
P=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
for L in 14 26; do
  LR=2e-6 nice -n 10 $P gap_attn2.py $L 600 > gap_attn$L.log 2>&1; echo "attn $L rc=$?" >> chain2.done
done
nice -n 10 $P prodmetric.py 3 20 26 > prodmetric.log 2>&1; echo "prodmetric rc=$?" >> chain2.done
LR=2e-6 TAG=b nice -n 10 $P gap_attn2.py 3 600 > gap_attn3b.log 2>&1; echo "attn 3b rc=$?" >> chain2.done
