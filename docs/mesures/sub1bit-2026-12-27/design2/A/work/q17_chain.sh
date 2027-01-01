#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/design2/A/work
P=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
MODEL=q17 nice -n 10 $P gap_mlp.py 20 neurons,orac,mix 300 > q17_mlp20.log 2>&1; echo "q17 mlp20 rc=$?" >> q17.done
MODEL=q17 LR=2e-6 nice -n 10 $P gap_attn3.py 20 1 > q17_attn20.log 2>&1; echo "q17 attn20 rc=$?" >> q17.done
