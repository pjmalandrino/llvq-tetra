#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/design2/A/work
for L in 3 14 26; do
  nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python gap_attn.py $L 400 > gap_attn$L.log 2>&1
  echo "attn $L rc=$?" >> attn_chain.done
done
