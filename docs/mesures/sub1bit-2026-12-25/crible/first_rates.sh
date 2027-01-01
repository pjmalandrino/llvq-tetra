#!/bin/bash
# Blocks 0 to 2 of the 0.6B at each rate with the first position restored (what the stored first-token state does), GPU.
R=$HOME/llvq-sub1bit-runs; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit || exit 1
for b in "$@"; do
  echo "$(date '+%F %T') START crible first3 bpw $b (gpu)" >> $R/lanes.log
  $PY carto.py --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --out $R/crible \
    --device mps --threads 6 --candidates product,neurons --no-float --blocks 0-2 --restore-first --bpw $b --tag q06-bpw$b > $R/crible/first-bpw$b.log 2>&1
  echo "$(date '+%F %T') END rc=$? crible first3 bpw $b" >> $R/lanes.log
done
