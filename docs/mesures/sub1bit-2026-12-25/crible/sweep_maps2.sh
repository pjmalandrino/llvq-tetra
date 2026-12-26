#!/bin/bash
# The untrained map of the 0.6B at other rates, coded only, on the Mac GPU (1.0 exists: carto/Qwen3-0.6B-Base@da87bfb6).
R=$HOME/llvq-sub1bit-runs; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit || exit 1
for b in "$@"; do
  echo "$(date '+%F %T') START crible map bpw $b (gpu)" >> $R/lanes.log
  $PY carto.py --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --out $R/crible \
    --device mps --threads 6 --candidates product,neurons --no-float --bpw $b --tag q06-bpw$b > $R/crible/map-bpw$b.log 2>&1
  echo "$(date '+%F %T') END rc=$? crible map bpw $b" >> $R/lanes.log
done
