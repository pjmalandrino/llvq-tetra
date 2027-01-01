#!/bin/bash
# Blocks 0 to 2 of both models, coded only, on CPU: the map's cells as they are, then with the first position restored.
R=$HOME/llvq-sub1bit-runs; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit || exit 1
for m in "Qwen/Qwen3-0.6B-Base da87bfb608c14b7cf20ba1ce41287e8de496c0cd q06" "Qwen/Qwen3-1.7B-Base ea980cb0a6c2ae4b936e82123acc929f1cec04c1 q17"; do
  set -- $m
  for f in "" "--restore-first"; do
    echo "$(date '+%F %T') START first3 $3 $f (cpu)" >> $R/lanes.log
    nice -n 10 $PY carto.py --model $1 --revision $2 --out $R/carto --device cpu --threads 6 --blocks 0-2 --no-float --tag first3-$3 $f >> $R/carto/first3-$3.log 2>&1
    echo "$(date '+%F %T') END rc=$? first3 $3 $f" >> $R/lanes.log
  done
done
