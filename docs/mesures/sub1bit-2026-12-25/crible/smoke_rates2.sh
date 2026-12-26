#!/bin/bash
R=$HOME/llvq-sub1bit-runs; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit || exit 1
for b in 1.5 2.0; do
  nice -n 10 $PY carto.py --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --out $R/crible \
    --device cpu --threads 3 --blocks 9 --candidates product,neurons --no-float --calib 8 --kl-windows 4 --bpw $b --tag smoke-bpw$b \
    > $R/crible/smoke-bpw$b.log 2>&1; echo "bpw $b rc=$?"
  grep -h " KL \|moments\|Error\|error\|assert" $R/crible/smoke-bpw$b.log | cut -c1-200
done
