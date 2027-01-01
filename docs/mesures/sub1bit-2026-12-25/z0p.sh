#!/bin/bash
# z0p.sh: the Qwen3-0.6B at 1.0 b/w with PRODUCTS in the MLP too (as the SK runs), zero gradient steps, Mac GPU, validation.
R=$HOME/llvq-sub1bit-runs; n=Z0P_Q06_b1.0
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
[ -e "$R/$n" ] && { echo "$R/$n exists"; exit 4; }
cd $W || exit 5
echo "$(date '+%F %T') START $n (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py blocks --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd \
  --device mps --cache $R/cache --threads 4 --out $R/$n --seed 0 --no-neurons --bpw-legacy 1.0 --product-word 44 \
  --metric --ls-down --dose --fp-ppl --eval-windows 20 --eval-split validation --loss-windows 2 \
  --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --calib 64 --holdout 4 --steps0 0 --steps 0 > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log
grep -h "perplexity" $R/$n.log | tail -1 | cut -c1-120; exit $rc
