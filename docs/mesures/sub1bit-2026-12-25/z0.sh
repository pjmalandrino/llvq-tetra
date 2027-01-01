#!/bin/bash
# z0.sh <model> <revision> <bpw>: the whole model compressed with the recipe's closed forms and ZERO training steps, no
# global stage, on the Mac GPU. Reads validation perplexity only. Same options as rcurve_any.sh but --steps0 0 --steps 0.
u="usage: z0.sh <model> <revision> <bpw>"; MODEL=${1:?$u}; REV=${2:?$u}; b=${3:?$u}
case $MODEL in Qwen/Qwen3-0.6B-Base) short=Q06 ;; HuggingFaceTB/SmolLM2-360M) short=SM ;; *) short=${MODEL##*/} ;; esac
R=$HOME/llvq-sub1bit-runs; n=Z0_${short}_b$b
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
[ -e "$R/$n" ] && { echo "$R/$n exists"; exit 4; }
cd $W || exit 5
echo "$(date '+%F %T') START $n (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py blocks --model $MODEL --revision $REV --device mps --cache $R/cache --threads 4 --out $R/$n --seed 0 \
  --bpw $b --product-word 48 --metric --ls-down --dose --fp-ppl --eval-windows 20 --eval-split validation --loss-windows 2 \
  --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --calib 64 --holdout 4 --steps0 0 --steps 0 > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log
grep -h "perplexity" $R/$n.log | tail -1 | cut -c1-120; exit $rc
