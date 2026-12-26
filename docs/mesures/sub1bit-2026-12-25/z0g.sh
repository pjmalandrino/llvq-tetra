#!/bin/bash
# z0g.sh <model> <revision> <bpw>: zero gradient steps in the block stage, then the global stage alone, on the Mac GPU.
# The block stage's reconstruction is kept only for the global stage and removed after it. Validation only.
u="usage: z0g.sh <model> <revision> <bpw>"; MODEL=${1:?$u}; REV=${2:?$u}; b=${3:?$u}
case $MODEL in Qwen/Qwen3-0.6B-Base) short=Q06 ;; Qwen/Qwen3-1.7B-Base) short=Q17 ;; HuggingFaceTB/SmolLM2-360M) short=SM ;; unsloth/Llama-3.2-1B) short=LL1 ;; *) short=${MODEL##*/} ;; esac
R=$HOME/llvq-sub1bit-runs; n=Z0G_${short}_b$b
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
for d in $n ${n}_g512; do [ -e "$R/$d" ] && { echo "$R/$d exists"; exit 4; }; done
cd $W || exit 5
C="--model $MODEL --revision $REV --device mps --cache $R/cache --threads 4 --seed 0"
echo "$(date '+%F %T') START $n (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py blocks $C --out $R/$n --bpw $b --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 0 --steps 0 > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log; [ $rc = 0 ] || exit $rc
echo "$(date '+%F %T') START ${n}_g512 (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py global $C --out $R/${n}_g512 --eval-windows 20 --eval-split validation \
  --windows 512 --holdout 16 --steps 512 --log-every 64 --recon $R/$n/recon > $R/${n}_g512.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc ${n}_g512" >> $R/lanes.log
[ $rc = 0 ] && rm -rf "$R/$n/recon"          # scratch of this run only
grep -h "perplexity" $R/${n}_g512.log | tail -1 | cut -c1-130; exit $rc
