#!/bin/bash
# z0gp.sh <model> <revision> <short>: products in the MLP too, present accounting, zero gradient steps, then the global stage. Mac GPU, validation.
u="usage: z0gp.sh <model> <revision> <short>"; MODEL=${1:?$u}; REV=${2:?$u}; short=${3:?$u}
R=$HOME/llvq-sub1bit-runs; n=Z0GP_${short}_b1.0
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
for d in $n ${n}_g512; do [ -e "$R/$d" ] && { echo "$R/$d exists"; exit 4; }; done
[ "$(shasum -a 256 $R/crible/PREDICTION-second-container.md | cut -d' ' -f1)" = "$(cut -d' ' -f1 $R/crible/PREDICTION-second-container.sha256)" ] || { echo "prediction file changed"; exit 9; }
cd $W || exit 5
C="--model $MODEL --revision $REV --device mps --cache $R/cache --threads 4 --seed 0"
echo "$(date '+%F %T') START $n (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py blocks $C --out $R/$n --no-neurons --bpw 1.0 --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 0 --steps 0 > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log; [ $rc = 0 ] || exit $rc
echo "$(date '+%F %T') START ${n}_g512 (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py global $C --out $R/${n}_g512 --eval-windows 20 --eval-split validation \
  --windows 512 --holdout 16 --steps 512 --log-every 64 --recon $R/$n/recon > $R/${n}_g512.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc ${n}_g512" >> $R/lanes.log
[ $rc = 0 ] && rm -rf "$R/$n/recon"          # scratch of this run only
grep -h "perplexity" $R/${n}_g512.log | tail -1 | cut -c1-130; exit $rc
