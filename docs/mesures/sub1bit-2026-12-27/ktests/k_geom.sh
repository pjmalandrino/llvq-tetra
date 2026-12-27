#!/bin/bash
# k_geom.sh <ID|ROT|SIG|OFF> [all|mlp]: k0.sh with the geometry option (ktests/recipe_geom.py) in place of --twin. Same options, budget,
# seed and windows. Validation only. Unlike k0.sh the block-stage recon is KEPT: line G4 reads it. Refuses to run before GPU-FREE exists.
u="usage: k_geom.sh <ID|ROT|SIG|OFF>"; arm=${1:?$u}; scope=${2:-all}
MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd; b=1.0
R=$HOME/llvq-sub1bit-runs; n=GEO${arm}_Q06_b$b; [ $scope = all ] || n=GEO${arm}${scope}_Q06_b$b
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
[ -e "$R/threshold/GPU-FREE" ] || { echo "GPU not free"; exit 3; }
for d in $n ${n}_g512; do [ -e "$R/$d" ] && { echo "$R/$d exists"; exit 4; }; done
cd $W || exit 5
C="--model $MODEL --revision $REV --device mps --cache $R/cache --threads 4 --seed 0"
echo "$(date '+%F %T') START $n (mps)" >> $R/lanes.log
nice -n 15 $PY $R/ktests/recipe_geom.py --geom $arm --scope $scope $C --out $R/$n --bpw $b --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 0 --steps 0 > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log; [ $rc = 0 ] || exit $rc
echo "$(date '+%F %T') START ${n}_g512 (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py global $C --out $R/${n}_g512 --eval-windows 20 --eval-split validation \
  --windows 512 --holdout 16 --steps 512 --log-every 64 --recon $R/$n/recon > $R/${n}_g512.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc ${n}_g512" >> $R/lanes.log
grep -h "perplexity" $R/${n}_g512.log | tail -1 | cut -c1-130; exit $rc
