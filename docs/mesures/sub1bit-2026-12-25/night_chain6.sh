#!/bin/bash
# night_chain6.sh <pid to wait for> <sha of the prediction>: the 0.6B block stage at 0.5 b/w again, model kept, then the L/N split before and after the global stage.
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd; n=CRK_b0.5_s0
[ "$(shasum -a 256 $R/crible/PREDICTION-global-split-q06-b0.5.md | cut -d' ' -f1)" = "$2" ] || { echo "prediction file changed"; exit 9; }
[ -e $R/$n ] && { echo "$R/$n exists"; exit 4; }
[ -d $R/CR_b0.5_s0_g512/recon ] || { echo "no model after the stage"; exit 6; }
while kill -0 $1 2>/dev/null; do sleep 30; done
cd $W || exit 5
echo "$(date '+%F %T') START $n (gpu)" >> $R/lanes.log
nice -n 15 $PY $W/ops/sub1bit/recipe.py --device mps --cache $R/cache --threads 4 --out $R/$n --model $MODEL --seed 0 \
  --revision $REV --bpw 0.5 --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 8 --steps 12 > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log; [ $rc = 0 ] || exit $rc
grep -h "perplexity" $R/$n.log | tail -1 | cut -c1-140
cd $R/theory5 && nice -n 10 $PY recon.py q B05=$R/$n/recon G05=$R/CR_b0.5_s0_g512/recon > recon_q05.log 2>&1 && nice -n 10 $PY boot.py q B05 G05 > boot_q05.log 2>&1
echo "split rc=$?"; tail -4 boot_q05.log | cut -c1-260
