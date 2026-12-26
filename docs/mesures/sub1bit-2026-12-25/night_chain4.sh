#!/bin/bash
# night_chain4.sh <pid to wait on>: the 1.7B's global stage again, model saved, then the split of its gain (theory5's scripts, new logs).
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; n=Z0G_Q17_b1.0_g512k
while kill -0 $1 2>/dev/null; do sleep 30; done
[ -e $R/$n ] && { echo "$R/$n exists"; exit 4; }
cd $W || exit 5
echo "$(date '+%F %T') START $n (mps)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/recipe_any.py global --model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --device mps --cache $R/cache --threads 4 --seed 0 \
  --out $R/$n --eval-windows 20 --eval-split validation --windows 512 --holdout 16 --steps 512 --log-every 64 --save-recon --recon $R/Z0G_Q17_b1.0/recon_keep > $R/$n.log 2>&1
rc=$?; echo "$(date '+%F %T') END rc=$rc $n" >> $R/lanes.log; [ $rc = 0 ] || exit $rc
grep -h "perplexity" $R/$n.log | tail -1 | cut -c1-140
cd $R/theory5 && nice -n 10 $PY recon.py b Z0=$R/Z0G_Q17_b1.0/recon_keep Z0g=$R/$n/recon > recon_b2.log 2>&1 && nice -n 10 $PY boot.py b Z0 Z0g > boot_b2.log 2>&1
echo "split rc=$?"; tail -8 boot_b2.log | cut -c1-260
