#!/bin/bash
# dry_global.sh: does the global stage load an arm with non-uniform levels? 4 steps on 32 windows from S2's zero-step recon; nothing kept
. "$HOME/llvq-sub1bit-runs/autoquant/sub1/build/lock.sh"
T=$SUB1/train; D=$T/dry_global; [ -e $D ] && { say "$D exists"; exit 4; }
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit || exit 5
calm; take sub1-train-dry
run $D.log $PY $R/ideas/sink/sink_global.py --device mps --cache $B/cache --threads 4 --out $D --model Qwen/Qwen3-0.6B-Base --seed 0 \
  --eval-windows 20 --eval-split validation --windows 32 --holdout 16 --steps 4 --log-every 2 --recon $B/arms/S2_s0/recon
rc=$?; tail -4 $D.log; exit $rc
