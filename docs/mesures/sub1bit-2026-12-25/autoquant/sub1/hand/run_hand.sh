#!/bin/bash
# The final run's block stage at zero gradient steps, no global stage, seeds 0 then 1, Mac GPU.
R=$HOME/llvq-sub1bit-runs; H=$R/autoquant/sub1/hand; LOCK=$R/encoder-law/GPU-BUSY
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
MINE=0; CHILD=
say() { echo "$(date '+%F %T') $*"; }
release() { [ $MINE = 1 ] && { rm -f "$LOCK"; MINE=0; say "lock released after $(( $(date +%s) - T0 )) s"; }; }
trap release EXIT
trap '[ -n "$CHILD" ] && kill $CHILD; exit 143' TERM INT
calm() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}' | tr , .); awk -v l=$l 'BEGIN{exit !(l<=8)}' && break; say "load $l, waiting"; sleep 60; done; say "load $l"; }
calm
until (set -o noclobber; echo "$$ sub1-hand $(date)" > "$LOCK") 2>/dev/null; do
  P=$(awk '{print $1; exit}' "$LOCK" 2>/dev/null)
  if [[ $P =~ ^[0-9]+$ ]]; then
    kill -0 "$P" 2>/dev/null || { [ -e "$LOCK" ] && { say "lock held by dead PID $P: stop"; exit 7; }; }
    say "waiting on PID $P"; while kill -0 "$P" 2>/dev/null; do sleep 20; done
  fi
  sleep 5
done
MINE=1; T0=$(date +%s); say "lock taken by $$"
caffeinate -i -w $$ &
cd $W || exit 5
for s in 0 1; do
  n=Z0_hand_s$s
  [ -e "$H/$n" ] && { say "$H/$n exists"; exit 4; }
  [ $s = 0 ] || calm
  free=$(df -g "$HOME" | awk 'NR==2{print $4}'); say "free $free GB"
  [ "$free" -ge 15 ] || { say "less than 15 GB free: stop"; exit 6; }
  CMD=(nice -n 15 $PY ops/sub1bit/recipe_ch.py --channels
    --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device mps --threads 4 --seed $s
    --cache $H/cache --eval-split validation --save-recon --out $H/$n
    --bpw 0.973 --product-word 48 --metric --ls-down --dose --fp-ppl --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0
    --calib 128 --holdout 4 --steps0 0 --steps 0 --eval-windows 20)
  say "START $n: ${CMD[*]}"; t=$(date +%s)
  "${CMD[@]}" > $H/$n.log 2>&1 & CHILD=$!
  wait $CHILD; rc=$?; CHILD=
  say "END rc=$rc $n wall $(( $(date +%s) - t )) s"
  [ $rc = 0 ] || exit $rc
  $PY $H/gates.py $H/$n.log $R/N9_channels_s$s/job.log | tee $H/$n.gates.txt
  [ ${PIPESTATUS[0]} = 0 ] || { say "gate failure on $n: stop"; exit 8; }
done
say "both seeds done"
