#!/bin/bash
# prices, seed 0: R, then the S1 cells (attention and MLP processes, one coder at a time), then L. Holds the GPU lock throughout.
cd "$(dirname "$0")" || exit 1; LOCK=$HOME/llvq-sub1bit-runs/encoder-law/GPU-BUSY
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; MINE=0; K=()
say() { echo "$(date '+%F %T') $*"; }
trap '[ $MINE = 1 ] && { rm -f "$LOCK"; say "lock released after $(( $(date +%s) - T0 )) s"; }' EXIT
trap 'for p in "${K[@]}"; do kill $p 2>/dev/null; done; exit 143' TERM INT
until (set -o noclobber; echo "$$ sub1-prices $(date)" > "$LOCK") 2>/dev/null; do
  Q=$(awk '{print $1; exit}' "$LOCK" 2>/dev/null)
  if [[ $Q =~ ^[0-9]+$ ]]; then
    kill -0 "$Q" 2>/dev/null || { [ -e "$LOCK" ] && { sleep 10; [ "$(awk '{print $1; exit}' "$LOCK" 2>/dev/null)" = "$Q" ] && { say "lock held by dead PID $Q: stop"; exit 7; }; }; continue; }
    say "waiting on PID $Q"; while kill -0 "$Q" 2>/dev/null; do sleep 20; done
  fi
  sleep 3
done
MINE=1; T0=$(date +%s); say "lock taken by $$"; caffeinate -i -w $$ &
grep -q "END rc=0 Z0_hand_s0" ../hand/launcher.log || { say "HAND seed 0 not finished"; exit 3; }
while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}' | tr , .); awk -v l=$l 'BEGIN{exit !(l<=8)}' && break; say "load $l, waiting"; sleep 30; done
step() { say "START $*"; nice -n 15 $PY "$@" >> "log_$(echo $1$2 | tr -d .).txt" 2>&1; r=$?; say "END rc=$r $*"; return $r; }
[ -e R.npz ] || step rl.py R || exit 4
nice -n 15 $PY s1.py attn >> log_attn.txt 2>&1 & A=$!; K+=($A); nice -n 15 $PY s1.py mlp >> log_mlp.txt 2>&1 & B=$!; K+=($B); say "attention cells $A, MLP cells $B"
wait $A; a=$?; say "attention cells rc=$a"; wait $B; b=$?; say "MLP cells rc=$b"; [ $a = 0 ] && [ $b = 0 ] || exit 5
step rl.py L || exit 6
say "all done"
