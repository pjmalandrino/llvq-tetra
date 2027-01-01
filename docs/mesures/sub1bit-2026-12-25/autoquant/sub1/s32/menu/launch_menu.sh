#!/bin/bash
# launch_menu.sh: prices the new levels on the Mac GPU (three processes, one coder at a time), then solves. Resumable: run it again after a stop.
# No block starts more than MENU_MIN minutes (34) after the lock is taken, so the lock is held under 40 min; a cell without a price is left out of the menu.
# The ceilings come first: block 0 opens the first attention shard, MLP 26 and 27 open the MLP process.
H="$(cd "$(dirname "$0")" && pwd)"
if [ "$1" = shards ]; then                       # the child of `run`, under the lock its parent holds
  K=(); trap 'kill "${K[@]}" 2>/dev/null; exit 143' TERM INT; rc=0
  one() { $PY -u $H/price_menu.py $1 $2 $3 >> "$H/log_$1_$2.txt" 2>&1 & C=$!; trap 'kill $C 2>/dev/null; exit 143' TERM INT; wait $C; r=$?; echo "$(date '+%F %T') $* rc=$r"; return $r; }
  export MENU_END=$(( $(date +%s) + 60 * ${MENU_MIN:-34} ))
  ( one attn 0 13 ) & K+=($!); ( one attn 14 27 ) & K+=($!); ( one mlp 26 27 && one mlp 0 4 ) & K+=($!)
  for p in "${K[@]}"; do wait $p || rc=1; done; exit $rc
fi
. "$H/../../build/lock.sh"; export PY MENU_MIN; unset PRICE_TEST PRICE_OUT PRICE_DEV
( cd "$H" && shasum -a 256 -c SEAL.sha256 ) || { say "the sealed files changed: stop"; exit 5; }
[ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || { say "less than 10 GB free: stop"; exit 6; }
calm; take s32-menu
run "$H/shards.log" bash "$H/launch_menu.sh" shards; rc=$?; release
grep -h "GATE\|STOP\|Error\|DONE" $H/log_attn_*.txt $H/log_mlp_*.txt
[ $rc = 0 ] || { say "a shard failed: read log_*.txt, then run this script again"; exit 1; }
cd "$H" && OMP_NUM_THREADS=2 $HOME/llvq-sub1bit-runs/venv/bin/python -I solve_menu.py "$H/table" --cells "$H/cells" --plan > solve.log 2>&1; r=$?; cat solve.log; [ $r = 0 ] || exit 2
$PY $B/recipe_alloc.py --account-only --alloc "$H/table/S3MENU.json" "${OPTS[@]}" | tail -1
