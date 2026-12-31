#!/bin/bash
# run_arm.sh NAME TABLE.json [SEED]: builds one arm from its table, then reads it on the four lots. Output: build/arms/NAME_sSEED(.log), build/eval/NAME_sSEED.(npz|json)
. "$(dirname "$0")/lock.sh"
[ $# -ge 2 ] || { echo "usage: run_arm.sh NAME TABLE.json [SEED]"; exit 2; }
n=$1_s${3:-0}; O=$B/arms/$n; mkdir -p $B/arms; [ -e "$O" ] && { say "$O exists"; exit 4; }
$PY $B/recipe_alloc.py --account-only --alloc "$2" "${OPTS[@]}" > $B/arms/$n.account.txt 2>&1 || { tail -3 $B/arms/$n.account.txt; exit 3; }
tail -1 $B/arms/$n.account.txt
[ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || { say "less than 10 GB free: stop"; exit 6; }
calm; take "sub1-$n"
run $O.log $PY $B/recipe_alloc.py --alloc "$2" "${OPTS[@]}" --seed ${3:-0} --out $O || exit 1
grep -h "\] perplexity" $O.log
run $B/eval/$n.log $PY $B/eval_lots.py $n=$O || exit 1
cat $B/eval/$n.json
