#!/bin/bash
# run_arm.sh <table.json> <name>   builds one arm as build/run_arm.sh does (same builder, options, seed 0), then reads V20 and F. Out: arms/<name>/(recon sink ..), arms/<name>.log, eval/<name>.npz
# DRY=1: every refusal and the account are run, then it stops before the lock
H=$(cd "$(dirname "$0")" && pwd); [ $# = 2 ] || { echo "usage: run_arm.sh TABLE.json NAME"; exit 2; }
cd "$H"; [ -f SEAL.sha256 ] || { echo "refused: pilot/SEAL.sha256 is missing"; exit 1; }
shasum -a 256 -c SEAL.sha256 --quiet || { echo "refused: the seal is broken"; exit 1; }
[ -f TABLES.sha256 ] && shasum -a 256 -c TABLES.sha256 --quiet || { echo "refused: the tables are missing or changed"; exit 1; }
grep -q '"builds_run": true' tables.json || { echo "refused: the stop rule says no testable disagreement"; exit 1; }
s=$(shasum -a 256 < "$1" | cut -d' ' -f1); grep -q "^$s  tables/$2.json$" TABLES.sha256 || { echo "refused: $1 is not the sealed table of $2"; exit 1; }
T=$H/tables/$2.json; . "$H/../../build/lock.sh"; [ -x "$PY" ] || PY=$R/venv/bin/python; O=$H/arms/$2; mkdir -p "$H/arms" "$H/eval" "$H/log"
[ -e "$O" ] && { say "$O exists"; exit 4; }; [ -e "$H/eval/$2.npz" ] && { say "eval/$2.npz exists"; exit 4; }
$PY -B $B/recipe_alloc.py --account-only --alloc "$T" "${OPTS[@]}" > "$H/arms/$2.account.txt" 2>&1 || { tail -3 "$H/arms/$2.account.txt"; exit 3; }
tail -1 "$H/arms/$2.account.txt"; [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || { say "less than 10 GB free: stop"; exit 6; }
[ -n "$DRY" ] && { say "dry run: would build $2"; exit 0; }
calm; take "s3x-$2"
run "$O.log" $PY -B $B/recipe_alloc.py --alloc "$T" "${OPTS[@]}" --seed 0 --out "$O" || exit 1
grep -h "\] perplexity" "$O.log"; run "$H/log/eval_$2.log" $PY -B "$H/eval_f.py" "$2=$O" || exit 1; tail -1 "$H/log/eval_$2.log"
