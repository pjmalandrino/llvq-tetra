#!/bin/bash
# launch_duel.sh: the duel of PREDICTIONS.md on the Mac GPU. Expected 7 min under the lock (estimated), capped at 2 x 345 s. Forward passes only. Started by the main session, never by the agent.
H="$(cd "$(dirname "$0")" && pwd)"; . "$H/../../../build/lock.sh"; cd "$H" || exit 1
( shasum -a 256 -c SEAL.sha256 ) || { say "the sealed files changed: stop"; exit 5; }
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
calm; take s32-theory; rc=0
for w in half hand; do [ -f duel_$w.npz ] && { say "duel_$w.npz exists: skipped"; continue; }; run "$H/duel_$w.log" perl -e 'alarm 345; exec @ARGV' "$PY" -u duel.py $w || rc=1; done   # a stop on the cap keeps the windows done
release
for w in half hand; do [ -f duel_$w.npz ] && OMP_NUM_THREADS=2 "$PY" read_duel.py $w | tee read_$w.out; done
exit $rc
