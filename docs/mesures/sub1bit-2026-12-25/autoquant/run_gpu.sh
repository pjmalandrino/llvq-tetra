#!/bin/bash
# usage: run_gpu.sh "<bench.py arguments>" [...]    one GPU lock a stage
cd /Users/pjmalandrino/llvq-sub1bit-runs/autoquant; LK=/Users/pjmalandrino/llvq-sub1bit-runs/encoder-law/GPU-BUSY; PY=../venv/bin/python; echo $$ > log/run_gpu.pid
trap '[ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK' EXIT
for st in "$@"; do
  until ( set -o noclobber; echo $$ > $LK ) 2>/dev/null; do P=$(cat $LK 2>/dev/null); while [ -n "$P" ] && kill -0 $P 2>/dev/null; do sleep 5; done; sleep 3; done
  T1=$(date +%s); lg="log/bench_${st// /_}.log"; (date; uptime) >> "$lg"
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY bench.py $st >> "$lg" 2>&1; rc=$?
  echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), $st rc=$rc" >> gpu_seconds.txt
  [ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK
  [ $rc = 0 ] || { echo "$st failed rc=$rc"; tail -5 "$lg"; exit 1; }
  sleep 4
done
echo "all done $(date)"
