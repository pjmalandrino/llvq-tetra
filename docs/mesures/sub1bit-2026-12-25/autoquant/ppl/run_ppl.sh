#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/autoquant/ppl; LK=../../encoder-law/GPU-BUSY
trap '[ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK' EXIT
until ( set -o noclobber; echo $$ > $LK ) 2>/dev/null; do P=$(cat $LK 2>/dev/null); while [ -n "$P" ] && kill -0 $P 2>/dev/null; do sleep 5; done; sleep 3; done
while [ "$(uptime | awk -F'averages: ' '{print int($2)}')" -ge 8 ]; do sleep 20; done
T1=$(date +%s); (date; uptime; memory_pressure -Q) >> eval.log
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 nice -n 10 ../../venv/bin/python eval_ppl.py >> eval.log 2>&1; rc=$?
echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), eval_ppl.py rc=$rc" >> gpu_seconds.txt
exit $rc
