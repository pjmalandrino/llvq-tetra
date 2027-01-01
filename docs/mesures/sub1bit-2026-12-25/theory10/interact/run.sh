#!/bin/bash
# usage: run.sh stage:A|B [...]   one lock a stage (encoder-law/GPU-BUSY, atomic, holds this script's PID), released between stages.
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/interact
R=/Users/pjmalandrino/llvq-sub1bit-runs; LK=$R/encoder-law/GPU-BUSY; PY=$R/venv/bin/python
echo $$ > run.pid; mkdir -p log; rm -f run.done
trap '[ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK' EXIT
for sa in "$@"; do
  st=${sa/:/-}
  until ( set -o noclobber; echo $$ > $LK ) 2>/dev/null; do
    P=$(cat $LK 2>/dev/null); while [ -n "$P" ] && kill -0 $P 2>/dev/null; do sleep 5; done; sleep 3
  done
  T1=$(date +%s)
  until [ "$(memory_pressure -Q | awk '/free percentage/{gsub("%","",$NF); print $NF}')" -ge 40 ]; do sleep 20; done
  (date; uptime) >> log/$st.log
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY interact.py ${sa%%:*} ${sa##*:} >> log/$st.log 2>&1; rc=$?
  echo "rc=$rc $(date)" >> log/$st.log
  echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), stage $st rc=$rc" >> gpu_seconds.txt
  [ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK
  [ $rc = 0 ] || { echo "$st failed rc=$rc $(date)" >> STOP; break; }
  sleep 3
done
date > run.done
