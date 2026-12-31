#!/bin/bash
# usage: run.sh script.py stage [stage ...]   one lock a stage (encoder-law/GPU-BUSY, atomic, holds this script's PID)
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/N
R=/Users/pjmalandrino/llvq-sub1bit-runs; LK=$R/encoder-law/GPU-BUSY; PY=$R/venv/bin/python; S=$1; shift
mkdir -p log; echo $$ > run.pid; rm -f run.done
trap '[ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK' EXIT
for st in "$@"; do
  until ( set -o noclobber; echo $$ > $LK ) 2>/dev/null; do
    P=$(cat $LK 2>/dev/null); while [ -n "$P" ] && kill -0 $P 2>/dev/null; do sleep 5; done
    sleep 3; [ -n "$P" ] && ! kill -0 $P 2>/dev/null && [ "$(cat $LK 2>/dev/null)" = "$P" ] && { echo "stale lock of $P left in place, stopping"; exit 1; }
  done
  T1=$(date +%s)
  until [ "$(memory_pressure -Q | awk '/free percentage/{gsub("%","",$NF); print $NF}')" -ge 40 ]; do sleep 20; done
  (date; uptime) >> log/$st.log
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY $S $st >> log/$st.log 2>&1; rc=$?
  echo "rc=$rc $(date)" >> log/$st.log
  echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), stage $st rc=$rc" >> gpu_seconds.txt
  [ "$(cat $LK 2>/dev/null)" = "$$" ] && rm -f $LK
  [ $rc = 0 ] || { echo "$st failed rc=$rc $(date)" >> STOP; break; }
  sleep 2
done
date > run.done
