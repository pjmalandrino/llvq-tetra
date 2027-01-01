#!/bin/bash
# usage: run_p.sh script.py stage [stage ...]   one GPU lock a stage. The lock is encoder-law/GPU-BUSY; its FIRST FIELD is the owner's PID (other owners write "PID name date")
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P || exit 1
R=/Users/pjmalandrino/llvq-sub1bit-runs; LK=$R/encoder-law/GPU-BUSY; PY=$R/venv/bin/python; S=$1; shift
for f in LINES.md SEAL.sha256; do [ -f $f ] || { echo "not sealed: $f is missing"; exit 1; }; done
mkdir -p log w; echo $$ > run.pid; rm -f run.done
owner() { awk 'NR==1{print $1}' $LK 2>/dev/null; }
trap '[ "$(owner)" = "$$" ] && rm -f $LK' EXIT
# the .5 b/w container is read at w/q_n0.5; untarred before the lock is taken
if [ ! -f w/q_n0.5/.complete ]; then rm -rf w/q_n0.5; tar -xzf $R/theory10/e1/keep/q_n0.5.tar.gz -C w && touch w/q_n0.5/.complete || { echo "container not untarred"; exit 1; }; fi
for st in "$@"; do
  until ( set -o noclobber; echo "$$ theory-P-${S%.py}-$st $(date)" > $LK ) 2>/dev/null; do
    P=$(owner)
    if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then sleep 5; continue; fi
    sleep 5; [ -n "$P" ] && [ "$(owner)" = "$P" ] && ! kill -0 "$P" 2>/dev/null && { echo "stale lock of $P left in place, stopping"; exit 1; }
  done
  T1=$(date +%s)
  until [ "$(memory_pressure -Q | awk '/free percentage/{gsub("%","",$NF); print $NF}')" -ge 40 ]; do sleep 20; done
  L=log/${S%.py}-$st.log; (date; uptime) >> $L
  PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY $S $st >> $L 2>&1; rc=$?
  echo "rc=$rc $(date)" >> $L
  echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), $S $st rc=$rc" >> gpu_seconds.txt
  [ "$(owner)" = "$$" ] && rm -f $LK
  [ $rc = 0 ] || { echo "$S $st failed rc=$rc $(date)" >> STOP; break; }
  sleep 10
done
date > run.done
