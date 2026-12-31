#!/bin/bash
# usage: run_rest.sh stage [stage ...]   (gate, old, new). One GPU lock a stage: encoder-law/GPU-BUSY, taken with noclobber, first field = this script's PID, released on exit
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/R || exit 1
R=/Users/pjmalandrino/llvq-sub1bit-runs; LK=$R/encoder-law/GPU-BUSY; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; [ -x $PY ] || PY=$R/venv/bin/python
for st in "$@"; do [ "$st" = gate ] || for f in LINES.md SEAL.sha256 rest.pass; do [ -f $f ] || { echo "stage $st refused: $f is missing"; exit 1; }; done; done
[ -d $R/theory10/derive2/N/w/q_n0.5 ] || { echo "the .5 b/w container N/w/q_n0.5 is missing"; exit 1; }
mkdir -p log; echo $$ > run.pid; rm -f run.done
owner() { awk 'NR==1{print $1}' $LK 2>/dev/null; }
drop() { [ "$(owner)" = "$$" ] && rm -f $LK; }
trap drop EXIT; trap 'exit 1' INT TERM HUP
for st in "$@"; do
  until ( set -o noclobber; echo "$$ theory-R-$st $(date)" > $LK ) 2>/dev/null; do
    P=$(owner)
    if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then sleep 5; continue; fi
    sleep 5; [ -n "$P" ] && [ "$(owner)" = "$P" ] && ! kill -0 "$P" 2>/dev/null && { echo "stale lock of $P left in place, stopping"; exit 1; }
  done
  T1=$(date +%s)
  until [ "$(memory_pressure -Q | awk '/free percentage/{gsub("%","",$NF); print $NF}')" -ge 40 ]; do sleep 20; done
  CAP=(env); [ "$st" = gate ] && CAP=(perl -e 'alarm 280; exec @ARGV')                       # the gate is killed after 280 s
  L=log/$st.log; (date; uptime) >> $L
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 caffeinate -i nice -n 10 "${CAP[@]}" $PY rest.py $st >> $L 2>&1; rc=$?
  echo "rc=$rc $(date)" >> $L; echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), $st rc=$rc" >> gpu_seconds.txt
  drop
  [ $rc = 0 ] || { echo "$st failed rc=$rc $(date)" >> STOP; exit 1; }
  sleep 10
done
date > run.done
