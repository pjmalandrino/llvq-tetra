#!/bin/bash
# usage: run_h.sh gate   (before the seal)   |   run_h.sh fit run   (after it; the lock is taken and released for each stage). GPU lock: encoder-law/GPU-BUSY, noclobber, its FIRST FIELD is this script's PID
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/H || exit 1
R=/Users/pjmalandrino/llvq-sub1bit-runs; LK=${DERIVED_LOCK:-$R/encoder-law/GPU-BUSY}; PY=${DERIVED_PY:-/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python}
[ -x "$PY" ] || PY=$R/venv/bin/python
for st in "$@"; do case $st in gate) ;; fit|run) for f in LINES.md SEAL.sha256 gate.pass; do [ -f $f ] || { echo "$st refused: $f is missing"; exit 1; }; done;; *) echo "unknown stage $st"; exit 1;; esac; done
[ -f ../N/w/q_n0.5/27.mlp.neurons.safetensors ] || { echo "container missing: ../N/w/q_n0.5"; exit 1; }
mkdir -p log; echo $$ > run.pid; rm -f run.done
owner() { awk 'NR==1{print $1}' $LK 2>/dev/null; }
trap '[ "$(owner)" = "$$" ] && rm -f $LK' EXIT
trap 'exit 143' TERM INT
for st in "$@"; do
  [ "$st" = run ] && [ ! -f fit.npz ] && { echo "run refused: fit.npz is missing"; exit 1; }
  until ( set -o noclobber; echo "$$ theory-H-$st $(date)" > $LK ) 2>/dev/null; do
    P=$(owner)
    if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then sleep ${DERIVED_POLL:-5}; continue; fi
    sleep 5; [ -n "$P" ] && [ "$(owner)" = "$P" ] && ! kill -0 "$P" 2>/dev/null && { echo "stale lock of $P left in place, stopping"; exit 1; }
  done
  T1=$(date +%s)
  until [ "$(memory_pressure -Q | awk '/free percentage/{gsub("%","",$NF); print $NF}')" -ge 40 ]; do sleep 20; done
  CAP=(env); [ "$st" = gate ] && CAP=(perl -e 'alarm 280; exec @ARGV')                       # the gate is killed after 280 s
  L=log/$st.log; (date; uptime) >> $L
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 caffeinate -i nice -n 10 "${CAP[@]}" $PY derived.py $st >> $L 2>&1; rc=$?
  echo "rc=$rc $(date)" >> $L
  echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), $st rc=$rc" >> gpu_seconds.txt
  [ "$(owner)" = "$$" ] && rm -f $LK
  [ $rc = 0 ] || { echo "$st failed rc=$rc $(date)" >> STOP; break; }
  sleep 5
done
date > run.done
