#!/bin/bash
# usage: run_prices.sh gate1 gate2   (before the seal, each killed after 280 s)   |   run_prices.sh prices   (after it; resumable by block)
# GPU lock: encoder-law/GPU-BUSY, noclobber, its FIRST FIELD is this script's PID; taken and released for each stage
cd "$(dirname "$0")" || exit 1
R=$HOME/llvq-sub1bit-runs; LK=$R/encoder-law/GPU-BUSY; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; [ -x "$PY" ] || PY=$R/venv/bin/python
for st in "$@"; do case $st in gate1|gate2) ;; prices) for f in LINES.md SEAL.sha256 gate.pass; do [ -f $f ] || { echo "prices refused: $f is missing"; exit 1; }; done
  shasum -a 256 -c SEAL.sha256 --quiet || { echo "prices refused: the seal is broken"; exit 1; }
  $PY -B - <<'P' || { echo "prices refused: gate.pass is not that of this code"; exit 1; }
import json, hashlib, pathlib
g = json.load(open("gate.pass")); assert {"gate1", "gate2"} <= set(g)
assert all(not v["test"] and all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() == h for p, h in v["code"].items()) for v in g.values())
P
  [ -f local.npz ] && { echo "prices refused: local.npz exists"; exit 1; };; *) echo "unknown stage $st"; exit 1;; esac; done
mkdir -p log; CHILD=
owner() { awk 'NR==1{print $1}' "$LK" 2>/dev/null; }
trap '[ "$(owner)" = "$$" ] && rm -f "$LK"' EXIT
trap '[ -n "$CHILD" ] && kill $CHILD 2>/dev/null; exit 143' TERM INT
for st in "$@"; do
  until ( set -o noclobber; echo "$$ s3x-pilot-$st $(date)" > "$LK" ) 2>/dev/null; do
    Q=$(owner); if [ -n "$Q" ] && kill -0 "$Q" 2>/dev/null; then sleep 5; continue; fi
    sleep 5; [ -n "$Q" ] && [ "$(owner)" = "$Q" ] && ! kill -0 "$Q" 2>/dev/null && { echo "stale lock of $Q left in place, stopping"; exit 1; }
  done
  T1=$(date +%s); CAP=(env); [ $st != prices ] && CAP=(perl -e 'alarm 280; exec @ARGV'); L=log/$st.log; (date; uptime) >> $L
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 caffeinate -i nice -n 10 "${CAP[@]}" $PY -B local_price.py $st >> $L 2>&1 & CHILD=$!; wait $CHILD; rc=$?; CHILD=
  echo "$(( $(date +%s) - T1 )) s of GPU lock, $(date), $st rc=$rc" | tee -a gpu_seconds.txt; [ "$(owner)" = "$$" ] && rm -f "$LK"
  [ $rc = 0 ] || exit $rc
done
