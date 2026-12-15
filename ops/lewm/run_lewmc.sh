#!/usr/bin/env bash
# LEWM-C night run (prereg proofs/preregistration-lewm-composition-2026-12-15.md, b6ac6e14).
# One job at a time, nice 10, 4 threads; waits while the 1-minute load is above 8.
# Steps already done (output present) are skipped, so the script can be rerun after a stop.
set -euo pipefail
W=$HOME/lewm-work
PY=$W/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=$W/bin/matquant-cfbf919d
SHA=8d60081b45926491ca9561850562110e7e1644f4c32e5952aeb4186f943093a0
Q=$W/quant/lewmc
L=$W/latent/lewmc
LOG=$W/logs/lewmc.log
mkdir -p "$Q" "$L" "$W/logs"
export LLVQ_THREADS=4 OMP_NUM_THREADS=4

[ "$(shasum -a 256 "$BIN" | cut -d' ' -f1)" = "$SHA" ] || { echo "binary sha mismatch" | tee -a "$LOG"; exit 1; }

wait_load() {
  while :; do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$l" 'BEGIN{exit !(l <= 8)}'; then break; fi
    echo "$(date +%T) load $l > 8, waiting" >> "$LOG"; sleep 60
  done
}

say() { echo "$(date +%T) $*" | tee -a "$LOG"; }

ARMS="tetra leech1c12 gptq2g64 gptq2g192 gptq3g64"
SEEDS="3 4 5"

for s in $SEEDS; do
  for a in $ARMS; do
    out=$Q/$a-s$s-c
    if [ -f "$out/state_dict.pt" ]; then say "skip encode $a s$s"; continue; fi
    wait_load
    say "encode $a s$s"
    nice -n 10 "$PY" "$HERE/lewm_quant.py" --arm "$a" --seed "$s" --out "$out" --binary "$BIN" --threads 4 \
      >> "$W/logs/lewmc-encode-$a-s$s.log" 2>&1
    say "done encode $a s$s"
    sleep 20
  done
done

lat() {  # name state_dict
  local f=$L/$1.json
  if [ -f "$f" ]; then say "skip latent $1"; return; fi
  wait_load
  say "latent $1"
  (cd "$HERE" && nice -n 10 "$PY" latent_error.py --state-dict "$2" --windows 2000 --horizon 10 --context 1 \
     --window-seed 1 --threads 4 --out "$f" >> "$W/logs/lewmc-latent-$1.log" 2>&1)
  say "done latent $1"
  sleep 10
}

lat f32 none
for s in $SEEDS; do for a in $ARMS; do lat "$a-s$s" "$Q/$a-s$s-c/state_dict.pt"; done; done

say "reports"
cd "$HERE"
R=$(cd "$HERE/../.." && pwd)/docs/mesures/lewm-composition-2026-12-15-brut
mkdir -p "$R"
qr() { echo "$1=$Q/$1-s3-c,$Q/$1-s4-c,$Q/$1-s5-c"; }
nice -n 10 "$PY" quant_report.py --run "$(qr tetra)" --run "$(qr leech1c12)" --run "$(qr gptq2g64)" \
  --run "$(qr gptq2g192)" --run "$(qr gptq3g64)" --binary-sha "$SHA" --out "$R/quant-report.json" >> "$LOG" 2>&1 \
  || say "quant_report failed (see log)"
la() { echo "$1=$L/$1-s3.json,$L/$1-s4.json,$L/$1-s5.json"; }
nice -n 10 "$PY" composition_report.py --arm "$(la tetra)" --arm "$(la leech1c12)" --arm "$(la gptq2g64)" \
  --arm "$(la gptq2g192)" --arm "$(la gptq3g64)" --scalar gptq2g64,gptq2g192,gptq3g64 --lattice tetra,leech1c12 \
  --dose gptq3g64 --ref tetra --resamples 2000 --boot-seed 0 --window-seed 1 \
  --out "$R/composition-report.json" 2>&1 | tee -a "$LOG"
say "all done"
