#!/usr/bin/env bash
# LEWM-R pilot (prereg proofs/preregistration-lewm-correction-2026-12-16.md §7): learning rate of the
# row-scale correction, on LEWM-G's seed-0 encodes of tetra and gptq2g192, validation loss only.
# One job at a time, nice 10, 4 threads; waits while the 1-minute load is above 8. Done runs are skipped.
set -euo pipefail
W=$HOME/lewm-work
PY=$W/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
P=$W/quant/lewmr-pilot
LOG=$W/logs/lewmr-pilot.log
mkdir -p "$P" "$W/logs"
export OMP_NUM_THREADS=4

wait_load() {
  while :; do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$l" 'BEGIN{exit !(l <= 8)}'; then break; fi
    echo "$(date +%T) load $l > 8, waiting" >> "$LOG"; sleep 60
  done
}
say() { echo "$(date +%T) $*" | tee -a "$LOG"; }

if [ ! -f "$W/tune-cache/meta.json" ]; then
  wait_load; say "build cache"
  nice -n 10 "$PY" "$HERE/rollout_tune.py" --build-cache --threads 4 >> "$LOG" 2>&1
  say "done cache"
fi
for arm in tetra gptq2g192; do
  for lr in 3e-4 1e-3 3e-3; do
    out=$P/$arm-s0-lr$lr
    [ -f "$out/manifest.json" ] && { say "skip $arm lr $lr"; continue; }
    wait_load; say "tune $arm lr $lr"
    nice -n 10 "$PY" "$HERE/rollout_tune.py" --state-dict "$W/quant/$arm-s0-final/state_dict.pt" \
      --lr "$lr" --out "$out" --threads 4 >> "$LOG" 2>&1 || { say "FAILED $arm lr $lr"; exit 1; }
    say "done $arm lr $lr: $(tail -1 "$LOG")"
  done
done
say "pilot all done"
