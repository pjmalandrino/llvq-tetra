#!/usr/bin/env bash
# LEWM-P runner: PushT planning success of the LEWM-C (bare, -c) and LEWM-R
# (corrected, -r) state dicts, seeds 3..5, five arms. Prereg:
# proofs/preregistration-lewm-planning-2026-12-16.md.
#
# Machine care: nice 10, 4 threads per job, at most PAR jobs at once (default 2),
# and no job starts while the 1-minute load average is above 8.
#   PAR=1 ops/lewm/run_lewmp.sh      # serial
set -euo pipefail
W="$(cd "$(dirname "$0")/../.." && pwd)"
L="$HOME/lewm-work"
OUT="$L/runs/lewmp"
LOG="$L/logs/lewmp.log"
PAR="${PAR:-2}"
mkdir -p "$OUT" "$L/logs"

# gptq3g64-s3-c ran before the prereg (2026-12-16, same command, chunk 50);
# it is reused as is (prereg §5).
if [ ! -f "$OUT/gptq3g64-s3-c.jsonl" ]; then
  cp "$L/runs/final/gptq3g64-s3c.jsonl" "$OUT/gptq3g64-s3-c.jsonl"
  cp "$L/runs/final/gptq3g64-s3c.jsonl.meta.json" "$OUT/gptq3g64-s3-c.jsonl.meta.json"
fi

jobs=()
for a in tetra gptq2g192 gptq3g64 leech1c12 gptq2g64; do
  for s in 3 4 5; do
    for k in c r; do
      [ "$a-s$s-$k" = "gptq3g64-s3-c" ] && continue
      jobs+=("$a-s$s-$k")
    done
  done
done

one() {
  local j="$1" a s k sd
  a="${j%%-s*}"; s="${j#*-s}"; s="${s%%-*}"; k="${j##*-}"
  if [ "$k" = c ]; then sd="$L/quant/lewmc/$a-s$s-c/state_dict.pt"; else sd="$L/quant/lewmr/$a-s$s-r/state_dict.pt"; fi
  [ -f "$OUT/$j.jsonl" ] && [ "$(wc -l < "$OUT/$j.jsonl")" -eq 500 ] && { echo "skip $j (done)"; return 0; }
  while :; do
    load=$(sysctl -n vm.loadavg | awk '{print $2}')
    awk -v l="$load" 'BEGIN{exit !(l <= 8)}' && break
    echo "$(date +%T) $j waits, load $load"; sleep 60
  done
  echo "$(date +%T) start $j"
  ( cd "$L" && SDL_VIDEODRIVER=dummy nice -n 10 .venv/bin/python "$W/ops/lewm/eval_local.py" \
      --episodes 500 --chunk 50 --threads 4 --load-state-dict "$sd" \
      --split "$W/ops/lewm/split.json" --dump "$OUT/$j.jsonl" > "$L/logs/lewmp-$j.log" 2>&1 )
  echo "$(date +%T) end $j: $(wc -l < "$OUT/$j.jsonl") episodes"  # no success count before the report
}
export -f one
export L OUT W

printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -I{} bash -c 'one "$@"' _ {} 2>&1 | tee -a "$LOG"
echo "$(date +%T) all done" | tee -a "$LOG"
