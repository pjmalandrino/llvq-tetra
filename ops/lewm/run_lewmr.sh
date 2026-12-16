#!/usr/bin/env bash
# LEWM-R run (prereg proofs/preregistration-lewm-correction-2026-12-16.md).
# Control 1 (identity at 0 steps, one model per arm), 15 corrections at torch seed 0 and 2 at seed 1,
# 17 latent runs, then the reports. One job at a time, nice 10, 4 threads; waits while the 1-minute
# load is above 8. Steps already done (output present) are skipped, so the script can be rerun.
set -euo pipefail
W=$HOME/lewm-work
PY=$W/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
QB=$W/quant/lewmc
Q=$W/quant/lewmr
LB=$W/latent/lewmc
L=$W/latent/lewmr
OUT=$REPO/docs/mesures/lewm-correction-2026-12-16-brut
LOG=$W/logs/lewmr.log
LR=1e-3
mkdir -p "$Q" "$L" "$OUT" "$W/logs"
export OMP_NUM_THREADS=4

wait_load() {
  while :; do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$l" 'BEGIN{exit !(l <= 8)}'; then break; fi
    echo "$(date +%T) load $l > 8, waiting" >> "$LOG"; sleep 60
  done
}
say() { echo "$(date +%T) $*" | tee -a "$LOG"; }
tune() {  # bare out seed steps
  [ -f "$2/manifest.json" ] && { say "skip tune $2"; return; }
  wait_load; say "tune $2"
  nice -n 10 "$PY" "$HERE/rollout_tune.py" --state-dict "$1" --out "$2" --lr $LR --seed "$3" --steps "$4" \
    --threads 4 >> "$LOG" 2>&1 || { say "FAILED tune $2"; exit 1; }
}
latent() {  # state_dict out
  [ -f "$2" ] && { say "skip latent $2"; return; }
  wait_load; say "latent $2"
  nice -n 10 "$PY" "$HERE/latent_error.py" --state-dict "$1" --context 1 --horizon 10 --window-seed 1 \
    --windows 2000 --threads 4 --out "$2" >> "$LOG" 2>&1 || { say "FAILED latent $2"; exit 1; }
}

ARMS="tetra leech1c12 gptq2g64 gptq2g192 gptq3g64"
SEEDS="3 4 5"
say "LEWM-R start, lr $LR"
for a in $ARMS; do tune "$QB/$a-s3-c/state_dict.pt" "$W/quant/lewmr-id/$a-s3-id" 0 0; done
for a in $ARMS; do for s in $SEEDS; do tune "$QB/$a-s$s-c/state_dict.pt" "$Q/$a-s$s-r" 0 600; done; done
for a in tetra gptq2g192; do tune "$QB/$a-s3-c/state_dict.pt" "$Q/$a-s3-rseed1" 1 600; done
for a in $ARMS; do for s in $SEEDS; do latent "$Q/$a-s$s-r/state_dict.pt" "$L/$a-s$s.json"; done; done
for a in tetra gptq2g192; do latent "$Q/$a-s3-rseed1/state_dict.pt" "$L/$a-s3-rseed1.json"; done

say "controls"
nice -n 10 "$PY" - "$W" "$OUT/controls.json" <<'PYEOF' | tee -a "$LOG"
import json, sys
from pathlib import Path
import torch
W, out = Path(sys.argv[1]), Path(sys.argv[2])
arms, seeds = ["tetra", "leech1c12", "gptq2g64", "gptq2g192", "gptq3g64"], [3, 4, 5]
c1 = {}
for a in arms:
    bare = torch.load(W / f"quant/lewmc/{a}-s3-c/state_dict.pt", map_location="cpu", weights_only=True)
    new = torch.load(W / f"quant/lewmr-id/{a}-s3-id/state_dict.pt", map_location="cpu", weights_only=True)
    c1[a] = set(bare) == set(new) and all(torch.equal(bare[k], new[k]) for k in bare)
c2, c6 = {}, {}
for a in arms:
    for s in seeds:
        m = json.loads((W / f"quant/lewmr/{a}-s{s}-r/manifest.json").read_text())
        c2[f"{a}-s{s}"] = m["control2"]["pass"] and m["lr"] == 1e-3 and m["steps"] == 600 and m["seed"] == 0
        c6[f"{a}-s{s}"] = m["control6"]["disjoint_from_latent"] and m["control6"]["inside_tune_split"]
failed = [n for n, ok in ((1, all(c1.values())), (2, all(c2.values())), (6, all(c6.values()))) if not ok]
res = {"control1_identity": c1, "control2": c2, "control6": c6, "failed": failed}
out.write_text(json.dumps(res, indent=1) + "\n")
print("failed controls:", failed)
PYEOF
FAILED=$(python3 -c "import json;print(' '.join('--failed-control %d'%c for c in json.load(open('$OUT/controls.json'))['failed']))")

spec() {  # dir suffix -> --bare/--corr args
  local flag=$1 dir=$2 args=""
  for a in $ARMS; do
    args="$args $flag $a=$dir/$a-s3.json,$dir/$a-s4.json,$dir/$a-s5.json"
  done
  echo "$args"
}
say "correction report"
cd "$HERE"
nice -n 10 "$PY" correction_report.py $(spec --bare "$LB") $(spec --corr "$L") \
  --scalar gptq2g64,gptq2g192,gptq3g64 --lattice tetra,leech1c12 $FAILED \
  --out "$OUT/correction-report.json" 2>&1 | tee -a "$LOG"
say "composition report on the corrected half"
nice -n 10 "$PY" composition_report.py $(spec --arm "$L") \
  --scalar gptq2g64,gptq2g192,gptq3g64 --lattice tetra,leech1c12 \
  --out "$OUT/composition-report-corrected.json" 2>&1 | tee -a "$LOG"
cp "$LOG" "$OUT/run.log"
say "all done"
