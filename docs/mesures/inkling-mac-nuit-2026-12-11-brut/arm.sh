#!/bin/bash
# One inkrun arm of the night of 2026-12-11 on the served LLVQ_S files and the served settings of `llvq-runtime`
# on Metal (fused glue, fused attention and scores, int4 head and embedding tables, pieces of 512, scores by 128
# rows, sliding slots bounded with a slack of 1,024). Run under the guard, after uptime and memory_pressure.
# usage: arm.sh <label> [ENV=VAR=value ...] <extra inkrun flags...>       (from the worktree root)
# Defaults: 32-token prompt of lot4-coord, --n 129 (128 timed steps). Writes <label>.{json,log,machine,arm}; with
# LOGITS=1 also <label>.logits.f32, whose sha256 goes to logits.sha256 (the .f32 files stay out of git).
set -u
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3
BIN=${BIN:-target/release/inkrun}
label=$1; shift
envs=()
while [ $# -gt 0 ] && [ "${1#ENV=}" != "$1" ]; do envs+=("${1#ENV=}"); shift; done
gpu() { ioreg -r -d 1 -w 0 -c IOAccelerator | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p' | head -1; }
{ echo "$(date '+%F %T') before-guard $(uptime | sed 's/.*load/load/') gpu $(gpu)% $(memory_pressure -Q | grep percentage)"; } > "$O/$label.machine"
STACK=(--config "$M/config.json" --checkpoint "$M/model.safetensors" --layers "$M/layers" --device metal
  --require-layers 24 --glue fused --attn fused+scores --head int4 --head-table "$M/tables/unembed.q4g64.llvqraw"
  --embed-tables "$M/tables" --kv-window bounded=1024 --attn-chunk 128 --prefill-chunk 512)
has_tokens=0; has_n=0
for a in "$@"; do [ "$a" = --tokens ] && has_tokens=1; [ "$a" = --n ] && has_n=1; done
extra=()
[ $has_tokens = 0 ] && extra+=(--tokens "$HOME/llvq-inkling-mini/lot4-coord/tokens.json")
[ $has_n = 0 ] && extra+=(--n 129)
"$HOME/.llvq-guard/heavy.sh" "inkling-mac-nuit: inkrun $label" /bin/bash -c '
  q=0; for i in $(seq 1 240); do
    g=$(ioreg -r -d 1 -w 0 -c IOAccelerator | sed -n "s/.*\"Device Utilization %\"=\([0-9]*\).*/\1/p" | head -1)
    if [ "${g:-100}" -lt 15 ]; then q=$((q+1)); else q=0; fi; [ $q -ge 6 ] && break; sleep 0.5; done
  echo "$(date "+%F %T") in-guard quiet=$q $(uptime | sed "s/.*load/load/") $(memory_pressure -Q | grep percentage)" >> "$0.machine"
  exec "$@"' "$O/$label" env "${envs[@]+"${envs[@]}"}" "$BIN" "${STACK[@]}" "${extra[@]+"${extra[@]}"}" \
  --out "$O/$label.json" ${LOGITS:+--logits-out "$O/$label.logits.f32"} "$@" > "$O/$label.log" 2>&1
rc=$?
echo "${envs[*]+"${envs[*]}"} $*" > "$O/$label.arm"
[ $rc = 0 ] || { echo "arm $label failed rc=$rc"; tail -5 "$O/$label.log"; exit $rc; }
python3 -I - "$O/$label.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
m = r.get('memory', {})
print(f"{sys.argv[1]}: prompt {r['prompt_tokens']} in {r['seconds_prefill']:.2f} s; step median {r['step_seconds_median']*1e3:.2f} ms "
      f"= {1 / r['step_seconds_median']:.2f} tok/s")
PY
[ -n "${LOGITS:-}" ] && (cd "$O" && shasum -a 256 "$label.logits.f32" | tee -a logits.sha256 | cut -c1-16)
