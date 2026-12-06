#!/bin/bash
# The size ladder of Inkling 2 Mini (curve.py), as two queues that share the heavy-job lock.
#
#   ops/inkling/run_curve.sh ours      # teacher, int4 layers, the 28 single-layer arms on two windows, the order, our rungs
#   ops/inkling/run_curve.sh rivals    # each unsloth file: download, map, read whole, delete
#
# Every heavy step goes through ~/.llvq-guard/heavy.sh, with a pause after it so the other queue can take the lock.
# Both queues can be run again after a kill: a window already written is skipped.
set -uo pipefail
cd "$(dirname "$0")"
export INKLING_THREADS="${INKLING_THREADS:-4}"
D="${INKLING_DATA:-$HOME/llvq-inkling-mini}"
heavy() { ~/.llvq-guard/heavy.sh "inkling-courbe: $1" "${@:2}"; }
say() { echo "$(date '+%F %T') $*"; }

if [ "${1:-}" = ours ]; then
  for step in teacher int4 explore; do
    say "$step"; heavy "$step" uv run -q curve.py "$step" || { say "$step FAILED"; exit 1; }
    sleep 45
  done
  [ -f "$D/curve/order.json" ] || uv run -q curve.py order || exit 1
  names=($(INKLING_THREADS=2 uv run -q curve.py facing))
  for ((i = 0; i < ${#names[@]}; i += 5)); do
    chunk=("${names[@]:i:5}")
    say "ladder ${chunk[*]}"
    heavy "ladder ${chunk[*]}" uv run -q curve.py ladder "${chunk[@]}" || { say "ladder FAILED"; exit 1; }
    sleep 45
  done
  say "ours done"
elif [ "${1:-}" = rivals ]; then
  shift
  rungs=("$@"); [ ${#rungs[@]} -eq 0 ] && rungs=(UD-IQ1_S UD-IQ1_M UD-IQ3_XXS UD-Q3_K_XL UD-IQ4_XS UD-Q4_K_M UD-Q4_K_XL UD-Q8_K_XL)
  mkdir -p "$D/gguf"
  for r in "${rungs[@]}"; do
    f="Inkling-2-Mini-$r.gguf"
    if [ "$(ls "$D/curve/arms/rival_$r"/w*.json 2>/dev/null | wc -l)" -eq 8 ]; then say "$r already read"; continue; fi
    say "$r download"
    HF_HUB_OFFLINE=0 hf download unsloth/Inkling-2-Mini-GGUF "$f" --local-dir "$D/gguf" >/dev/null || { say "$r download FAILED"; continue; }
    ls -l "$D/gguf/$f"; shasum -a 256 "$D/gguf/$f"
    say "$r map"; heavy "$r map" uv run -q ggufmap.py verify "$D/gguf/$f" || { say "$r map FAILED"; continue; }
    sleep 20
    while [ ! -f "$D/curve/teacher_check.json" ]; do sleep 30; done
    say "$r read"; heavy "$r read" uv run -q curve.py rival "$r" || { say "$r read FAILED"; continue; }
    rm -f "$D/gguf/$f"   # the download cache stays: another queue may be writing into it
    say "$r done"
    sleep 20
  done
  say "rivals done"
else
  echo "usage: run_curve.sh ours | rivals [RUNG...]"; exit 2
fi
