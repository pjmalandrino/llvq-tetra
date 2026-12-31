#!/bin/bash
# eval_l4.sh NAME=CARD_DIR ...: the four lots (build/eval_lots.py) on card runs fetched from the bucket, after each stage,
# as run_train.sh reads its Mac arms. CARD_DIR is a local copy of hf://buckets/Pier-Jean/jobs-artifacts/<job name>, with
# blocks/recon included. Output: train/eval-l4/NAME_s0(.npz|.json) and NAME_s0_g2048(...). Takes the GPU lock (Mac GPU).
# Validation lots only: eval_lots.py refuses the test split and validation chunks 64 and after.
# Example: ./eval_l4.sh HANDL4=$C/sub1bit-stacked-channels-l4x1-c128-s0 S2L4=$C/sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2
. "$HOME/llvq-sub1bit-runs/autoquant/sub1/build/lock.sh"
[ $# -ge 1 ] || { echo "usage: eval_l4.sh NAME=CARD_DIR ..."; exit 2; }
T=$SUB1/train; OUT=$T/eval-l4; mkdir -p "$OUT"
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
ARGS=()
for a in "$@"; do
  n=${a%%=*}_s0; d=${a#*=}
  for f in blocks/recon blocks/sink blocks/log.txt global/recon global/sink global/log.txt SHA256SUMS; do
    [ -e "$d/$f" ] || { say "$d/$f missing"; exit 3; }
  done
  # the outputs equal what the job hashed on the card
  (cd "$d" && shasum -a 256 -c SHA256SUMS | grep -v ': OK$') && { say "$d: a file differs from SHA256SUMS"; exit 4; }
  # the global stage prints "A -> B on 20 windows"; the evaluator's gate wants "] perplexity B on 20 windows" (run_train.sh)
  sed -n 's/.*perplexity [0-9.]* -> \([0-9.]*\) on 20 windows.*/[gate] perplexity \1 on 20 windows/p' "$d/global/log.txt" | tail -1 > "$d/global.gate.log"
  [ -s "$d/global.gate.log" ] || { say "$d: no global perplexity line"; exit 5; }
  ARGS+=("$n=$d/blocks@$d/blocks/log.txt" "${n}_g2048=$d/global@$d/global.gate.log")
done
cd "$W" || exit 6
calm; take "sub1-eval-l4"
run "$OUT/eval-$(date +%H%M%S).log" "$PY" "$B/eval_lots.py" --out "$OUT" "${ARGS[@]}" || exit 1
