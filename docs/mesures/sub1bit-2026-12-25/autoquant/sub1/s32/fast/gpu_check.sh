#!/bin/bash
# GPU timing check of the price pass, old path against new, block 3, attention and MLP cells, real 128 calibration and 16 price windows.
# Not started by its author. Expected 11 to 13 min; the last step is skipped if 720 s are already spent.
# Reads WikiText-2 train only. Writes only in gpu/ beside this file.
cd "$(dirname "$0")" || exit 1; source ../../build/lock.sh; D=$HOME/llvq-sub1bit-runs/autoquant/sub1/s32/fast; cd "$D" || exit 1
shasum -a 256 -c SEAL.sha256 || exit 2; [ -e gpu ] && { echo "gpu/ exists: move it first"; exit 3; }; mkdir -p gpu/old gpu/new gpu/both; export PRICE_DEV=mps HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
calm; take s32-fast
left() { [ $(( $(date +%s) - T0 )) -lt $1 ] || { say "no time left for $2"; return 1; }; }
# 1. the new cells: they must equal the old path bit for bit
export FAST_OUT=$D/gpu/new CODER_THREADS=10 TORCH_THREADS=4;  run gpu/new/log_mlp.txt $PY s1_fast.py mlp 3 3;  run gpu/new/log_attn.txt $PY s1_fast.py attn 3 3
# 2. prices/s1.py itself
export FAST_OUT=$D/gpu/old CODER_THREADS=4;   left 500 "old mlp" && run gpu/old/log_mlp.txt $PY old.py mlp 3 3;    left 650 "old attn" && run gpu/old/log_attn.txt $PY old.py attn 3 3
# 3. the two new processes side by side, as a full pass would run
export FAST_OUT=$D/gpu/both CODER_THREADS=10
left 720 "side by side" && { nice -n 15 $PY s1_fast.py mlp 3 3 > gpu/both/log_mlp.txt 2>&1 & M=$!; trap '[ -n "$CHILD" ] && kill $CHILD; kill $M 2>/dev/null; exit 143' TERM INT; run gpu/both/log_attn.txt $PY s1_fast.py attn 3 3; wait $M; say "side by side rc $?"; }
release
$PY compare.py gpu/old gpu/new; $PY compare.py stored gpu/new; $PY compare.py gpu/new gpu/both; grep -h block gpu/*/log_*.txt | cut -c1-400
