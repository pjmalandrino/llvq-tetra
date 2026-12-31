#!/bin/bash
# second shard, blocks 16 to 27, under the GPU lock run1.sh holds. Same code as s1.py, its own scratch directory; the coder lock is shared, so one coder at a time over all four.
cd "$(dirname "$0")" || exit 1; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
[ "$(awk '{print $1; exit}' $HOME/llvq-sub1bit-runs/encoder-law/GPU-BUSY)" = "$1" ] || { echo "run1 does not hold the lock"; exit 1; }
nice -n 15 $PY s1b.py attn 16 27 >> logB_attn.txt 2>&1 & A=$!; nice -n 15 $PY s1b.py mlp 16 27 >> logB_mlp.txt 2>&1 & B=$!
trap 'kill $A $B 2>/dev/null; exit 143' TERM INT
echo "$(date '+%F %T') shard B: attention $A, MLP $B"; wait $A; echo "$(date '+%F %T') attention rc=$?"; wait $B; echo "$(date '+%F %T') MLP rc=$?"
