#!/bin/zsh
# inkrun in the served form on one held-out prompt, 200 greedy tokens: its text against the server's.
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3
O=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213/docs/mesures/inkling-mac-serve-2026-12-13-brut/xcheck
mkdir -p $O; cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213
LLVQ_THREADS=12 $1 --config $M/config.json --checkpoint $M/model.safetensors --layers $M/layers --device metal   --require-layers 24 --glue fused --attn fused+scores --head int4 --head-table $M/tables/unembed.q4g64.llvqraw   --embed-tables $M/tables --kv-window bounded=1024 --attn-chunk 128 --prefill-chunk 512   --tokens /private/tmp/claude-501/s/606012945781/scratchpad/mac1213/xcheck-mtbench-084.json --n 200 --out $O/inkrun-mtbench-084.json > $O/inkrun-mtbench-084.log 2>&1
echo "inkrun rc=$?"; head -1 $O/inkrun-mtbench-084.log
