#!/bin/zsh
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213
LLVQ_THREADS=12 $1 xident --level 2 --rows-kernels on --wide-rows on --moe-r2 on --moe-shared on --model /Users/pjmalandrino/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3/inkling.json --context /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213/docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json --out $2.json --ctxs 0:500,0:8190 --rows 2,4,8 2> $2.log
echo "xident shared rc=$? $(tail -1 $2.log)"
