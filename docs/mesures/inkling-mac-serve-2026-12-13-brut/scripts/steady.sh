#!/bin/zsh
# usage: steady.sh <bindir> <label> [extra inkverify args]
set -u
B=$1; L=$2; shift 2
S=/private/tmp/claude-501/s/606012945781/scratchpad/mac1213
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3
O=$W/docs/mesures/inkling-mac-serve-2026-12-13-brut/steady
mkdir -p $O
L1=$(uptime | sed -E "s/.*load averages?: ([0-9.]+).*/\1/")
if [ "${FORCE_LOAD:-0}" != 1 ] && [ $(echo "$L1 > 8" | bc) = 1 ]; then echo "steady $L: load $L1 above 8, not run"; exit 3; fi
(date; uptime; memory_pressure -Q | tail -1) > $O/$L.machine
cd $W
LLVQ_THREADS=12 $B/inkverify steady --model $M/inkling.json --context $W/docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json \
  --ctx 500 --rows 2,4 --calls 24 --rounds 5 --level 2 --rows-kernels on --wide-rows on --moe-r2 on --phases on \
  --out $O/$L.json "$@" 2> $O/$L.log
echo "steady $L rc=$?"; grep -E "^phases|median|s1|h4|h2" $O/$L.log | tail -12
