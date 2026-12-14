#!/bin/zsh
# Identity gates of the merge, one guard hold: xident, the night's twins, inkrun logits against ref257.
set -u
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-integ
cd $W
B=/private/tmp/claude-501/s/606012945781/scratchpad/integ
O=docs/mesures/inkling-recopie-mac-2026-12-12-brut/gates
mkdir -p $O
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3
C=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-brouillon/docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json
(date; uptime; memory_pressure -Q | tail -1) > $O/gates.machine
$B/inkverify xident --level 2 --rows-kernels on --wide-rows on --moe-r2 on --model $M/inkling.json --context $C --out $O/xident-integ.json --ctxs 0:500,0:8190 --rows 2,4,8 2> $O/xident-integ.log
echo "xident rc=$? $(tail -1 $O/xident-integ.log)"
for t in inkling_attn_dense inkling_attn_scores inkling_glue inkling_decode_kernels; do
  exe=$(ls -t target/release/deps/${t}-* | grep -v '\.d$' | head -1)
  $exe > $O/twins-$t.log 2>&1
  echo "$t rc=$? $(grep 'test result' $O/twins-$t.log)"
done
$B/inkrun --config $M/config.json --checkpoint $M/model.safetensors --layers $M/layers --device metal \
  --require-layers 24 --glue fused --attn fused+scores --head int4 --head-table $M/tables/unembed.q4g64.llvqraw \
  --embed-tables $M/tables --kv-window bounded=1024 --attn-chunk 128 --prefill-chunk 512 \
  --tokens $HOME/llvq-inkling-mini/lot4-coord/tokens.json --n 257 \
  --alternate none,flip_gu_dev+flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2+flip_glue_unroll+flip_scores_unroll --alt-block 4 \
  --out $O/abinteg257.json --logits-out $B/abinteg257.logits.f32 > $O/abinteg257.log 2>&1
echo "inkrun rc=$? sha $(shasum -a 256 $B/abinteg257.logits.f32 | cut -c1-16) want acc472f20aea922d"
date
