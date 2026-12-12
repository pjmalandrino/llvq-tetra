#!/bin/bash
# The final read of the night: every kept class A lever (K) and K with attn_q8 against all off, at a 32-token and a
# 2,048-token prompt. The int8 copy is built in both runs and read only on its flip. Two holds of the guard.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
export BIN=target/night/inkrun-pu
K=flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2+flip_glue_unroll+flip_scores_unroll
case "$1" in
  32) $O/arm.sh final32${2:-} ENV=LLVQ_NIGHT_ATTN_Q8=1 --n 513 --alternate none,$K,$K+flip_attn_q8 --alt-block 4 2>/dev/null; python3 $O/alt.py $O/final32${2:-}.json ;;
  2048) $O/arm.sh final2048 ENV=LLVQ_NIGHT_ATTN_Q8=1 --tokens $HOME/llvq-inkling-mini/lot2-d/wikitext_w0_2048.json --prompt-key ids --n 385 --alternate none,$K,$K+flip_attn_q8 --alt-block 4 2>/dev/null; python3 $O/alt.py $O/final2048.json ;;
esac
