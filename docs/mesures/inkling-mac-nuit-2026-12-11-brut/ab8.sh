#!/bin/bash
# scores_unroll on top of the class A set K, at a 2,048-token prompt (where the scores read the most keys).
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
K=flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2+flip_glue_unroll
BIN=target/night/inkrun-su LOGITS=1 $O/arm.sh ab8 --tokens $HOME/llvq-inkling-mini/lot2-d/wikitext_w0_2048.json --prompt-key ids --n 257 --alternate none,$K,$K+flip_scores_unroll --alt-block 4 2>/dev/null; python3 $O/alt.py $O/ab8.json
BIN=target/night/inkrun-su LOGITS=1 $O/arm.sh ref8 --tokens $HOME/llvq-inkling-mini/lot2-d/wikitext_w0_2048.json --prompt-key ids --n 257 --alternate none 2>/dev/null
shasum -a 256 $O/ab8.logits.f32 $O/ref8.logits.f32
