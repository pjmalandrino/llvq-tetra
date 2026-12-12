#!/bin/bash
# The night's kept levers together against all off, at a 32-token prompt and at a 2,048-token prompt. Class A set K,
# then K with attn_q8 (class B); the int8 copy is built in both runs (LLVQ_NIGHT_ATTN_Q8=1) and read only on its flip.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
export BIN=target/night/inkrun-r4
K=flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2+flip_glue_unroll
$O/arm.sh ab6 ENV=LLVQ_NIGHT_ATTN_Q8=1 --n 385 --alternate none,$K,$K+flip_attn_q8 --alt-block 4 2>/dev/null; python3 $O/alt.py $O/ab6.json
$O/arm.sh ab7 ENV=LLVQ_NIGHT_ATTN_Q8=1 --tokens $HOME/llvq-inkling-mini/lot2-d/wikitext_w0_2048.json --prompt-key ids --n 257 --alternate none,$K,$K+flip_attn_q8 --alt-block 4 2>/dev/null; python3 $O/alt.py $O/ab7.json
for r in ab6 ab7; do python3 -c "
import json,sys;d=json.load(open('$O/'+sys.argv[1]+'.json'));print(sys.argv[1], {k:round(v['used']/1e9,3) for k,v in d['memory'].items()})" $r; done
