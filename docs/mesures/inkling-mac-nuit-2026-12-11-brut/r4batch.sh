#!/bin/bash
# After the fmt repair: identity tests on the rebuilt binaries, then glue_unroll and the kept levers together.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
export BIN=target/night/inkrun-r4
run() { l=$1; shift; echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/$l.machine
  $HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: $l" "$@" > $O/$l.log 2>&1; }
run twin4-glue target/night/glue_tests4 --test-threads=1 split_is_bit_exact top8_matches bar_merged; grep -E 'test result|panicked' $O/twin4-glue.log
run twin4-moe target/night/decode_kernels4 --test-threads=1 decode_variants_are_one_row; grep -E 'test result|panicked' $O/twin4-moe.log
run twin4-attn target/night/attn_tests4 --test-threads=1 attn_r2_is_bit_exact; grep -E 'test result|panicked' $O/twin4-attn.log
K=flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2
LOGITS=1 $O/arm.sh ab4 --n 385 --alternate none,flip_glue_unroll,$K,$K+flip_glue_unroll --alt-block 4 2>/dev/null
python3 $O/alt.py $O/ab4.json
s=$(shasum -a 256 $O/ab4.logits.f32 | cut -d' ' -f1); echo "$s  ab4.logits.f32" >> $O/logits.sha256; echo "ab4 logits $s (ref385 fff1c1a8...)"
