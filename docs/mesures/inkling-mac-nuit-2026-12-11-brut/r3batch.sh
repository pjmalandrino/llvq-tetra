#!/bin/bash
# Clean read of the multi-row levers and top8_par, one guard hold a step, the in-model A/B first.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
export BIN=target/night/inkrun-r3
run() { l=$1; shift; echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/$l.machine
  $HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: $l" "$@" > $O/$l.log 2>&1; }
LOGITS=1 $O/arm.sh ab3 --n 385 --alternate none,flip_gu_r2,flip_gu_r2+flip_down_r2,flip_attn_r2,flip_attn_r4,flip_top8_par --alt-block 4 2>/dev/null
python3 $O/alt.py $O/ab3.json
s=$(shasum -a 256 $O/ab3.logits.f32 | cut -d' ' -f1); echo "$s  ab3.logits.f32" >> $O/logits.sha256; echo "ab3 logits $s"
run twin-top8 target/night/glue_tests3 --test-threads=1 top8_matches_route_with_ties; grep -E 'test result|panicked' $O/twin-top8.log
run twin-attnr4 target/night/attn_tests3 --test-threads=1 attn_r2_is_bit_exact --nocapture; grep -E 'attn_r2|test result|panicked' $O/twin-attnr4.log
run abench3 target/night/attn_tests3 --test-threads=1 attn_dense_kernel_bench --ignored --nocapture; grep -E 'us a visit|panicked' $O/abench3.log
run gbench3 target/night/glue_tests3 --test-threads=1 glue_launch_bench --ignored --nocapture; grep -E 'top8|panicked' $O/gbench3.log
