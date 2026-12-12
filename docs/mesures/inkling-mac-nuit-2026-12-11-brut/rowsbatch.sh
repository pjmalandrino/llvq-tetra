#!/bin/bash
# Multi-row levers on pinned binaries, one guard hold a step, most valuable first: the in-model alternated A/B with
# its logits, the MoE call bench, the identity tests, the glue launch bench.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
T=target/night/decode_kernels_rows; A=target/night/attn_tests_rows
export BIN=target/night/inkrun-rows
run() { l=$1; shift; echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/$l.machine
  $HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: $l" "$@" > $O/$l.log 2>&1; }
LOGITS=1 $O/arm.sh abrows --n 257 --alternate none,flip_gu_r4+flip_down_r4,flip_gu_r2+flip_down_r2,flip_attn_r2,flip_attn_r2+flip_gu_r4+flip_down_r4 --alt-block 4 2>/dev/null
python3 $O/alt.py $O/abrows.json
s=$(shasum -a 256 $O/abrows.logits.f32 | cut -d' ' -f1); echo "$s  abrows.logits.f32" >> $O/logits.sha256
echo "abrows logits $s (ref257 acc472f20aea922d4...)"
run kbench-rows $T --test-threads=1 decode_variants_kernel_bench --ignored --nocapture; grep -E 'whole call|panicked' $O/kbench-rows.log
run twin-rows $T --test-threads=1 decode_variants_are_one_row; grep -E 'test result|panicked' $O/twin-rows.log
run twin-attnr2 $A --test-threads=1 attn_r2_is_bit_exact --nocapture; grep -E 'attn_r2|test result|panicked' $O/twin-attnr2.log
run gbench target/night/glue_tests --test-threads=1 glue_launch_bench --ignored --nocapture; grep -E 'glue |panicked' $O/gbench.log
