#!/bin/bash
# Levers x_perm and down_r2 on the pinned test binary target/night/decode_kernels_r2: the twins, then the bench.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
B=target/night/decode_kernels_r2
echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/twin-r2.machine
$HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: twin-r2" $B --test-threads=1 decode_variants_are_one_row > $O/twin-r2.log 2>&1
grep -E 'test result|panicked' $O/twin-r2.log
echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/kbench-r2.machine
$HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: kbench-r2" $B --test-threads=1 decode_variants_kernel_bench --ignored --nocapture > $O/kbench-r2.log 2>&1
grep -E ' us|panicked' $O/kbench-r2.log
