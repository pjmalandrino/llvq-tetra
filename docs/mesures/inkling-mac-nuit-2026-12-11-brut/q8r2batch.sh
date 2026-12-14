#!/bin/bash
# Lever attn_q8, two rows a simdgroup (pinned target/night/inkrun-q8r2): the bandwidth yardstick and the attention
# kernel bench, the int8 arm's logits on the KL text (must equal the one-row form's), then the decode A/B.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut; S=/private/tmp/claude-501/s/606012945781/scratchpad/q8
export BIN=target/night/inkrun-q8r2
for t in stream_bandwidth attn_dense_kernel_bench; do
  echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/abench2-$t.machine
  LLVQ_NIGHT_ATTN_Q8=1 $HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: $t" target/night/attn_bench2 --test-threads=1 $t --ignored --nocapture > $O/abench2-$t.log 2>&1
  grep -E 'GB/s|panicked' $O/abench2-$t.log
done
$O/arm.sh kl2-flip_attn_q8 ENV=LLVQ_NIGHT_ATTN_Q8=1 --tokens $O/kl-text-400.json --prompt-key ids --score-from 64 --nll-out $O/kl2-flip_attn_q8.nll.json --logits-out $S/kl2-flip_attn_q8.f32 --alternate flip_attn_q8 2>/dev/null
shasum -a 256 $S/kl-flip_attn_q8.f32 $S/kl2-flip_attn_q8.f32 | tee $O/kl2-sha.txt
$O/arm.sh abq8r2 ENV=LLVQ_NIGHT_ATTN_Q8=1 --n 257 --alternate none,flip_attn_q8 --alt-block 4 2>/dev/null; python3 $O/alt.py $O/abq8r2.json
cat $O/abq8r2.machine
