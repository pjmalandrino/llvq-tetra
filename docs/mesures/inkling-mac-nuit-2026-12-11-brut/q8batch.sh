#!/bin/bash
# Lever attn_q8 on the pinned binary target/night/inkrun-q8: KL on 336 teacher-forced positions, the attention
# kernel bench, then the alternated decode A/B.
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-nuit
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut; S=/private/tmp/claude-501/s/606012945781/scratchpad/q8
export BIN=target/night/inkrun-q8
for arm in none flip_attn_q8; do
  $O/arm.sh kl-$arm ENV=LLVQ_NIGHT_ATTN_Q8=1 --tokens $O/kl-text-400.json --prompt-key ids --score-from 64 --nll-out $O/kl-$arm.nll.json --logits-out $S/kl-$arm.f32 --alternate $arm
  grep -E 'sha256|scored' $O/kl-$arm.log
done
python3 $O/kl.py $S/kl-none.f32 $S/kl-flip_attn_q8.f32 | tee $O/kl-attn_q8.txt
uptime
echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/')" > $O/abench-q8.machine
LLVQ_NIGHT_ATTN_Q8=1 $HOME/.llvq-guard/heavy.sh "inkling-mac-nuit: attn bench" target/night/attn_bench --test-threads=1 attn_dense_kernel_bench --ignored --nocapture > $O/abench-q8.log 2>&1
grep -E 'us a visit' $O/abench-q8.log
$O/arm.sh abq8 ENV=LLVQ_NIGHT_ATTN_Q8=1 --n 257 --alternate none,flip_attn_q8 --alt-block 4 && python3 $O/alt.py $O/abq8.json
grep -E 'int8|sha256' $O/abq8.log | head -3; cat $O/abq8.machine
