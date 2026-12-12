#!/bin/bash
# int8 attention served alone (LLVQ_NIGHT_ATTN_Q8=only: the BF16 rows and wo dropped, the prefill widened from int8):
# the KL text against the served path, then a 2,048-token prompt for the memory and the decode step.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut; S=/private/tmp/claude-501/s/606012945781/scratchpad/q8
export BIN=target/night/inkrun-q8only
$O/arm.sh kl3-q8only ENV=LLVQ_NIGHT_ATTN_Q8=only --tokens $O/kl-text-400.json --prompt-key ids --score-from 64 --nll-out $O/kl3-q8only.nll.json --logits-out $S/kl3-q8only.f32 --alternate none 2>/dev/null
python3 $O/kl.py $S/kl-none.f32 $S/kl3-q8only.f32 | tee $O/kl3-q8only.txt
$O/arm.sh q8only2048 ENV=LLVQ_NIGHT_ATTN_Q8=only --tokens $HOME/llvq-inkling-mini/lot2-d/wikitext_w0_2048.json --prompt-key ids --n 129 --alternate none --alt-block 4 2>/dev/null
python3 -c "
import json;d=json.load(open('$O/q8only2048.json'));print('memory', {k:round(v['used']/1e9,3) for k,v in d['memory'].items()}); print('step median ms', round(d['step_seconds_median']*1e3,2))"
