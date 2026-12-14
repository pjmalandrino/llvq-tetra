#!/bin/bash
# prod_unroll on top of the class A set K (with scores_unroll), 32-token prompt; then the all-off run of the same
# length for the identity.
cd "$(dirname "$0")/../../.."
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
K=flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2+flip_glue_unroll+flip_scores_unroll
BIN=target/night/inkrun-pu LOGITS=1 $O/arm.sh ab9 --n 513 --alternate none,$K,$K+flip_prod_unroll --alt-block 4 2>/dev/null; python3 $O/alt.py $O/ab9.json
python3 -c "
import json,statistics as S;t=json.load(open('$O/ab9.json'))['alternation']['median_step_seconds']
r=[x[2]/x[1] for x in t];print('prod_unroll vs K: ratio %.4f [%.4f, %.4f], faster %d/%d, delta %.3f ms'%(S.median(r),min(r),max(r),sum(v<1 for v in r),len(r),S.median([(x[2]-x[1])*1e3 for x in t])))"
shasum -a 256 $O/ab9.logits.f32 $O/ref513.logits.f32 2>/dev/null || shasum -a 256 $O/ab9.logits.f32
