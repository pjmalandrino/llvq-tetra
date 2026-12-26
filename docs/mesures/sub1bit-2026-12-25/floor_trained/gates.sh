#!/bin/bash
# gates.sh: REF through the wrapper against recipe.py (2 blocks, S = 1), then each arm on 3 blocks (S = 2) and the global stage on its output
. $HOME/llvq-sub1bit-runs/floor_trained/env.sh; G=$R/floor_trained
export S=1
run ref_recipe $G/smoke.py $Q $SMALL --bpw 1.0 --product-word 48 --blocks 2 --out $G/ref_recipe
run ref_wrapper $G/smoke.py --mlp-arm REF $Q $SMALL --bpw 1.0 --product-word 48 --blocks 2 --out $G/ref_wrapper
$PY $R/recipe/same.py $G/ref_recipe $G/ref_wrapper > $G/ref_same.log 2>&1
export S=2
for a in S3 ALL1 MID S2; do
  run g_$a $G/smoke.py --mlp-arm $a $Q $SMALL --bpw 1.0 --product-word 48 --blocks 3 --out $G/g_$a
  run g_${a}_global $R/ideas/sink/sink_global.py --model Qwen/Qwen3-0.6B-Base --device cpu --cache $R/cache --threads 4 --seed 0 --eval-windows 1 --eval-split validation --save-recon --windows 64 --holdout 8 --steps 2 --log-every 1 --out $G/g_${a}_global --recon $G/g_$a/recon
done
run rule_S3 ops/sub1bit/recipe_floor.py --mlp-arm S3 $Q $SMALL --bpw 1.0 --product-word 48 --plan-only --out $G/rule_S3
