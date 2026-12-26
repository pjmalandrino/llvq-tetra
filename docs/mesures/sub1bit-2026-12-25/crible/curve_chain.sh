#!/bin/bash
# The trained points of the curve, one after the other on the Mac GPU. Refuses if the prediction file changed.
R=$HOME/llvq-sub1bit-runs
want=$(cat $R/crible/PREDICTION-q06.sha256); got=$(shasum -a 256 $R/crible/PREDICTION-q06.md | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "prediction file changed"; exit 9; }
for b in "$@"; do $R/rcurve.sh $b 0; echo "$(date '+%F %T') rcurve $b rc=$?"; grep -h "perplexity" $R/CR_b${b}_s0_g512.log | tail -1 | cut -c1-160; done
