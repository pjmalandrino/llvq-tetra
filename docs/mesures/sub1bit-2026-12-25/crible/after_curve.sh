#!/bin/bash
# After the curve: the channel arm at 1.0 b/w (pair of rcurve.sh 1.0 0), then the map of SmolLM2-360M.
R=$HOME/llvq-sub1bit-runs
$R/rcurve_ch.sh 1.0 0; echo "$(date '+%F %T') rcurve_ch 1.0 rc=$?"; grep -h "perplexity" $R/CH_b1.0_s0_g512.log | tail -1 | cut -c1-160
bash $R/map_smol.sh; echo "$(date '+%F %T') map_smol rc=$?"
