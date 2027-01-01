#!/bin/bash
# CPU dry run, 4 calibration + 2 price windows, 2 threads: the MLP ceiling at block 27, then attention at block 4 (stored first position, v+o 840)
cd "$(dirname "$0")"; export PRICE_TEST=4 PRICE_OUT=$PWD/smoke PRICE_DEV=cpu
for a in "mlp 27 27" "attn 4 4"; do nice -n 10 $1 price_menu.py $a > "smoke/${a// /_}.txt" 2>&1; echo "$(date +%T) $a rc=$?"; done
