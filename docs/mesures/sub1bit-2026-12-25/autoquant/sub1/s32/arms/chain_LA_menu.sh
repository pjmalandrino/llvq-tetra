#!/bin/bash
# chain_LA_menu.sh PID: waits for the S3MENU launcher (that PID) to end, then runs the look-ahead pass on the built arm if its reading exists.
S=$HOME/llvq-sub1bit-runs/autoquant/sub1
while kill -0 "$1" 2>/dev/null; do sleep 10; done
echo "$(date '+%F %T') launcher $1 ended"
[ -e $S/build/eval/S3MENU_s0.json ] || { echo "no reading of S3MENU: the pass is not started"; exit 3; }
cd $S/s32/seq && exec bash $S/s32/seq/run_readjust.sh S3MENU_LA_s0 $S/build/arms/S3MENU_s0
