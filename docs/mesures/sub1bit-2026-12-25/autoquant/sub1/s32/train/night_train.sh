#!/bin/bash
# night_train.sh: the Mac reference of step 2 read on the four lots, then S3ROB with the Mac training. Each launcher takes the GPU lock itself.
T=$HOME/llvq-sub1bit-runs/autoquant/sub1/train; D=$HOME/llvq-sub1bit-runs/autoquant/sub1/s32/train
echo "$(date '+%F %T') ref start"; bash $T/run_ref.sh; echo "$(date '+%F %T') ref rc=$?"
echo "$(date '+%F %T') train start"; bash $T/run_train.sh S3ROB $D/S3_ROBUST.json 0; echo "$(date '+%F %T') train rc=$?"
