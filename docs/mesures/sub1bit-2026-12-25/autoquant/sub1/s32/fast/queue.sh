#!/bin/bash
# CPU runs, one after the other, after PID $1. Block 3 has the stored first position, blocks 0 and 1 do not.
cd "$(dirname "$0")" || exit 1; while kill -0 $1 2>/dev/null; do sleep 10; done
for m in mlp attn; do ./cpu.sh old t4/old $m 3 3 FAST_CALIB=4 FAST_PRICE=2; ./cpu.sh new t4/new $m 3 3 FAST_CALIB=4 FAST_PRICE=2 FAST_READ=old; done
# the real 128 calibration windows, against the stored prices; positions kept for H9
./cpu.sh new full/new mlp 0 1 FAST_PRICE=2 FAST_DUMP=1; ./cpu.sh new full/new attn 1 1 FAST_PRICE=2 FAST_DUMP=1
./cpu.sh old full/old mlp 1 1 FAST_PRICE=2
