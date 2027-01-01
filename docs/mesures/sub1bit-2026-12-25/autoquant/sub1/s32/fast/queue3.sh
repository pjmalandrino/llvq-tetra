#!/bin/bash
# the final s1_fast.py, real 128 calibration windows, against full/old
cd "$(dirname "$0")" || exit 1; ./cpu.sh new full/final mlp 1 1 FAST_PRICE=2; ./cpu.sh new full/final attn 1 1 FAST_PRICE=2 FAST_QK=2
