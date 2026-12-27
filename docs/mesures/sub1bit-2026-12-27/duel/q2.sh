#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
while kill -0 $(cat q1.pid) 2>/dev/null; do sleep 2; done
export NW=8; ./run.sh chk16 arm.py q one16 seen; ./run.sh chk8 arm.py q one8 seen; unset NW
mkdir -p windows/check8; mv windows/*one* windows/check8/
./run.sh levels_q levels.py q r3x1.0,r4x1.0,r5x1.0,r6x1.0
date > q2.done
