#!/bin/bash
# wait for re-A to end, stop my own launcher (its PID in $1), start the addendum's stages
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/curv
while kill -0 $1 2>/dev/null && ! grep -q "stage re-A" gpu_seconds.txt; do sleep .5; done
kill $1 2>/dev/null; sleep 3; for c in $(pgrep -f "main.py ra20-A"); do kill $c; done; sleep 3
[ -f STOP ] && exit 1
exec ./run.sh main_b.py rw-A rd-A ra20-A
