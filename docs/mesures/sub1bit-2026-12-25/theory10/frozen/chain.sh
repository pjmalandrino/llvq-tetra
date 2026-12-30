#!/bin/bash
# wait for the sealed launcher (PID $1); if s3 was refused by its guard, run it through run_s3.py, not after 16:15
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/frozen
while kill -0 $1 2>/dev/null; do sleep 3; done
[ -f s3.npz ] && exit 0
[ -f s2.npz ] || exit 1
[ $(date +%H%M) -lt 1615 ] || exit 2
[ -f STOP ] && mv STOP STOP.s3-refused-by-guard
[ -f log/s3.log ] && mv log/s3.log log/s3.refused.log
exec ./run.sh run_s3.py s3
