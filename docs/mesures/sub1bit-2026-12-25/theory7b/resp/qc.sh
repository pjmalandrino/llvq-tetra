#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b/resp; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; export DEV=mps
while kill -0 $(cat qb.pid) 2>/dev/null; do sleep 5; done
grep -q "^\[.*mirror S'" pb_p.log || exit 3
$PY fit.py p > numbers_p.txt 2>&1 && shasum -a 256 numbers_p.txt >> PREDICT.sha256 && date >> numbers_time.txt && nice -n 10 $PY jt.py p > jt_p.log 2>&1
