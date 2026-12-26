#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b/resp; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; export DEV=mps
for x in "rf.py" "s13.py" "pb3.py"; do nice -n 10 $PY $x s > ${x%.py}_s.log 2>&1 || exit 1; done
$PY pred3.py > numbers_s.txt 2>&1 && shasum -a 256 numbers_s.txt >> PREDICT.sha256 && date >> numbers_time.txt && nice -n 10 $PY jt3.py s > jt_s.log 2>&1
$PY pred3.py score > score_s.log 2>&1
