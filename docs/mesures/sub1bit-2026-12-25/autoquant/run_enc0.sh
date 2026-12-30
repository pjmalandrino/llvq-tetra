#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/autoquant; PY=../venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
nice -n 10 $PY encode.py hess 0 > log/hess0.log 2>&1 && nice -n 10 $PY encode.py enc 0 > log/enc0.log 2>&1; echo "rc=$? $(date)" >> log/enc0.log
