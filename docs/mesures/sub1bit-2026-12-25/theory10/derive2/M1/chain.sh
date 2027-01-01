#!/bin/zsh
while kill -0 $1 2>/dev/null; do sleep 2; done
PY=~/llvq-sub1bit-runs/venv/bin/python
nice -n 10 $PY -B gain_toy.py tensor > gain_tensor.log 2>&1
nice -n 10 $PY -B gain_toy.py predict > gain_predict.log 2>&1
nice -n 10 $PY -B pairs_toy.py flip > pairs_flip.log 2>&1
