#!/bin/zsh
while pgrep -f "chain.sh [0-9]|M1.*chain2.sh|chain2.sh|square_toy.py" >/dev/null; do sleep 2; done
nice -n 10 ~/llvq-sub1bit-runs/venv/bin/python -B swap_toy.py > swap_toy.txt 2>&1
