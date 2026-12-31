#!/bin/zsh
while pgrep -f "M1_dummy|chain.sh [0-9]" >/dev/null; do sleep 2; done
nice -n 10 ~/llvq-sub1bit-runs/venv/bin/python -B square_toy.py > square.txt 2>&1
