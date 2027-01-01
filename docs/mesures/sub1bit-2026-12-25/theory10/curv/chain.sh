#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/curv
while kill -0 $1 2>/dev/null; do sleep 5; done
exec ./run.sh main_c.py rk-A
