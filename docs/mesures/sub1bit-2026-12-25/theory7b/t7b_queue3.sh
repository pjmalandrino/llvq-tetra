#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b; while kill -0 $(cat t7b_queue2.pid) 2>/dev/null; do sleep 5; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python w5.py > w5.log 2>&1
