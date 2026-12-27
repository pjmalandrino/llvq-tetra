#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory9/compose/calc
while [ ! -e q4.done ]; do sleep 2; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python bias.py q:4 q:3 > bias_q.log 2>&1
date > q5.done
