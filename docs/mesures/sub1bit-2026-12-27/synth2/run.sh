#!/bin/bash
# usage: run.sh logname script args... ; niced
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; L=log/$1.log; shift; date >> $L; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python "$@" >> $L 2>&1; echo "rc=$? $(date)" >> $L
