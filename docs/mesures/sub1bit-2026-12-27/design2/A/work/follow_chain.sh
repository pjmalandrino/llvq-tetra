#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/design2/A/work
P=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 50949 2>/dev/null; do sleep 20; done
TAG=f nice -n 10 $P gap_mlp2.py 20 mix,mixd7 > f_mlp20.log 2>&1; echo "f mlp20 rc=$?" >> follow.done
MODEL=q17 nice -n 10 $P gap_mlp2.py 9 neurons,mix,mixd7,mix3 > q17_mlp9.log 2>&1; echo "q17 mlp9 rc=$?" >> follow.done
