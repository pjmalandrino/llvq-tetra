#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/rot
while kill -0 $(cat stageE.pid) 2>/dev/null; do sleep 3; done
W=s ./run4.sh draws_s_r3 rote_draws.py r3 +R1c,-R1c,+R1d,-R1d,+R1e,-R1e,+R1f,-R1f,+R1g,-R1g,+R1h,-R1h mlp
date > draws.done
