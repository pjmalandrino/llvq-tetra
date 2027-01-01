#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
./run.sh hyb hyb.py q; ./run.sh predT_gptqh8 pred.py q T gptqh8; ./run.sh lawF lawF.py q T gptqh8; ./run.sh surr surr_h.py q T gptqh8; ./run.sh lawK lawK_h.py q T gptqh8; echo done > q4.done
