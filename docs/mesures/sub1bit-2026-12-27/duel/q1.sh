#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
./run.sh gate_i_rtn3 gate.py i rtn3 i_rtn3
./run.sh g3s0_i_c4 gq.py i g3s0 w/i_g3s0_c4 0 128 cache/c4_i.pt
./run.sh gate_i_c4 gate.py i w/i_g3s0_c4 i_seq_c4
rm -rf w/i_g3s0_c4
./run.sh g3s0_q_gate gq.py q g3s0 w/q_g3s0_gate 0 128
./run.sh gate_q gate.py q w/q_g3s0_gate q_seq_wt2
rm -rf w/q_g3s0_gate w/i_g3s0_gate
date > q1.done
