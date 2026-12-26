#!/bin/bash
while [ ! -s traj_s.npy ] || kill -0 $(cat traj.pid) 2>/dev/null; do sleep 3; done
for w in q s; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python pair.py $w > pair_$w.log 2>&1; done
for w in q s; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python seqmlp.py $w > seqm_$w.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python val20m.py $w > val20m_$w.log 2>&1; done
echo done > q1.done
