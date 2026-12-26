#!/bin/bash
while kill -0 96713 2>/dev/null; do sleep 2; done
for w in s q; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python seqmlp.py $w > seqm_$w.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python val20m.py $w > val20m_$w.log 2>&1; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python decod.py s > decod_s.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python decod.py q > decod_q.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python pair.py s > pair_s.log 2>&1
echo done > q2.done
