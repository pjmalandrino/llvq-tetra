#!/bin/bash
while kill -0 97977 2>/dev/null; do sleep 2; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python val20m.py q > val20m_q.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python seqno0.py > seqno0.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python pair.py s > pair_s.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python decod.py s > decod_s.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python decod.py q > decod_q.log 2>&1
echo done > q3.done
