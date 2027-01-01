while pgrep -f "inject.py [s]|prof.py [b]" >/dev/null; do sleep 3; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python final.py q > final_q.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python chan.py q > chan_q.log 2>&1
for w in q s; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python chan2.py $w > chan2_$w.log 2>&1; done
