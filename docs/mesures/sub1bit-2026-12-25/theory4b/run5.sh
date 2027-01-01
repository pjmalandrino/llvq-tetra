while kill -0 $1 2>/dev/null; do sleep 3; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python final.py b > final_b.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python chan2.py b > chan2_b.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ret.py b > ret_b.log 2>&1
