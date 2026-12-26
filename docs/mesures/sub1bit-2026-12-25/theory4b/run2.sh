while pgrep -f "run1[.]sh" >/dev/null; do sleep 3; done
for w in q s; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ledger2.py $w > ledger2_$w.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python readable.py $w > readable_$w.log 2>&1; done
