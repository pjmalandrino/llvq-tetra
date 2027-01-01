while kill -0 $1 2>/dev/null; do sleep 3; done
for w in q s; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python chan2.py $w > chan2_$w.log 2>&1; done
for w in q s; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ledger2.py $w > ledger2_$w.log 2>&1; nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python readable.py $w > readable_$w.log 2>&1; done
for r in "0 6" "7 13" "14 20" "21 27"; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python build17.py $r > build17_${r% *}.log 2>&1; done
for s in inject ledger2 readable; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python $s.py b > ${s}_b.log 2>&1; done
