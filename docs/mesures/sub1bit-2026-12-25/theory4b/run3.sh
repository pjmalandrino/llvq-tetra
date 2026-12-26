while pgrep -f "sh run[2].sh" >/dev/null; do sleep 3; done
for r in "0 6" "7 13" "14 20" "21 27"; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python build17.py $r > build17_${r% *}.log 2>&1; done
for s in inject ledger2 readable; do nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python $s.py b > ${s}_b.log 2>&1; done
