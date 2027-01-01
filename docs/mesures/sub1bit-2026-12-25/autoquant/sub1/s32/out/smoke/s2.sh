# waits for the 7th arm, stops the 8th (S1 has no lot F reading), then the restore check
cd "$(dirname "$0")/.."; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 37190 2>/dev/null && ! grep -q "REHEARSED PAIRvo" smoke/gate.log; do sleep 10; done
kill $(pgrep -P 37190); 
nice -n 10 $PY price_out.py restore --device cpu --threads 2 --cal 12 --hold 2 --price 3 --stride 4 --dose 1 --dose-tail-from 24 --out smoke/restore.json > smoke/restore.log 2>&1
