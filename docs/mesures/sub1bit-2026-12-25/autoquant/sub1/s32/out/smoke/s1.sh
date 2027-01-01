PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd "$(dirname "$0")/.."
C="nice -n 10 $PY price_out.py"; Z="--device cpu --threads 2"; B=../../build
$C price $Z --cal 3 --hold 1 --price 1 --stride 8 --dose 1 --blocks 26-27 --out smoke/p0.json > smoke/p0.log 2>&1
$C price $Z --cal 3 --hold 1 --price 1 --stride 8 --dose 1 --blocks 0-0 --out smoke/p1.json > smoke/p1.log 2>&1
$C rehearse $Z --cal 16 --hold 2 --price 4 --dose 1 --dose-tail-from 24 --tables $B/tables/uniform.json ../../prices/alloc_X.json ../../prices/alloc_S2.json ../../s3x/s3rob/S3_ROBUST.json ../../prices/alloc_S3.json ../../s3x/pilot/tables/S2vo.json ../../s3x/pilot/tables/PAIRvo.json ../../prices/alloc_S1.json --out smoke/gate.json > smoke/gate.log 2>&1
