#!/bin/bash
# launch_price.sh: the OUT price on the Mac GPU, then the candidate tables and the sealed rule. Started by the main session only.
# Blocks 0 to 2 take the scaled S3 price: HYPOTHESES-3.md, the surrogate failed there. Writes run/auto.json, run/auto_P1.npz (and _P2), run/tables/{OUT1,MM4,OUT2}.json, run/price.log. Refuses to overwrite.
H="$(cd "$(dirname "$0")" && pwd)"; . "$H/../../build/lock.sh"
cd "$H" || exit 2; shasum -a 256 -c SEAL.sha256 || { say "seal broken: stop"; exit 3; }
[ -e run/auto.json ] && { say "run/auto.json exists: stop"; exit 4; }
mkdir -p run; calm; take s32-out-price
run run/price.log $PY price_out.py auto --device mps --threads 4 --cal 20 --hold 4 --price 12 --stride 4 --follow 1 --blocks 3-27 --budget ${BUDGET:-1500} --out run/auto.json || { tail -5 run/price.log; exit 1; }
grep -A99 "SEALED RULE" run/price.log
