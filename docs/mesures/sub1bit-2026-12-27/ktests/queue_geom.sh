#!/bin/bash
# queue_geom.sh: ID, its gate, then ROT, then SIGc. Stops at the first failure or if ID does not reproduce U to the printed digit.
cd $HOME/llvq-sub1bit-runs/ktests || exit 1
nice -n 10 ./k_geom2.sh ID > geo_ID.out 2>&1 || exit 2
grep -q "perplexity 35.667167 on 20 windows" ../GEO2ID_Q06_b1.0.log && grep -q "perplexity 35.667167 -> 27.717936 on" ../GEO2ID_Q06_b1.0_g512.log \
  && echo "PASS $(date)" > geo_gate.txt || { echo "FAIL $(date)" > geo_gate.txt; exit 3; }
nice -n 10 ./k_geom2.sh ROT > geo_ROT.out 2>&1 || exit 4
nice -n 10 ./k_geom2.sh SIGc > geo_SIGc.out 2>&1 || exit 5
