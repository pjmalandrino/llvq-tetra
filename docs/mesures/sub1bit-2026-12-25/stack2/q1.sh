#!/bin/bash
. $HOME/llvq-sub1bit-runs/stack2/lib.sh
job_ok() { $PY - "$1" "$2" "$3" <<'P'
import json,sys
p=json.load(open(sys.argv[1]))["after"]["ppl"]; r=float(sys.argv[2]); print("gate",p,"for",r); sys.exit(abs(p/r-1)>float(sys.argv[3]))
P
}
glob GATE_b0.5_g512 $R/CRK_b0.5_s0/recon || exit 1
job_ok $S/GATE_b0.5_g512/result.json 48.715545 0.005 || { echo GATE FAILED; exit 9; }
$PY $S/scale_down.py $R/CRK_b0.5_s0 $S/D05 1.10 && glob D05_g512 $S/D05/recon
block A_b0.5 0.5 $W/ops/sub1bit/recipe_floor.py --mlp-arm MID && glob A_b0.5_g512 $S/A_b0.5/recon
