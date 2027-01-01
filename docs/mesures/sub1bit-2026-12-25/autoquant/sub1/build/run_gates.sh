#!/bin/bash
# after HAND seed 0: its reading on the four lots, G-uniform on 4 blocks, then a short non-uniform build (coded bits against the account)
. "$(dirname "$0")/lock.sh"
mkdir -p $B/gate; HAND=$SUB1/hand/Z0_hand_s0
calm; take sub1-build-gates
grep -q "END rc=0 Z0_hand_s0" $SUB1/hand/launcher.log || { say "HAND seed 0 has not ended with rc 0"; exit 5; }
run $B/eval/HAND_s0.log $PY $B/eval_lots.py HAND_s0=$HAND; say "eval rc $?"
O=$B/gate/uniform4
run $O.log $PY $B/recipe_alloc.py --alloc $B/tables/uniform.json "${OPTS[@]}" --seed 0 --out $O --blocks 4 || exit 1
$PY $B/compare_recon.py $O $HAND 4 > $B/gate/uniform4.compare.txt; rc=$?; cat $B/gate/uniform4.compare.txt
[ $rc = 1 ] && exit 1
O=$B/gate/smoke_nu
run $O.log $PY $B/recipe_alloc.py --alloc $B/tables/nu_draw1.json "${OPTS[@]}" --seed 0 --out $O --blocks 4 --calib 8 --eval-windows 1; say "smoke rc $?"
