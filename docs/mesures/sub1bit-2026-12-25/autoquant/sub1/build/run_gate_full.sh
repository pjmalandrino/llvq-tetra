#!/bin/bash
# G-uniform, full form: 28 blocks from the uniform table against hand/Z0_hand_s0, tensor by tensor, and the same perplexity line
. "$(dirname "$0")/lock.sh"
O=$B/gate/uniform28; mkdir -p $B/gate; [ -e "$O" ] && { say "$O exists"; exit 4; }
calm; take sub1-uniform28
run $O.log $PY $B/recipe_alloc.py --alloc $B/tables/uniform.json "${OPTS[@]}" --seed 0 --out $O || exit 1
release
$PY $B/compare_recon.py $O $SUB1/hand/Z0_hand_s0 28 | tee $B/gate/uniform28.compare.txt; rc=${PIPESTATUS[0]}
grep -h "\] perplexity" $O.log $SUB1/hand/Z0_hand_s0.log
exit $rc
