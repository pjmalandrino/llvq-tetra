#!/bin/bash
# run_readjust.sh NAME ARM_DIR [options of readjust.py]: second visit of a built arm, then the four lots. Output: arms/NAME(.log), eval/NAME.(npz|json)
. "$HOME/llvq-sub1bit-runs/autoquant/sub1/build/lock.sh"
[ $# -ge 2 ] || { echo "usage: run_readjust.sh NAME ARM_DIR [options]"; exit 2; }
S=$SUB1/s32/seq; n=$1; ARM=$2; shift 2; O=$S/arms/$n; mkdir -p $S/arms $S/eval
[ -e "$O" ] && { say "$O exists"; exit 4; }
[ "$(ls "$ARM"/recon/block_*.safetensors | wc -l)" -eq 28 ] || { say "$ARM is not a whole arm"; exit 3; }
[ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || { say "less than 10 GB free: stop"; exit 6; }
calm; take "s32-$n"
run $O.log $PY $S/readjust.py --run "$ARM" --out $O --device mps --threads 4 --budget-min ${BUDGET:-36} "$@" || exit 1
grep -h "windows for\|\] perplexity" $O.log
run $S/eval/$n.log $PY $B/eval_lots.py --out $S/eval $n=$O || exit 1
cat $S/eval/$n.json
