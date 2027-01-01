#!/bin/bash
# night_chain3.sh <pid of night_chain2>: the fourth family. Map on the CPU now, numbers frozen, then Z0 + global on the GPU when it is free.
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
MODEL=PleIAs/Pleias-350m-Preview; REV=f175e52d0411f2c5273b5de549ddc98ce7f3f5d6; O=$R/carto/pleias-350m
[ "$(shasum -a 256 $R/crible/PREDICTION-fourth-family-deviation.md | cut -d' ' -f1)" = "$2" ] || { echo "prediction file changed"; exit 9; }
[ -e $O ] && { echo "$O exists"; exit 4; }
cd /tmp && $PY -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL', revision='$REV', allow_patterns=['*.safetensors','*.json','tokenizer.model']))" || exit 2
cd $W || exit 5
M="--model $MODEL --revision $REV --device cpu --threads 5 --seed 0 --cache $R/cache --out $O --bpw 1.0"
echo "$(date '+%F %T') START map pleias (cpu)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/carto_any.py $M > $R/carto/pleias-350m.log 2>&1 || { echo "map failed"; echo "$(date '+%F %T') END rc=1 map pleias" >> $R/lanes.log; exit 1; }
nice -n 15 $PY ops/sub1bit/carto_any.py $M --blocks 0-4 --no-float --restore-first > $R/carto/pleias-350m-first.log 2>&1 || { echo "first pass failed"; exit 1; }
echo "$(date '+%F %T') END rc=0 map pleias" >> $R/lanes.log
full=$(ls -d $O/Pleias-350m-Preview@f175e52d/map.csv 2>/dev/null); first=$(ls -d $O/Pleias-350m-Preview@f175e52d-first-restored/map.csv 2>/dev/null)
[ -n "$full" ] && [ -n "$first" ] || { echo "maps not found: $(ls -d $R/carto/pleias*)"; exit 6; }
$PY $R/crible/predict4.py $full $first $R/crible/PREDICTION-fourth-family-numbers.md || exit 7
chmod 444 $R/crible/PREDICTION-fourth-family-numbers.md; shasum -a 256 $R/crible/PREDICTION-fourth-family-numbers.md | tee $R/crible/PREDICTION-fourth-family-numbers.sha256
while kill -0 $1 2>/dev/null; do sleep 30; done
$R/z0g.sh $MODEL $REV 1.0; echo "z0g rc=$?"
grep -h "perplexity" $R/Z0G_Pleias-350m-Preview_b1.0.log $R/Z0G_Pleias-350m-Preview_b1.0_g512.log | tail -3 | cut -c1-150
