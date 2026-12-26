#!/bin/bash
# night_chain5.sh <sha of PREDICTION-fourth-family-budgets.md> <pid of night_chain3b> <pid of night_chain4>
# Fourth family at 0.75 and 1.5 b/w: two CPU maps side by side once the 1.0 map is done, numbers frozen, then the
# zero-step run and its global stage on the GPU once it is free.
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
MODEL=PleIAs/Pleias-350m-Preview; REV=f175e52d0411f2c5273b5de549ddc98ce7f3f5d6
[ "$(shasum -a 256 $R/crible/PREDICTION-fourth-family-budgets.md | cut -d' ' -f1)" = "$1" ] || { echo "prediction file changed"; exit 9; }
while [ ! -e $R/crible/PREDICTION-fourth-family-numbers.md ] && kill -0 $2 2>/dev/null; do sleep 20; done
[ -e $R/crible/PREDICTION-fourth-family-numbers.md ] || { echo "the 1.0 map did not finish"; exit 3; }
cd $W || exit 5
one() {
  b=$1; O=$R/carto/pleias-350m-b$b; [ -e $O ] && { echo "$O exists"; return 4; }
  M="--model $MODEL --revision $REV --device cpu --threads 4 --seed 0 --cache $R/cache --out $O --bpw $b"
  echo "$(date '+%F %T') START map pleias b$b (cpu)" >> $R/lanes.log
  nice -n 15 $PY ops/sub1bit/carto_any.py $M > $R/carto/pleias-350m-b$b.log 2>&1 || { echo "map $b failed"; return 1; }
  nice -n 15 $PY ops/sub1bit/carto_any.py $M --blocks 0-4 --no-float --restore-first > $R/carto/pleias-350m-b$b-first.log 2>&1 || { echo "first pass $b failed"; return 1; }
  echo "$(date '+%F %T') END rc=0 map pleias b$b" >> $R/lanes.log
  N=$R/crible/PREDICTION-fourth-family-numbers-b$b.md
  $PY $R/crible/predict5.py $O/Pleias-350m-Preview@f175e52d/map.csv $O/Pleias-350m-Preview@f175e52d-first-restored/map.csv $N $b || return 7
  chmod 444 $N; shasum -a 256 $N | tee $R/crible/PREDICTION-fourth-family-numbers-b$b.sha256
}
one 0.75 & p1=$!
one 1.5 & p2=$!
wait $p1; r1=$?; wait $p2; r2=$?; echo "maps rc=$r1 $r2"
while kill -0 $3 2>/dev/null; do sleep 30; done
for b in 0.75 1.5; do
  [ -e $R/crible/PREDICTION-fourth-family-numbers-b$b.md ] || { echo "no frozen numbers at $b: run skipped"; continue; }
  $R/z0g.sh $MODEL $REV $b; echo "z0g $b rc=$?"
  grep -h "perplexity" $R/Z0G_Pleias-350m-Preview_b$b.log $R/Z0G_Pleias-350m-Preview_b${b}_g512.log | tail -3 | cut -c1-150
done
