#!/bin/bash
# abab.sh: alternate plain and copy-only server processes; each waits for a one-minute load <= 8 (10 min at most).
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213
S=/private/tmp/claude-501/s/606012945781/scratchpad/mac1213
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3/inkling.json
B=$W/docs/mesures/inkling-mac-copy-2026-12-14-brut
cd $W
run() { # label env... -- flags...
  L=$1; shift
  for i in $(seq 1 60); do
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    awk "BEGIN{exit !($l <= 8)}" && break
    python3 -c "import time;time.sleep(10)"
  done
  echo "$L start $(date +%T) load $(sysctl -n vm.loadavg)" | tee -a $B/abab.load
  ( for i in $(seq 1 80); do echo "$L $(date +%T) $(sysctl -n vm.loadavg)" >> $B/abab.load; [ -f $B/$L/summary.txt ] && break; python3 -c "import time;time.sleep(20)"; done ) &
  SAMP=$!
  env LLVQ_THREADS=12 "$@" $HOME/.llvq-guard/heavy.sh "inkling-mac-1213: $L" bash ops/inkling/serve-perf-mac.sh $S/bin-c1/llvq $M $B/$L $(flags $L) > $B/$L.run.txt 2>&1
  wait $SAMP
  echo "$L end $(date +%T) load $(sysctl -n vm.loadavg)" | tee -a $B/abab.load
}
flags() { case $1 in copy*) echo "--speculative on --spec-draft copy-gate";; *) echo "";; esac; }
run plain2 ROUNDS=2 SAMPLED=0
run copy2 ROUNDS=2 SAMPLED=0
run plain3 ROUNDS=2 SAMPLED=0
run copy3 ROUNDS=2 SAMPLED=0
run copy-u ROUNDS=1 SAMPLED=0 ONLY=edit EDIT_MAX=2400
run plain-u ROUNDS=1 SAMPLED=0 ONLY=edit EDIT_MAX=2400
echo ALLDONE $(date +%T)
