# sourced by the launchers: GPU lock (noclobber, own PID first), load check, options of hand/run_hand.sh
R=$HOME/llvq-sub1bit-runs; SUB1=$R/autoquant/sub1; B=$SUB1/build; LOCK=$R/encoder-law/GPU-BUSY
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
MINE=0; CHILD=
say() { echo "$(date '+%F %T') $*"; }
release() { [ $MINE = 1 ] && { rm -f "$LOCK"; MINE=0; say "lock released after $(( $(date +%s) - T0 )) s"; }; }
trap release EXIT
trap '[ -n "$CHILD" ] && kill $CHILD; exit 143' TERM INT
calm() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}' | tr , .); awk -v l=$l 'BEGIN{exit !(l<=8)}' && break; say "load $l, waiting"; sleep 60; done; say "load $l"; }
take() {
  until (set -o noclobber; echo "$$ $1 $(date)" > "$LOCK") 2>/dev/null; do
    P=$(awk '{print $1; exit}' "$LOCK" 2>/dev/null)
    if [[ $P =~ ^[0-9]+$ ]]; then
      kill -0 "$P" 2>/dev/null || { sleep 2; [ "$(awk '{print $1; exit}' "$LOCK" 2>/dev/null)" = "$P" ] && { say "lock held by dead PID $P: stop"; exit 7; }; }
      say "waiting on PID $P"; while kill -0 "$P" 2>/dev/null; do sleep 20; done
    fi
    sleep 2
  done
  MINE=1; T0=$(date +%s); say "lock taken by $$"; caffeinate -i -w $$ &
}
run() { local log=$1; shift; local t=$(date +%s); say "START $*"; nice -n 15 "$@" > "$log" 2>&1 & CHILD=$!; wait $CHILD; local rc=$?; CHILD=; say "END rc=$rc wall $(( $(date +%s) - t )) s, log $log"; return $rc; }
# everything run_hand.sh passes, except --seed, --out and the script
OPTS=(--channels --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device mps --threads 4
  --cache $B/cache --eval-split validation --save-recon
  --bpw 0.973 --product-word 48 --metric --ls-down --dose --fp-ppl --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0
  --calib 128 --holdout 4 --steps0 0 --steps 0 --eval-windows 20)
