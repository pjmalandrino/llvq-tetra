#!/bin/bash
# one CPU run: cpu.sh old|new out mode first last [VAR=value ...]. 2 threads, nice 10, waits while the 1-minute load is above 7.
cd "$(dirname "$0")" || exit 1; W=$1 O=$2 M=$3 A=$4 B=$5; shift 5; mkdir -p "$O"
while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}' | tr , .); awk -v l=$l 'BEGIN{exit !(l<=7)}' && break; sleep 20; done
S=old.py; [ $W = new ] && S=s1_fast.py
env PRICE_DEV=cpu HF_HUB_OFFLINE=1 TORCH_THREADS=2 CODER_THREADS=2 OMP_NUM_THREADS=2 FAST_OUT="$PWD/$O" "$@" nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python $S $M $A $B > "$O/log_$M.txt" 2>&1
echo "$(date '+%T') rc=$? $W $O $M $A-$B"
