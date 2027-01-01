# w.sh <file to appear> <pid>: wait, then status
cd ~/llvq-sub1bit-runs/stack2; while [ ! -e $1 ] && kill -0 $2 2>/dev/null; do sleep 10; done; sleep 3; date; cat *.out; tail -4 lanes.log
