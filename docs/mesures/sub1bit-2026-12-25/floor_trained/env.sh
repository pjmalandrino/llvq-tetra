# run <name> <script> <args>: one CPU job, 4 threads, nice 10, after the load is under 12
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
Q="--model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SMALL="--device cpu --threads 4 --cache $R/cache --seed 0 --calib 8 --holdout 2 --steps0 2 --steps 2 --loss-windows 1 --firsts 256 --firsts-batch 64 --firsts-weight 1.0 --eval-split validation --eval-windows 1 --save-recon"
run() {
  local name=$1; shift
  while [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 12 ]; do sleep 10; done
  uptime > $R/floor_trained/$name.log
  (cd $W && nice -n 10 $PY "$@" >> $R/floor_trained/$name.log 2>&1; echo "rc $?" >> $R/floor_trained/$name.log)
}
