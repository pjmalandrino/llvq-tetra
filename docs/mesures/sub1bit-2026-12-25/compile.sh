#!/bin/bash
# compile.sh <seed>: tonight's stacked run, end to end, on the Mac's GPU.
# block stage: derived metric for q, k, v + closed-form down + dose a block, 896 steps a block on 128 calibration windows
# global stage: 2,048 steps on 2,048 windows; then perplexity on the whole WikiText-2 test split (read once, here).
s=$1; R=$HOME/llvq-sub1bit-runs; n=CM_s$s
$R/gpu.sh $n metric_ls.py --seed $s --metric --ls-down --dose --fp-ppl --eval-windows 20 --eval-split validation \
  --loss-windows 2 --train comp --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 128 --holdout 4 --steps0 128 --steps 192 --spec "*=lr:1.0:mq:tetrak10:44" || exit 1
$R/gpu.sh ${n}_g2048 global_tune.py --seed $s --eval-windows 20 --eval-split validation --save-recon \
  --windows 2048 --holdout 16 --steps 2048 --log-every 256 --recon $R/$n/recon || exit 2
$R/gpu.sh ${n}_test sandbox.py --load-recon $R/${n}_g2048/recon --eval-split test --eval-windows all --fp-ppl || exit 3
