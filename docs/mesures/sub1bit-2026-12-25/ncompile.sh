#!/bin/bash
# ncompile.sh <seed>: the stacked run (compile.sh's budget) with the neuron container on the MLP (FINDINGS 68, 69).
# block stage: neurons.py, gate/up/down = lrn:1.0:0 (half the neurons, whole, 48-bit word), q/k/v/o = 44-bit products
# global stage: 2,048 steps on 2,048 windows. Validation only: the test split is NOT read here.
s=$1; R=$HOME/llvq-sub1bit-runs; n=CN_s$s
$R/gpu.sh $n neurons.py --seed $s --metric --ls-down --dose --fp-ppl --eval-windows 20 --eval-split validation \
  --loss-windows 2 --train comp --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 128 --holdout 4 --steps0 128 --steps 192 \
  --spec "*=lr:1.0:mq:tetrak10:44,gate=lrn:1.0:0,up=lrn:1.0:0,down=lrn:1.0:0" || exit 1
$R/gpu.sh ${n}_g2048 global_tune.py --seed $s --eval-windows 20 --eval-split validation --save-recon \
  --windows 2048 --holdout 16 --steps 2048 --log-every 256 --recon $R/$n/recon || exit 2
