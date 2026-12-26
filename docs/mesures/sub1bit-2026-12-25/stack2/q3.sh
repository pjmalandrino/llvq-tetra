#!/bin/bash
while kill -0 $1 2>/dev/null; do sleep 20; done
. $HOME/llvq-sub1bit-runs/stack2/lib.sh
[ -e $S/B30_g512/result.json ] || exit 9
block C05 1.0 $S/stack_recipe2.py --doses 0.5 && glob C05_g512 $S/C05/recon
