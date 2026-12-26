#!/bin/bash
# Second part of the night on the Mac GPU: the products zero-step run, then the four trained arms of the floor test.
R=$HOME/llvq-sub1bit-runs
$R/z0p.sh; echo "z0p rc=$?"
want=203dd02e0a1ad9237b745d97fd4558e8ddafbf246d9dc4a7d830934b156701ef
[ "$(shasum -a 256 $R/floor_trained/LINES.md | cut -d' ' -f1)" = "$want" ] || { echo "LINES.md changed"; exit 9; }
cd $R && for a in ALL1 S3 MID S2; do ./rfloor.sh $a 0; echo "$(date '+%F %T') rfloor $a rc=$?"; grep -h "perplexity" $R/FL_${a}_s0_g512.log 2>/dev/null | tail -1 | cut -c1-140; rm -rf $R/FL_${a}_s0/recon; done
