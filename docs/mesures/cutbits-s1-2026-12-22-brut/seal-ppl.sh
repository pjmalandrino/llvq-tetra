#!/usr/bin/env bash
# Deviation E1 of proofs/preregistration-cutbits-s1-2026-12-22-ECARTS.md: seal, then score, each artifact.
set -uo pipefail
OUT=docs/mesures/cutbits-s1-2026-12-22-brut
ART=${ART:?set ART to the queue's scratch directory}
B=target/release
stamp() { date -u +%FT%TZ; }
for d in 1 2 3; do
  for arm in tetra1 leech1c12; do
    until grep -q "smoke $arm d$d exit" $OUT/queue.log; do sleep 60; done
    grep -q "smoke $arm d$d exit 0" $OUT/queue.log || { echo "skip $arm d$d: encode failed $(stamp)" | tee -a $OUT/seal-ppl.log; continue; }
    echo "== seal $arm d$d $(stamp)" | tee -a $OUT/seal-ppl.log
    env LLVQ_MODEL=Qwen/Qwen3-0.6B $B/seal $ART/s1-$arm-d$d.llvq $ART/s1-$arm-d$d-sealed.llvq > $OUT/seal-$arm-d$d.txt 2>&1
    echo "seal $arm d$d exit $? $(stamp)" | tee -a $OUT/seal-ppl.log
    sha256sum $ART/s1-$arm-d$d-sealed.llvq >> $OUT/sealed.sha256
    echo "== ppl $arm d$d $(stamp)" | tee -a $OUT/seal-ppl.log
    env LLVQ_MODEL=Qwen/Qwen3-0.6B $B/ppl 4096 12 cpu $ART/s1-$arm-d$d-sealed.llvq wikitext2 > $OUT/ppl-sealed-$arm-d$d.txt 2>&1
    echo "ppl $arm d$d exit $? $(stamp)" | tee -a $OUT/seal-ppl.log
  done
done
echo "== done $(stamp)" | tee -a $OUT/seal-ppl.log
