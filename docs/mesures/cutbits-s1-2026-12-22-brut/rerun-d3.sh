#!/usr/bin/env bash
# Deviation E2 of proofs/preregistration-cutbits-s1-2026-12-22-ECARTS.md: leech1c12, draw 3, from block 0.
set -uo pipefail
OUT=docs/mesures/cutbits-s1-2026-12-22-brut
ART=${ART:?set ART to the queue scratch directory}
B=target/release
stamp() { date -u +%FT%TZ; }
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* inherited' >&2; exit 1; fi
echo "== smoke leech1c12 d3 $(stamp)" | tee -a $OUT/rerun-d3.log
env LLVQ_MODEL=Qwen/Qwen3-0.6B LLVQ_CALIB=dclm-edu LLVQ_CALIB_SEED=3 LLVQ_THREADS=4 \
    LLVQ_ARTIFACT=$ART/s1-leech1c12-d3.llvq \
  $B/smoke 64 2048 1 4096 cpu nogs leech1c12 999 rot > $OUT/smoke-leech1c12-d3.txt 2>&1
rc=$?; echo "smoke leech1c12 d3 exit $rc $(stamp)" | tee -a $OUT/rerun-d3.log; [ $rc = 0 ] || exit 1
sha256sum $ART/s1-leech1c12-d3.llvq >> $OUT/artifacts.sha256
env LLVQ_MODEL=Qwen/Qwen3-0.6B $B/seal $ART/s1-leech1c12-d3.llvq $ART/s1-leech1c12-d3-sealed.llvq > $OUT/seal-leech1c12-d3.txt 2>&1
echo "seal leech1c12 d3 exit $? $(stamp)" | tee -a $OUT/rerun-d3.log
sha256sum $ART/s1-leech1c12-d3-sealed.llvq >> $OUT/sealed.sha256
env LLVQ_MODEL=Qwen/Qwen3-0.6B $B/ppl 4096 12 cpu $ART/s1-leech1c12-d3-sealed.llvq wikitext2 > $OUT/ppl-sealed-leech1c12-d3.txt 2>&1
echo "ppl leech1c12 d3 exit $? $(stamp)" | tee -a $OUT/rerun-d3.log
echo "== done $(stamp)" | tee -a $OUT/rerun-d3.log
