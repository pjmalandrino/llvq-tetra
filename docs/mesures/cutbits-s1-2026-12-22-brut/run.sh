#!/usr/bin/env bash
# Prereg: proofs/preregistration-cutbits-s1-2026-12-22.md, pushed in 7700290 before this ran.
# Runs from the repository root. Artifacts go to $ART (outside the repository); logs to $OUT.
set -uo pipefail
OUT=docs/mesures/cutbits-s1-2026-12-22-brut
ART=${ART:?set ART to a scratch directory}
B=target/release
mkdir -p "$ART"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* inherited' >&2; exit 1; fi
git rev-parse HEAD > $OUT/commit.txt
stamp() { date -u +%FT%TZ; }
echo "== oracle $(stamp)" | tee -a $OUT/queue.log
$B/oracle Qwen/Qwen3-0.6B 64 cpu > $OUT/oracle.txt 2>&1; echo "oracle exit $? $(stamp)" | tee -a $OUT/queue.log
grep -q MATCH $OUT/oracle.txt || { echo 'refused: oracle did not print MATCH' | tee -a $OUT/queue.log; exit 1; }
echo "== ppl fp $(stamp)" | tee -a $OUT/queue.log
env LLVQ_MODEL=Qwen/Qwen3-0.6B $B/ppl 4096 12 cpu none wikitext2 > $OUT/ppl-fp.txt 2>&1
echo "ppl fp exit $? $(stamp)" | tee -a $OUT/queue.log
for d in 1 2 3; do
  for arm in tetra1 leech1c12; do
    echo "== smoke $arm d$d $(stamp)" | tee -a $OUT/queue.log
    env LLVQ_MODEL=Qwen/Qwen3-0.6B LLVQ_CALIB=dclm-edu LLVQ_CALIB_SEED=$d LLVQ_THREADS=4 \
        LLVQ_ARTIFACT=$ART/s1-$arm-d$d.llvq \
      $B/smoke 64 2048 1 4096 cpu nogs $arm 999 rot > $OUT/smoke-$arm-d$d.txt 2>&1
    echo "smoke $arm d$d exit $? $(stamp)" | tee -a $OUT/queue.log
    sha256sum $ART/s1-$arm-d$d.llvq >> $OUT/artifacts.sha256
    echo "== ppl $arm d$d $(stamp)" | tee -a $OUT/queue.log
    env LLVQ_MODEL=Qwen/Qwen3-0.6B $B/ppl 4096 12 cpu $ART/s1-$arm-d$d.llvq wikitext2 > $OUT/ppl-$arm-d$d.txt 2>&1
    echo "ppl $arm d$d exit $? $(stamp)" | tee -a $OUT/queue.log
  done
done
echo "== done $(stamp)" | tee -a $OUT/queue.log
