#!/usr/bin/env bash
# DOCJEPA-E on the Mac: fetch Docling Studio's bench, build its data, train and score the arms of e2e.py.
#
#   ops/docjepa/run-mac.sh <clone of scub-france/docling-studio> [--smoke] [work dir, default ~/docjepa-e2e]
#
# --smoke is the instrument check: 48 train questions, one epoch, a few minutes. Its numbers are not results.
# The full run refuses to start until the prereg is stamped (ots stamp). A run that stops is resumed by the
# same command: each finished training is a file in <work dir>/out/runs. Cost: $0, the Mac's GPU is busy.
set -euo pipefail

DS=${1:?usage: run-mac.sh <docling-studio clone> [--smoke] [work dir]}
MODE=""
[ "${2:-}" = "--smoke" ] && { MODE="--smoke"; shift; }
W=${2:-$HOME/docjepa-e2e}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PREREG=$ROOT/proofs/preregistration-docjepa-e2e-2026-12-20.md
COMMIT=955515f76317d86bec57aaa9f6e15c2052b396bd # experiment/laya-nav-test, the bench of design note 462

if [ -z "$MODE" ] && [ ! -f "$PREREG.ots" ]; then
    echo "refused: $PREREG is not stamped; stamp it first (ots stamp $PREREG)"
    exit 1
fi

mkdir -p "$W"
git -C "$DS" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$DS" fetch origin experiment/laya-nav-test
git -C "$DS" archive "$COMMIT" experiments/laya-nav-test/finetune | tar -x -C "$W"
B=$W/experiments/laya-nav-test/finetune
[ -f "$B/data/test.questions.jsonl" ] || uv run "$B/build_qasper.py" # downloads Qasper from the Hub

OUT=$W/out
[ -n "$MODE" ] && OUT=$W/smoke
mkdir -p "$OUT"
KEEP_AWAKE=""
command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"
PYTORCH_ENABLE_MPS_FALLBACK=1 $KEEP_AWAKE uv run "$ROOT/ops/docjepa/e2e.py" --branch "$B" \
    --stored "$B/results/zero-shot.json" --stored "$B/results/qasper-v1.json" --out "$OUT" $MODE 2>&1 | tee -a "$OUT/log.txt"
echo "report: $OUT/report.json   log: $OUT/log.txt"
