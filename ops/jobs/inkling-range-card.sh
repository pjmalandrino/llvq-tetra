#!/usr/bin/env bash
# The seven sizes of Inkling 2 Mini, each pulled from the Hub by its name and served on one CUDA card by the `llvq`
# of our own image, before a release carries the names. One job, one size after the other, smallest first:
#   control: `oracle` MATCH on Qwen3-0.6B;
#   `llvq pull inkling2:<tag>`, timed; `llvq serve` for this size alone; an empty /api/chat that loads the model;
#   one short chat on /api/chat, whose answer carries the token counts and their durations;
#   a second question for the sizes named by TRAIN_SIZES;
#   nvidia-smi after the load and after the answers, the server's peak resident memory;
#   the server stopped and the model deleted, so the disk holds one size at a time.
# One size failing does not stop the next. Every request and answer is saved raw under <out>/<tag>/. summary.txt
# holds one line a check; the job exits non-zero when a size fails a correctness check.
# The requests and the checks are ops/inkling/range_checks.py, copied into the job's command.
#
#   DRY_RUN=1 bash ops/jobs/inkling-range-card.sh              parses, checks the image lists, launches nothing
#   PRINT_JOB=1 DRY_RUN=1 bash ops/jobs/inkling-range-card.sh  prints the job body
#   IMAGE_SHA=<Space sha> bash ops/jobs/inkling-range-card.sh
#
# FLAVOR=l4x1 (default: an Ada card, the generation of the RTX 4060 Ti) or l40sx1.
# Preregistered: PREREG below, signed and stamped before this.
# Cost, estimated: 35 to 70 minutes, $0.47 to $0.93 on l4x1; the 90-minute timeout caps it at $1.20.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=${PREREG:-proofs/preregistration-inkling-range-card-2026-12-06.md}
FLAVOR=${FLAVOR:-l4x1}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
O=/out/inkling-range-card-$FLAVOR-2026-12-06${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
TIMEOUT=${TIMEOUT:-90m}
SIZES=${SIZES:-mini-xxs mini-xs mini mini-m mini-l mini-xl mini-xxl}
TRAIN_SIZES=${TRAIN_SIZES:-mini-xxs mini-xs mini mini-m}
CHECKS=ops/inkling/range_checks.py

if [ "$DRY" != 1 ]; then
  { test -f "$PREREG" && test -f "$PREREG.ots"; } || { echo "refused: $PREREG(.ots) missing" >&2; exit 1; }
  if hf buckets ls "hf://buckets/$BUCKET/${O#/out/}/" 2>/dev/null | grep -v '^(empty)$' | grep -q .; then
    echo "refused: ${O#/out/}/ already exists" >&2; exit 1
  fi
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild whose llvq knows the seven names>}
  NOW=$(uv run --quiet --with huggingface_hub python -c \
    'from huggingface_hub import HfApi; print(HfApi().space_info("Pier-Jean/llvq-runner-cuda").sha)')
  [ "$NOW" = "$IMAGE_SHA" ] || { echo "refused: the Space is at $NOW, expected $IMAGE_SHA" >&2; exit 1; }
  echo "image $NOW"
fi

PRE=$(printf 'O=%q\nSIZES=%q\nTRAIN_SIZES=%q' "$O" "$SIZES" "$TRAIN_SIZES")
# The helper travels in the command: C is its path inside the container.
PRE="$PRE"$'\n'"C=/tmp/range_checks.py"$'\n'"cat > \"\$C\" <<'RANGECHECKS'"$'\n'"$(cat "$CHECKS")"$'\n'"RANGECHECKS"

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v llvq > /dev/null || { echo 'STOP: no llvq in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
command -v curl > /dev/null || { echo 'STOP: no curl in the image' >&2; exit 1; }
cp "$C" "$O/range_checks.py"
cat /src/COMMIT 2>/dev/null | tee "$O/image-commit.txt" || true
llvq -v | tee "$O/llvq-version.txt"
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
{ nproc; free -g | sed -n 2p; df -h /tmp | sed -n 2p; } | tee "$O/machine.txt"
echo '== control: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"

export LLVQ_HOME=/tmp/llvq-home LLVQ_HOST=127.0.0.1:11435
H=http://127.0.0.1:11435
SRV=
trap '[ -z "$SRV" ] || kill "$SRV" 2>/dev/null || true' EXIT
# post <dir> <name> <seconds>: the body <dir>/<name>.req.json to /api/chat, the answer <dir>/<name>.json
post() {
  curl -sS --max-time "$3" -H 'Content-Type: application/json' --data-binary @"$1/$2.req.json" \
    -o "$1/$2.json" -w '%{http_code} %{time_starttransfer} %{time_total}' "$H/api/chat" > "$1/$2.time" 2> "$1/$2.curl-err" || true
}
smi() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$1" || true; }

for T in $SIZES; do
  D="$O/$T"; mkdir -p "$D"
  echo "== $T: pull, anonymous =="; date -u
  T0=$(date +%s)
  RC=0; llvq pull "inkling2:$T" > /tmp/pull-raw.txt 2>&1 || RC=$?
  tr '\r' '\n' < /tmp/pull-raw.txt | tail -4 > "$D/pull.txt"
  echo "rc $RC seconds $(( $(date +%s) - T0 ))" | tee -a "$D/pull.txt"
  du -sh "$LLVQ_HOME" 2>/dev/null | tee -a "$D/pull.txt" || true
  if [ "$RC" = 0 ]; then
    echo "== $T: the server =="
    env LLVQ_KEEP_ALIVE=-1 llvq serve > "$D/server.log" 2>&1 &
    SRV=$!
    UP=0
    for _ in $(seq 1 60); do
      if curl -sS --max-time 2 "$H/api/version" > "$D/version.json" 2>/dev/null; then UP=1; break; fi
      kill -0 "$SRV" 2>/dev/null || break
      sleep 1
    done
    if [ "$UP" = 1 ]; then
      echo "== $T: load =="
      printf '{"model": "inkling2:%s", "messages": [], "stream": false, "keep_alive": -1}' "$T" > "$D/load.req.json"
      post "$D" load 1800
      cat "$D/load.time"; echo
      curl -sS --max-time 10 "$H/api/ps" > "$D/ps-loaded.json" 2>/dev/null || true
      smi "$D/gpu-loaded.txt"
      if grep -q '^200 ' "$D/load.time"; then
        echo "== $T: the short chat =="
        python3 -I "$C" req paris "$T" > "$D/paris.req.json"
        post "$D" paris 1800
        cat "$D/paris.time"; echo
        case " $TRAIN_SIZES " in *" $T "*)
          echo "== $T: the second question =="
          python3 -I "$C" req train "$T" > "$D/train.req.json"
          post "$D" train 900
          cat "$D/train.time"; echo ;;
        esac
      fi
      smi "$D/gpu-after.txt"
      grep -E 'VmHWM|VmRSS' "/proc/$SRV/status" > "$D/host-peak.txt" 2>/dev/null || true
    else
      echo "the server did not answer /api/version within 60 s" | tee "$D/server-down.txt"
    fi
    kill "$SRV" 2>/dev/null || true
    wait "$SRV" 2>/dev/null || true
    SRV=
    tail -3 "$D/server.log" || true
  fi
  python3 -I "$C" check "$T" "$D" "$O/summary.txt" || true
  rm -rf "$LLVQ_HOME"
done
date -u
ls -la "$O"
# shellcheck disable=SC2086
python3 -I "$C" final "$O/summary.txt" $SIZES | tee "$O/verdict.txt"
grep -q ', 0 FAIL$' "$O/verdict.txt"
JOB

if [ "$DRY" = 1 ]; then
  JOBSCRIPT="set -euo pipefail
$PRE
$BODY"
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses; nothing launched" >&2
  python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$CHECKS" && echo "DRY_RUN: $CHECKS parses" >&2
  grep -q -- '-p llvq-runtime --features cuda --bin llvq' ops/Dockerfile.cuda \
    && grep -qE '/src/target/release/llvq( |$)' ops/Dockerfile.cuda \
    || { echo "DRY_RUN: llvq is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  python3 -I ops/check_image_lists.py
  exit 0
fi

uv run ops/run.py bench \
  --image hf.co/spaces/Pier-Jean/llvq-runner-cuda \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-range-card-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
