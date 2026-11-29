#!/usr/bin/env bash
# Lattice encodes of one model through `smoke`, one codebook after another, each arm in its own directory with its
# log, its /usr/bin/time report and a run.txt naming the commit, the machine and the exact command. Written for the
# campaign under 2 bits a weight (proofs/preregistration-leech-sous-2-bits-2026-11-29-DRAFT.md), on the Mac's GPU.
#
#   ops/lowrate-encode.sh [options] <model> <out-dir> <codebook>...
#   ops/lowrate-encode.sh --prereg proofs/<prereg>.md Qwen/Qwen3-4B ~/lowrate leech1c12 leech1c6 leech0c4 leech0c3 leech0c2
#   ops/lowrate-encode.sh --dry-run Qwen/Qwen3-4B ~/lowrate leech1c12 leech0c3      # prints every command, runs none
#   ops/lowrate-encode.sh --rehearsal --device cpu --n-calib 4 --calib-len 256 --n-eval 2 --eval-ctx 256 \
#       Qwen/Qwen3-0.6B /tmp/lowrate leech0c3                                          # 3 blocks at most, no prereg
#
# Options:
#   --device metal|cpu   default metal; cpu builds without the metal feature
#   --calib <corpus>     LLVQ_CALIB, default dclm-edu
#   --n-calib N --calib-len N --n-eval N --eval-ctx N   smoke's four sizes, default 64 2048 12 4096
#   --limit N            smoke's `blocks` positional, default 999 (every block)
#   --threads N          LLVQ_THREADS (unset: every core)
#   --artifact           also write each arm's compressed file, <arm>/<arm>.llvq (LLVQ_ARTIFACT), which smoke
#                        then decodes back against the model (verify_artifact)
#   --prereg <file.md>   required for a measurement, with <file.md>.ots beside it
#   --rehearsal          no prereg needed; --limit forced to at most 3; REHEARSAL written in run.txt
#   --dry-run            print the commands and run none
#   --allow-dirty        run on a tree with uncommitted changes (recorded in run.txt)
#
# The mode is `nogs` and the rotation `rot`, the campaign's. The arm directory is <out>/<model-slug>-<codebook>. The
# script refuses, before anything runs: an arm directory that exists, a dirty tree without --allow-dirty, a codebook
# outside `leech[<gain>][c<shell>][L<levels>][f]` or one the binary refuses (asked after the build), any LLVQ_*
# variable already set in the caller's environment, and a measurement without a stamped prereg. A failed arm stops
# the run and leaves its logs. SMOKE=<path> uses that binary instead of building one.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

refuse() { echo "refused: $*" >&2; exit 2; }

DEVICE=metal CALIB=dclm-edu N_CALIB=64 CALIB_LEN=2048 N_EVAL=12 EVAL_CTX=4096 LIMIT=999 THREADS=""
ARTIFACT=0 PREREG="" REHEARSAL=0 DRY=0 ALLOW_DIRTY=0
count() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || refuse "$1 '$2' is not a positive count"; }
need() { [ $# -ge 2 ] || refuse "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --device) need "$@"; DEVICE="$2"; shift 2 ;;
    --calib) need "$@"; CALIB="$2"; shift 2 ;;
    --n-calib) need "$@"; count "$1" "$2"; N_CALIB="$2"; shift 2 ;;
    --calib-len) need "$@"; count "$1" "$2"; CALIB_LEN="$2"; shift 2 ;;
    --n-eval) need "$@"; count "$1" "$2"; N_EVAL="$2"; shift 2 ;;
    --eval-ctx) need "$@"; count "$1" "$2"; EVAL_CTX="$2"; shift 2 ;;
    --limit) need "$@"; count "$1" "$2"; LIMIT="$2"; shift 2 ;;
    --threads) need "$@"; count "$1" "$2"; THREADS="$2"; shift 2 ;;
    --artifact) ARTIFACT=1; shift ;;
    --prereg) need "$@"; PREREG="$2"; shift 2 ;;
    --rehearsal) REHEARSAL=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --) shift; break ;;
    -*) refuse "unknown option $1" ;;
    *) break ;;
  esac
done
[ $# -ge 3 ] || refuse "usage: ops/lowrate-encode.sh [options] <model> <out-dir> <codebook>... (see the header)"
MODEL="$1" OUT="$2"; shift 2
CODEBOOKS=("$@")

case "$DEVICE" in
  metal) FEATURES=metal,fast-linalg ;;
  cpu) FEATURES=fast-linalg ;;
  *) refuse "--device '$DEVICE': accepted metal and cpu" ;;
esac
case "$CALIB" in
  wikitext2 | c4 | dclm-edu | wikitext2-test) ;;
  *) refuse "--calib '$CALIB': accepted wikitext2, c4, dclm-edu, wikitext2-test (smoke's LLVQ_CALIB)" ;;
esac
if [ "$REHEARSAL" = 1 ] && [ "$LIMIT" -gt 3 ]; then LIMIT=3; fi

# The grammar of smoke's `parse_codebook` for the lattice family (llvq-llm/src/bin/smoke/codebook.rs), with its
# ranges: gain 0..=8, shell 2..=13. The binary is asked as well once it is built; this check exists so that a typo
# is refused before a build, and in --dry-run.
check_grammar() {
  local cb="$1"
  [[ "$cb" =~ ^leech([0-9]*)(c([0-9]+))?(L([0-9]+))?(f?)$ ]] \
    || refuse "codebook '$cb': this script runs the lattice family only, leech[<gain>][c<shell>][L<levels>][f], e.g. leech0c3"
  local gain="${BASH_REMATCH[1]:-1}" shell="${BASH_REMATCH[3]:-13}" levels="${BASH_REMATCH[5]:-}"
  [ "$((10#$gain))" -le 8 ] || refuse "codebook '$cb': $gain gain bits, maximum 8"
  { [ "$((10#$shell))" -ge 2 ] && [ "$((10#$shell))" -le 13 ]; } || refuse "codebook '$cb': shell $shell, accepted 2..=13"
  [ -z "$levels" ] || [ "$((10#$levels))" -ge 1 ] || refuse "codebook '$cb': 0 levels"
}
seen=" "
for cb in "${CODEBOOKS[@]}"; do
  check_grammar "$cb"
  case "$seen" in *" $cb "*) refuse "codebook $cb given twice" ;; esac
  seen="$seen$cb "
done

stray=$(env | grep -E '^LLVQ_[A-Za-z0-9_]*=' | cut -d= -f1 | tr '\n' ' ' || true)
[ -z "$stray" ] || refuse "LLVQ_* set in the environment: ${stray% }. Unset it: an arm takes only the variables this script sets"

STATUS="$(git status --porcelain)"
if [ -n "$STATUS" ]; then
  [ "$ALLOW_DIRTY" = 1 ] || refuse "the git tree has uncommitted changes ($(echo "$STATUS" | wc -l | tr -d ' ') paths); commit them or pass --allow-dirty"
  TREE="dirty ($(echo "$STATUS" | wc -l | tr -d ' ') paths, --allow-dirty)"
else
  TREE="clean (git status --porcelain empty)"
fi
COMMIT="$(git rev-parse HEAD)"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
if [ -n "$PREREG" ]; then
  [ -f "$PREREG" ] || refuse "prereg $PREREG does not exist"
  [ -f "$PREREG.ots" ] || refuse "prereg $PREREG has no timestamp $PREREG.ots beside it; stamp it first (ots stamp $PREREG): no measurement before a timestamped prereg"
elif [ "$DRY" = 0 ] && [ "$REHEARSAL" = 0 ]; then
  refuse "no --prereg <file.md>: a measurement needs a timestamped prereg (or pass --rehearsal or --dry-run)"
fi

SLUG="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')"
for cb in "${CODEBOOKS[@]}"; do
  arm="$OUT/$SLUG-$cb"
  [ ! -e "$arm" ] || refuse "$arm already exists; a run is never overwritten (move it away or choose another out-dir)"
done

if [ "$(uname -s)" = Darwin ]; then TIMEFLAG=-l; else TIMEFLAG=-v; fi

BUILD=(cargo build --release --locked -p llvq-llm --features "$FEATURES" --bin smoke)
if [ -n "${SMOKE:-}" ]; then
  BIN="$SMOKE"
else
  BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/smoke"
fi

ENVS=(LLVQ_MODEL="$MODEL" LLVQ_CALIB="$CALIB")
[ -z "$THREADS" ] || ENVS+=(LLVQ_THREADS="$THREADS")
args_for() { echo "$N_CALIB $CALIB_LEN $N_EVAL $EVAL_CTX $DEVICE nogs $1 $LIMIT rot"; }
# Sets E, the variables of one arm (no mapfile: macOS ships bash 3.2).
env_for() {
  E=("${ENVS[@]}")
  [ "$ARTIFACT" = 0 ] || E+=(LLVQ_ARTIFACT="$2/$SLUG-$1.llvq")
}

if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is built or run; codebooks checked against the script's grammar only"
  echo "# commit $COMMIT, tree $TREE"
  [ -n "$PREREG" ] && echo "# prereg $PREREG (stamped: $PREREG.ots)"
  [ "$REHEARSAL" = 1 ] && echo "# REHEARSAL: --limit forced to $LIMIT"
  [ -n "${SMOKE:-}" ] || echo "${BUILD[*]}"
  for cb in "${CODEBOOKS[@]}"; do
    arm="$OUT/$SLUG-$cb"
    echo "mkdir -p $arm"
    env_for "$cb" "$arm"
    echo "/usr/bin/time $TIMEFLAG sh -c 'log=\"\$1\"; shift; exec \"\$@\" >\"\$log\" 2>&1' sh $arm/smoke.log env ${E[*]} $BIN $(args_for "$cb") 2> $arm/time.txt"
  done
  exit 0
fi

if [ -z "${SMOKE:-}" ]; then
  echo "=== build: ${BUILD[*]}"
  "${BUILD[@]}"
fi
[ -x "$BIN" ] || refuse "no smoke binary at $BIN"

# Ask the binary: smoke parses the codebook before `blocks`, and refuses blocks = 0 before any I/O, so a codebook it
# accepts ends on that refusal and one it refuses ends on its own message. Nothing is downloaded either way.
for cb in "${CODEBOOKS[@]}"; do
  probe=$("$BIN" 1 1 1 1 cpu nogs "$cb" 0 2>&1 || true)
  case "$probe" in
    *"blocks must be > 0"*) ;;
    *) refuse "codebook $cb: the binary refuses it: $(echo "$probe" | grep -m1 -i 'codebook' || echo "$probe" | tail -1)" ;;
  esac
done

[ -x /usr/bin/time ] || refuse "/usr/bin/time is missing (on Debian/Ubuntu: apt-get install time)"
mkdir -p "$OUT"
BIN_SHA="$(sha256 "$BIN")"
for cb in "${CODEBOOKS[@]}"; do
  arm="$OUT/$SLUG-$cb"
  [ ! -e "$arm" ] || refuse "$arm already exists; a run is never overwritten"
  mkdir "$arm"
  env_for "$cb" "$arm"
  read -r -a pos <<<"$(args_for "$cb")"
  {
    [ "$REHEARSAL" = 1 ] && echo "REHEARSAL: not a measurement; --limit forced to at most 3 (here $LIMIT)"
    echo "commit      $COMMIT"
    echo "tree        $TREE"
    echo "date (UTC)  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "uname -a    $(uname -a)"
    if [ -n "$PREREG" ]; then
      echo "prereg      $PREREG sha256 $(sha256 "$PREREG")"
      echo "timestamp   $PREREG.ots sha256 $(sha256 "$PREREG.ots")"
    else
      echo "prereg      none"
    fi
    echo "binary      $BIN sha256 $BIN_SHA"
    [ -n "${SMOKE:-}" ] && echo "built by    not this script (SMOKE=$SMOKE)" || echo "built by    ${BUILD[*]}"
    echo "environment ${E[*]}"
    echo "command     env ${E[*]} $BIN ${pos[*]}"
    echo "time        /usr/bin/time $TIMEFLAG, report in time.txt"
  } >"$arm/run.txt"
  echo "=== arm $SLUG-$cb ($(date -u +%H:%M:%SZ)): env ${E[*]} $BIN ${pos[*]}"
  set +e
  /usr/bin/time "$TIMEFLAG" sh -c 'log="$1"; shift; exec "$@" >"$log" 2>&1' sh "$arm/smoke.log" \
    env "${E[@]}" "$BIN" "${pos[@]}" 2>"$arm/time.txt"
  rc=$?
  set -e
  echo "exit        $rc" >>"$arm/run.txt"
  echo "end (UTC)   $(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$arm/run.txt"
  if [ "$rc" != 0 ]; then
    tail -5 "$arm/smoke.log" >&2 || true
    echo "FAILED: arm $SLUG-$cb exited $rc; the run stops here. Logs: $arm" >&2
    exit 1
  fi
  grep -E '^codebook +=|^effective rate|bits/weight\)' "$arm/smoke.log" || true
  grep -E 'Maximum resident|maximum resident' "$arm/time.txt" || true
done
echo "done: ${#CODEBOOKS[@]} arms in $OUT"
