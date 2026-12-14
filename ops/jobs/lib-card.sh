# Shared preflight of the Inkling card scripts, sourced by a script from the repository root:
#   . ops/jobs/lib-card.sh
# Audit S18 (docs/archive/audit-code-2026-12-12.md). Only scripts written after 2026-12-12 source it: the 32 earlier
# scripts are named by stamped preregs and stay as they ran. Every host function prints its refusal and exits 1.
# The job-side functions at the end run on the card: `card_job_lib` prints them for the job script, and a server
# script starts from ops/jobs/TEMPLATE-inkling-serve.sh (refactor 2, 2026-12-13). Tested by ops/jobs/test_lib_card.py,
# with mutants.
#
# Scripts that predate the served-form guard (`card_inkrun_served`, 2026-12-13) and fail against an image of the
# consolidated branch, found by audit D8 and D9 (docs/archive/audit-code-2026-12-13.md). Each is the record of a
# finished, stamped job and is left as it ran; do not rerun one blind. inkling-rows.sh greps the old load line
# "speculative: on for greedy answers, drafter "; the server now prints "on for greedy answers and for sampled
# answers ...", so every arm fails its guard. inkling-perf.sh starts its plain server with no flag, which now gets the
# speculative loop by default, so its check fails after the run is paid. inkling-serve-q8.sh and inkling-dflash2.sh
# still pass their checks, but their speculative servers name neither --spec-rows nor --device-pick and now get the
# wide rows and the pick on the card, not the form they measured. None of them calls card_inkrun_served.

# card_prereg_committed FILE...: each prereg and its .ots exist, are committed, and equal their commit.
card_prereg_committed() {
  for P in "$@"; do
    { test -f "$P" && test -f "$P.ots"; } || { echo "refused: $P(.ots) missing" >&2; exit 1; }
    git diff --quiet HEAD -- "$P" "$P.ots" || { echo "refused: $P differs from its commit" >&2; exit 1; }
    git ls-files --error-unmatch "$P" "$P.ots" > /dev/null 2>&1 || { echo "refused: $P(.ots) not committed" >&2; exit 1; }
  done
}

# card_bucket_has BUCKET DIR FILE...: each FILE (a path under DIR) is listed in the bucket.
card_bucket_has() {
  local bucket=$1 dir=$2; shift 2
  local f
  local sub ls
  for f in "$@"; do
    # The listing is captured before it is searched: under pipefail a `grep -q` that exits at its first match can
    # leave the lister with a broken pipe, and the pipe then reports a failure for a file that is there.
    sub=$(dirname "$f"); [ "$sub" = . ] && sub= || sub="$sub/"
    ls=$(hf buckets ls "hf://buckets/$bucket/$dir/$sub" 2>/dev/null || true)
    printf '%s\n' "$ls" | grep -q "/$(basename "$f")\$" \
      || { echo "refused: $f absent from $dir/" >&2; exit 1; }
  done
}

# card_out_is_new BUCKET DIR: the output directory does not exist yet in the bucket.
card_out_is_new() {
  # Captured before it is searched: a lister piped into `grep -q` can fail the pipe under pipefail and read as new.
  local ls
  ls=$(hf buckets ls "hf://buckets/$1/$2/" 2>/dev/null || true)
  if [ -n "$(grep -v '^(empty)$' <<< "$ls")" ]; then
    echo "refused: $2/ already exists" >&2; exit 1
  fi
}

# card_image_is SPACE SHA: the runner Space is at the image the prereg names.
card_image_is() {
  local now
  now=$(uv run --quiet --with huggingface_hub python -c \
    "from huggingface_hub import HfApi; print(HfApi().space_info('$1').sha)")
  [ "$now" = "$2" ] || { echo "refused: the Space is at $now, expected $2" >&2; exit 1; }
}

# card_inkrun_served ARG...: the arguments of one inkrun command line that stands for the served model. A `--spec`
# or timing run must pass the served form, or it decodes another model: without `--embed-tables` inkrun reads the
# checkpoint's BF16 embedding where `llvq serve` reads the sealed int4 table, and its greedy texts part on four of
# six held-out prompts (docs/mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt). Self-test:
# ops/jobs/test_lib_card.py.
CARD_INKRUN_SERVED_FORM='--embed-tables <dir> --moe-rows batch --attn-bias device'
card_inkrun_served() {
  local a prev= timing= tables= rows= bias=
  for a in "$@"; do
    case $prev in
      --embed-tables) tables=$a ;;
      --moe-rows) rows=$a ;;
      --attn-bias) bias=$a ;;
    esac
    case $a in
      --spec | --spec-trace | --draft-levers | --q8-ab | --p1-ab | --rows-ab | --glue-ab) timing=$a ;;
    esac
    prev=$a
  done
  [ -n "$timing" ] || return 0
  local why=
  case $tables in '' | -*) why='no --embed-tables <dir>' ;; esac
  [ -n "$why" ] || [ "$rows" = batch ] || why="--moe-rows ${rows:-unset}, not batch"
  [ -n "$why" ] || [ "$bias" = device ] || why="--attn-bias ${bias:-unset}, not device"
  [ -n "$why" ] || return 0
  echo "refused: inkrun $timing stands for the served model with $why; the served form is $CARD_INKRUN_SERVED_FORM" >&2
  exit 1
}

# ---------------------------------------------------------------- the job script (host side)
# The job script travels to the card as one argument, which Linux caps at 128 KiB (job 6b1de692 died on it): the
# embedded files go gzip -9n then base64, and the whole script is refused over CARD_JOB_MAX bytes. Refactor 2 of
# 2026-12-13 (docs/mesures/inkling-refactor2-2026-12-13.txt) moved here what every server script repeated.
CARD_JOB_MAX=120000

# card_pack FILE: FILE gzip -9n then base64, on one line; card_unpack is its inverse on the card.
card_pack() { gzip -9nc < "$1" | base64 | tr -d '\n'; }

# card_job_size PRE BODY: the job script ops/run.py sends (PRE, the job-side functions, BODY) is at most CARD_JOB_MAX
# bytes; prints its size.
card_job_size() {
  local n
  n=$( { printf 'set -euo pipefail\n%s\n' "$1"; card_job_lib; printf '%s\n' "$2"; } | wc -c | tr -d ' ')
  if [ "$n" -gt "$CARD_JOB_MAX" ]; then
    echo "refused: the job script is $n bytes; one argument holds 128 KiB on Linux, refused over $CARD_JOB_MAX" >&2
    exit 1
  fi
  echo "$n"
}

# card_bench ARG...: the submission, `ops/run.py bench ARG...`. Under DRY_RUN=1 the same arguments go to
# `run.py bench --check`, which makes the refusals a submission makes (the flavor whitelist and `--any-flavor`, the
# compute capability, the timeout) and submits nothing: a script that would be refused at submission fails its dry
# run. Found on 2026-12-13: a glue job on l4x1 without `--any-flavor` passed its dry run and was refused at launch.
CARD_RUN_PY=${CARD_RUN_PY:-ops/run.py}
card_bench() {
  if [ "${DRY_RUN:-0}" = 1 ]; then
    python3 -I "$CARD_RUN_PY" bench --check "$@" >&2 || { echo "DRY_RUN: ops/run.py bench refuses these arguments" >&2; exit 1; }
  else
    uv run "$CARD_RUN_PY" bench "$@"
  fi
}

# card_job_lib: the text of the job-side functions below, to put before a job's BODY (the card cannot source this
# file).
CARD_JOB_FUNCS=(card_sha card_unpack card_mem_poll card_mem_peak card_server_start card_server_wait card_server_stop
  card_served_want card_served_guard card_identity_gate card_cross_check)
card_job_lib() { declare -f "${CARD_JOB_FUNCS[@]}"; }

# ---------------------------------------------------------------- the job side: run on the card
# card_sha FILE: its sha256.
card_sha() {
  if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

# card_unpack B64 OUT SHA: the inverse of card_pack into OUT, which must be at its pin SHA.
card_unpack() {
  printf '%s' "$1" | base64 -d | gunzip > "$2"
  local s
  s=$(card_sha "$2")
  [ "$s" = "$3" ] || { echo "STOP: $2 is at $s, its pin is $3" >&2; exit 1; }
}

# card_mem_poll FILE: the card's used memory (MiB) every 250 ms into FILE, in the background; CARD_SMI is its pid.
card_mem_poll() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$1" &
  CARD_SMI=$!
}

# card_mem_peak FILE: the peak of a card_mem_poll file in GiB, two decimals; 0.00 when it holds nothing.
card_mem_peak() { awk '/^[0-9]+$/ { if ($1 + 0 > m) m = $1 + 0 } END { printf "%.2f\n", m / 1024 }' "$1"; }

# card_server_start LOG LOCAL HOME ARG...: `llvq serve --local LOCAL ARG...` on 127.0.0.1:${CARD_PORT:-11435}, its
# store in HOME, its log in LOG, in the background; CARD_SRV is its pid.
card_server_start() {
  local log=$1 local=$2 home=$3
  shift 3
  mkdir -p "$home"
  env LLVQ_HOME="$home" LLVQ_HOST="127.0.0.1:${CARD_PORT:-11435}" LLVQ_KEEP_ALIVE=-1 \
    llvq serve --local "$local" "$@" > "$log" 2>&1 &
  CARD_SRV=$!
}

# card_server_wait SECONDS: 0 once the server answers /api/version; 1 when it exits first or SECONDS pass.
card_server_wait() {
  local i
  for i in $(seq 1 "$1"); do
    if curl -sS --max-time 2 "http://127.0.0.1:${CARD_PORT:-11435}/api/version" > /dev/null 2>&1; then return 0; fi
    kill -0 "$CARD_SRV" 2> /dev/null || return 1
    sleep 1
  done
  return 1
}

# card_server_stop: the server and the memory poller stopped and reaped; nothing is left running.
card_server_stop() {
  local p
  for p in "${CARD_SRV:-}" "${CARD_SMI:-}"; do
    if [ -n "$p" ]; then
      kill "$p" 2> /dev/null || true
      wait "$p" 2> /dev/null || true
    fi
  done
  CARD_SRV=
  CARD_SMI=
}

# card_served_want DRAFTER FLAG...: what the log of `llvq serve FLAG...` must hold, one text a line, and a line that
# starts with "!" what it must not hold, derived from the form the flags state. DRAFTER is what the local file names:
# head, dflash2 or none. Every form option must be on the command line (deviation D5 of the sampling prereg): a
# server that leans on the image's defaults is refused here, before it is read. The texts are the load lines of
# llvq-runtime/src/inkling.rs (`spec_line`, `sampled_words`, `load_model`); ops/jobs/test_lib_card.py checks them
# against that file.
card_served_want() {
  local drafter=$1
  shift
  local a prev= spec= samp= rows= pick= rule= q8= win= commit= packs= rmax= glue=
  for a in "$@"; do
    case $prev in
      --rows-max) rmax=$a ;;
      --glue-sums) glue=$a ;;
      --fused-commit) commit=$a ;;
      --fold-packs) packs=$a ;;
      --speculative) spec=$a ;;
      --speculative-sampling) samp=$a ;;
      --spec-rows) rows=$a ;;
      --device-pick) pick=$a ;;
      --spec-rule) rule=$a ;;
      --attn-q8) q8=$a ;;
      --attn-window) win=$a ;;
    esac
    prev=$a
  done
  if [ -z "$spec" ] || [ -z "$samp" ] || [ -z "$q8" ] || [ -z "$win" ]; then
    echo "refused: name --speculative, --speculative-sampling, --attn-q8 and --attn-window on the server's line" >&2
    return 1
  fi
  case $q8 in
    on) echo 'attention: int8 g64' ;;
    off) echo 'attention: BF16' ;;
    *) echo "refused: --attn-q8 $q8" >&2; return 1 ;;
  esac
  # The order of the glue's sums: optional, every script before 2026-12-13 leaves it out; chain named, the options
  # line says so. The tree order (class B, dropped on the L4, D26) is refused by llvq serve since 2026-12-14, so here.
  # inkling-liaison.sh, which served it, ran before that refusal.
  case $glue in
    '') ;;
    chain) echo 'glue sums chain' ; echo '!glue: the sums in the tree order' ;;
    tree) echo "refused: --glue-sums tree; llvq serve refuses it (D26), it is inkrun's measurement mode" >&2; return 1 ;;
    *) echo "refused: --glue-sums $glue" >&2; return 1 ;;
  esac
  case $win in
    full) echo '!--attn-window narrow' ;;
    *) echo "refused: --attn-window $win; the served form is full" >&2; return 1 ;;
  esac
  if [ "$spec" = off ]; then
    if [ -n "$rows$pick$rule$commit$packs$rmax" ] || [ "$samp" != off ]; then
      echo "refused: --speculative off with an option of the loop; llvq serve refuses it" >&2
      return 1
    fi
    echo '!speculative: on'
    return 0
  fi
  if [ "$spec" != on ] || [ -z "$rows" ] || [ -z "$pick" ] || [ -z "$rule" ]; then
    echo "refused: --speculative $spec; name --spec-rows, --device-pick and --spec-rule with --speculative on" >&2
    return 1
  fi
  local knobs words picks who
  case $rule in
    tuned) knobs='5,0.8,0,0,8,0,0,0' ;;
    steady) knobs='5,0.8,0,0,8,0,0,1' ;;
    *) echo "refused: --spec-rule $rule" >&2; return 1 ;;
  esac
  case $samp in
    on) words=' and for sampled answers (speculative sampling)' ;;
    off) words=', sampled answers one token a step (--speculative-sampling off)' ;;
    *) echo "refused: --speculative-sampling $samp" >&2; return 1 ;;
  esac
  case $pick in
    on) picks='on the card (sampled answers on the host)' ;;
    off) picks='on the host' ;;
    *) echo "refused: --device-pick $pick" >&2; return 1 ;;
  esac
  case $rows in
    wide | shared) ;;
    *) echo "refused: --spec-rows $rows" >&2; return 1 ;;
  esac
  case $drafter in
    head) who='drafter 0.' ; echo '!drafter dflash2' ;;
    dflash2) who='drafter dflash2 ' ;;
    *) echo "refused: drafter $drafter with --speculative on" >&2; return 1 ;;
  esac
  echo "speculative: on for greedy answers$words, $who"
  # The pass levers (2026-12-13): named together or not at all; named, the load line ends with them.
  local pass=
  if [ -n "$commit$packs" ]; then
    case $commit in
      on) pass=', commit fused' ;;
      off) pass=', commit per ring' ;;
      *) echo "refused: --fused-commit '$commit'; name --fused-commit and --fold-packs together" >&2; return 1 ;;
    esac
    case $packs in
      on) pass="$pass, packs folded" ;;
      off) pass="$pass, packs kept" ;;
      *) echo "refused: --fold-packs '$packs'; name --fused-commit and --fold-packs together" >&2; return 1 ;;
    esac
  fi
  # The rows bound (2026-12-13), after the pass levers on the load line, so it is named with them.
  if [ -n "$rmax" ]; then
    case $rmax in
      8 | 16) ;;
      *) echo "refused: --rows-max '$rmax'" >&2; return 1 ;;
    esac
    if [ -z "$pass" ]; then
      echo "refused: --rows-max without --fused-commit and --fold-packs; name the three together" >&2
      return 1
    fi
    pass="$pass, rows max $rmax"
  fi
  echo "auto rule $(printf '%s' "$rule" | tr '[:lower:]' '[:upper:]') ($knobs), sources copy-gate+head, rows kernels $rows, greedy picks $picks$pass"
}

# card_served_guard LOG DRAFTER FLAG...: 0 when LOG holds every text card_served_want derives from the flags and
# none of its "!" texts; otherwise 1, naming each one.
card_served_guard() {
  local log=$1
  shift
  local want w miss=
  want=$(card_served_want "$@") || return 1
  while IFS= read -r w; do
    case $w in
      '!'*) if grep -q -F -- "${w#!}" "$log"; then miss="$miss; holds '${w#!}'"; fi ;;
      *) grep -q -F -- "$w" "$log" || miss="$miss; lacks '$w'" ;;
    esac
  done <<< "$want"
  if [ -n "$miss" ]; then
    echo "served-form guard FAILS for $log$miss" >&2
    return 1
  fi
  echo "served-form guard passes for $log"
}

# card_identity_gate PLAIN OTHER N: the greedy answers of two client files (every answer whose "what" starts with
# "greedy", keyed by round, prompt and what) are equal field for field (content, thinking, eval_count, done_reason),
# and there are N of them on each side. Prints the count.
card_identity_gate() {
  python3 - "$1" "$2" "$3" << 'PY'
import json, sys
a, b, n = json.load(open(sys.argv[1]))["answers"], json.load(open(sys.argv[2]))["answers"], int(sys.argv[3])
key = lambda x: (x["round"], x["id"], x["what"])
P = {key(x): x for x in a if x["what"].startswith("greedy")}
X = {key(x): x for x in b if x["what"].startswith("greedy")}
same = sum(1 for k in P if k in X and all(P[k][f] == X[k][f] for f in ("content", "thinking", "eval_count", "done_reason")))
print(f"identity: {same} of {len(P)} answers equal ({len(X)} on the other side, {n} required)")
sys.exit(0 if same == len(P) == len(X) == n else 1)
PY
}

# card_cross_check INKRUN SERVER: inkrun's plain answers of round 0 (a --spec report) against the server's greedy
# answers of round 0 (a client file), whitespace aside. 0 when at least one prompt compares and every one compared is
# the same answer: an inkrun figure is read only beside a server that gives its tokens.
card_cross_check() {
  python3 - "$1" "$2" << 'PY'
import json, sys
i, s = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))["answers"]
srv = {x["id"]: x for x in s if x["round"] == 0 and x["what"] == "greedy"}
flat = lambda t: "".join(t.split())
same = diff = 0
for x in i["runs"]:
    if x["round"] != 0 or x["arm"] != "plain" or x["id"] not in srv:
        continue
    y = srv[x["id"]]
    ok = x.get("text") is not None and len(x["token_ids"]) == y["eval_count"] and flat(x["text"]) == flat(y["thinking"] + y["content"])
    same += ok
    diff += not ok
    print(f"cross-check {x['id']}: inkrun plain {len(x['token_ids'])} tokens, server {y['eval_count']}: {'the same answer' if ok else 'DIFFERENT'}")
print(f"cross-check: {same} the same, {diff} different")
sys.exit(0 if same and not diff else 1)
PY
}
