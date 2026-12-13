# Shared preflight of the Inkling card scripts, sourced by a script from the repository root:
#   . ops/jobs/lib-card.sh
# Audit S18 (docs/archive/audit-code-2026-12-12.md). Only scripts written after 2026-12-12 source it: the 32 earlier
# scripts are named by stamped preregs and stay as they ran. Every function prints its refusal and exits 1.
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
  for f in "$@"; do
    hf buckets ls "hf://buckets/$bucket/$dir/$(dirname "$f")/" 2>/dev/null | grep -q "/$(basename "$f")\$" \
      || { echo "refused: $f absent from $dir/" >&2; exit 1; }
  done
}

# card_out_is_new BUCKET DIR: the output directory does not exist yet in the bucket.
card_out_is_new() {
  if hf buckets ls "hf://buckets/$1/$2/" 2>/dev/null | grep -v '^(empty)$' | grep -q .; then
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
      --spec | --spec-trace | --draft-levers | --q8-ab | --p1-ab | --rows-ab) timing=$a ;;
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
