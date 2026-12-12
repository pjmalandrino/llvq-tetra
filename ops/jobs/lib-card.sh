# Shared preflight of the Inkling card scripts, sourced by a script from the repository root:
#   . ops/jobs/lib-card.sh
# Audit S18 (docs/archive/audit-code-2026-12-12.md). Only scripts written after 2026-12-12 source it: the 32 earlier
# scripts are named by stamped preregs and stay as they ran. Every function prints its refusal and exits 1.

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
