#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the block drafter's levers (2026-12-12): `inkrun --draft-levers old,prep,fused` under the
# speculative route, the drafter's three paths timed against each other in one process and checked token for token.
#   arms : plain, auto (path old, the published one), auto-prep, auto-fused; auto's rule 5,0.8,0,0,8,0 on the shared
#          rows kernels (`--spec-moe shared --spec-k auto`), the six held-out prompts
#          (ops/inkling/spec-prompts-heldout-2026-12-12.json: two reasoning, two code, two chat), 200 new tokens.
#          Round 0 is the gates, then three timed rounds, the arm order rotated a prompt and a round. In base, then
#          under `--attn-q8 on --p1 five`.
#   gates: every drafted generation equals plain (`gate_identical`); at every position of a plain decode of every
#          prompt, the longest chain (7 drafts) drafted under prep and under fused equals old's, tokens and the bits of
#          the drafter's probabilities, each path committing the same taps on its own context (`draft_identical`);
#          the drafting and the commits of that check under the kernel profile (`draft_census`).
# FLAVOR=l40sx1 or l4x1 (default).
# Preregistered: proofs/preregistration-inkling-draft-levers-2026-12-12.md.
# Cost, estimated: 14 to 18 minutes, $0.42 to $0.54 on l40sx1; 20 to 26 minutes, $0.27 to $0.35 on l4x1; 35-minute
# timeout, so at most $1.05 on l40sx1 and $0.47 on l4x1.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-draft-levers-2026-12-12.md
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=3
ROWS_ROUNDS=0
AUTO=${AUTO:-5,0.8,0,0,8,0}
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
# The prompt ids and the drafter's shape travel inside the job script, checked on the card by sha256.
SPEC_PROMPTS_B64=$(base64 < ops/inkling/spec-prompts-heldout-2026-12-12.json | tr -d '\n')
SPEC_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-heldout-2026-12-12.json | cut -d' ' -f1)
MTP_CONFIG_B64=$(base64 < ops/inkling/mtp-config-2026-12-11.json | tr -d '\n')
MTP_CONFIG_SHA=$(shasum -a 256 ops/inkling/mtp-config-2026-12-11.json | cut -d' ' -f1)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
# The SHA-256 of the decoded int8 values on the native file (docs/mesures/inkling-attn-int8-mac-2026-12-11.txt).
Q8_DIGEST=d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71
OUT_NAME=inkling-draft-levers-$FLAVOR-2026-12-12
EVENTS=${EVENTS:-off}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
TIMEOUT=${TIMEOUT:-35m}
LAYERS=24
# The pins of the inputs, as ops/inkling/stage-first-card.sh printed them on 2026-11-22.
TEXTONLY_SHA=${TEXTONLY_SHA:-aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8}
CONFIG_SHA=${CONFIG_SHA:-3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff}
TOKENS_SHA=${TOKENS_SHA:-0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf}
MANIFEST_SHA=${MANIFEST_SHA:-2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1}
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  for P in "$PREREG"; do
    { test -f "$P" && test -f "$P.ots"; } || { echo "refused: $P(.ots) missing" >&2; exit 1; }
    git diff --quiet HEAD -- "$P" "$P.ots" || { echo "refused: $P differs from its commit" >&2; exit 1; }
    git ls-files --error-unmatch "$P" "$P.ots" > /dev/null 2>&1 || { echo "refused: $P(.ots) not committed" >&2; exit 1; }
  done
  # every input in the bucket, by name and size, before a card is rented
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 mtp/mtp.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  for f in tables/unembed.q4g64.llvqraw windows/w0.json; do
    hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/$(dirname "$f")/" 2>/dev/null | grep -q "/$(basename "$f")\$" \
      || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  if hf buckets ls "hf://buckets/$BUCKET/${O#/out/}/" 2>/dev/null | grep -v '^(empty)$' | grep -q .; then
    echo "refused: ${O#/out/}/ already exists" >&2; exit 1
  fi
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this prereg>}
  NOW=$(uv run --quiet --with huggingface_hub python -c \
    'from huggingface_hub import HfApi; print(HfApi().space_info("Pier-Jean/llvq-runner-cuda").sha)')
  [ "$NOW" = "$IMAGE_SHA" ] || { echo "refused: the Space is at $NOW, expected $IMAGE_SHA" >&2; exit 1; }
  echo "bucket inputs present; image $NOW"
fi

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nROWS_ROUNDS=%q\nAUTO=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nQ8_DIGEST=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$ROWS_ROUNDS" "$AUTO" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$Q8_DIGEST" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code (stage A deviation 1). The pipe's
# status is grep's alone, so pipefail cannot turn a present message into a stop.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='at most kmax, prior'; probe --spec 0 --spec-prompts x --mtp x --mtp-config x --spec-k auto --spec-auto 3,0.2,0,4,2,0 \
  || { echo 'STOP: this inkrun has no six-field --spec-auto' >&2; exit 1; }
grep -a -q 'moe_shared_wide' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no shared experts' >&2; exit 1; }
grep -a -q 'glue_router_rows_w' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no wide router' >&2; exit 1; }
grep -a -q 'tv_emb_q4_xf_rows' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no wide head' >&2; exit 1; }
grep -a -q 'moe_slots_wide' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no wide experts' >&2; exit 1; }
grep -a -q 'NVRTC attn rows q8 unit' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no int8 rows step' >&2; exit 1; }
grep -a -q 'ad_products_rows_q8d' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no dequantize-once rows' >&2; exit 1; }
PROBE_MSG='auto arms of --spec, so --spec and --spec-auto'; probe --draft-levers old,prep,fused \
  || { echo 'STOP: this inkrun has no --draft-levers' >&2; exit 1; }
grep -a -q 'NVRTC draft unit' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no draft unit' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
df -h "${SCRATCH:-/scratch}" /tmp | tee "$O/disk.txt"
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers"
date -u | tee "$O/clock.txt"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/tokens.json" "$IN/codes.sha256" "$L/"
test "$(stat -c %s "$L/model.safetensors")" = "$TEXTONLY_BYTES"
for i in $(seq 0 $((LAYERS - 1))); do tar -xf "$IN/layers/L$(printf %02d "$i").tar" -C "$L/layers"; done
test "$(sha256sum "$L/config.json" | cut -d' ' -f1)" = "$CONFIG_SHA"
test "$(sha256sum "$L/model.safetensors" | cut -d' ' -f1)" = "$TEXTONLY_SHA"
test "$(sha256sum "$L/tokens.json" | cut -d' ' -f1)" = "$TOKENS_SHA"
test "$(sha256sum "$L/codes.sha256" | cut -d' ' -f1)" = "$MANIFEST_SHA"
(cd "$L/layers" && sha256sum --quiet -c ../codes.sha256) 2>&1 | tee "$O/codes-check.txt"
test "$(grep -c . "$L/codes.sha256")" = "$((LAYERS * 129))"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" | tee "$O/files.sha256"
cp "$IN/tables/unembed.q4g64.llvqraw" "$L/"
test "$(sha256sum "$L/unembed.q4g64.llvqraw" | cut -d' ' -f1)" = "$UNEMBED_TABLE_SHA"
cp "$IN/windows/w0.json" "$L/"
test "$(sha256sum "$L/w0.json" | cut -d' ' -f1)" = "$W0_SHA"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(sha256sum "$L/mtp.safetensors" | cut -d' ' -f1)" = "$MTP_SHA"
printf '%s' "$SPEC_PROMPTS_B64" | base64 -d > "$L/spec-prompts.json"
printf '%s' "$MTP_CONFIG_B64" | base64 -d > "$L/mtp-config.json"
test "$(sha256sum "$L/spec-prompts.json" | cut -d' ' -f1)" = "$SPEC_PROMPTS_SHA"
test "$(sha256sum "$L/mtp-config.json" | cut -d' ' -f1)" = "$MTP_CONFIG_SHA"
sha256sum "$L/unembed.q4g64.llvqraw" "$L/w0.json" "$L/mtp.safetensors" "$L/spec-prompts.json" "$L/mtp-config.json" | tee -a "$O/files.sha256"
date -u | tee -a "$O/clock.txt"
RC=0
# One inkrun, capped: `run NAME CAP_MINUTES ARGS...` under the whole stack and the spec route's cache settings.
run() {
  local arm=$1 cap=$2; shift 2
  echo "== inkrun $arm ($*) =="
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/unembed.q4g64.llvqraw" --events "$EVENTS" \
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
stop() { echo "STOP: $*" | tee -a "$O/summary.txt"; date -u | tee -a "$O/clock.txt"; ls -la "$O"; exit "$([ "$RC" = 0 ] && echo 1 || echo "$RC")"; }
SPEC=(--tokens "$L/tokens.json" --spec-prompts "$L/spec-prompts.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json"
      --spec-per-kind 2 --spec-moe shared --spec-k auto --spec-auto "$AUTO" --draft-levers old,prep,fused)
Q8FIVE=(--attn-q8 on --p1 five)

# ---- preflight: 16 tokens under q8+five, every arm and both gates; the job stops on a failure
run spec-pre 4 "${SPEC[@]}" "${Q8FIVE[@]}" --spec 0 --spec-max-new 16
[ "$RC" = 0 ] || stop "the draft levers preflight failed"
# ---- the measurement: base, then q8+five
run spec-base 12 "${SPEC[@]}" --spec "$SPEC_ROUNDS" --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-base.txt" | grep -v 'spec round' | sed 's/^/base: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under base failed (a gate or the run)"
run spec-q8five 12 "${SPEC[@]}" "${Q8FIVE[@]}" --spec "$SPEC_ROUNDS" --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-q8five.txt" | grep -v 'spec round' | sed 's/^/q8+five: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under q8+five failed (a gate or the run)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
for cfg, label in (("base", "base"), ("q8five", "q8+five")):
    r = rep(f"spec-{cfg}")
    if not r:
        print(f"== {label}: no report"); continue
    print(f"== {label}: token gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches); "
          f"draft gate {'PASSES' if r['draft_identical'] else 'FAILS'} over {r['draft_check_positions']} positions; "
          f"fused unit {r['draft_fused_unit_sha256']}")
    for m in r["draft_mismatches"]:
        print(f"  draft mismatch {m['kind']} {m['id']} {m['lever']}: {m['differ']} of {m['positions']} positions, first at {m['first_position']}")
    for kind in ("reasoning", "code", "chat"):
        per = r["summary"].get(kind, {})
        line = [f"plain {per.get('plain', {}).get('tok_per_s_median', float('nan')):.1f}",
                f"auto {per.get('auto', {}).get('tok_per_s_median', float('nan')):.1f}"]
        for arm in ("auto-prep", "auto-fused"):
            v = per.get(arm)
            if v:
                lo, hi = v["over_auto_range"]
                keep = "KEPT" if kind == "reasoning" and v["over_auto_median"] >= 1.03 else ""
                line.append(f"{arm} {v['tok_per_s_median']:.1f} x{v['over_auto_median']:.3f} [{lo:.3f}, {hi:.3f}] over auto {keep}")
        print(f"  {kind:9s} " + "; ".join(line))
    for lever, rows in r["draft_census"].items():
        top = sorted(rows, key=lambda x: -x["secs"])[:10]
        print(f"  census {lever}: " + ", ".join(f"{x['name']} {x['calls']} calls {1e3 * x['secs']:.1f} ms" for x in top))
PY
ls -la "$O"
exit $RC
JOB

if [ "$DRY" = 1 ]; then
  JOBSCRIPT="set -euo pipefail
$PRE
$BODY"
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses; nothing launched" >&2
  grep -q -- '--bin inkrun' ops/Dockerfile.cuda && grep -q '/src/target/release/inkrun' ops/Dockerfile.cuda \
    || { echo "DRY_RUN: inkrun is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  python3 -I ops/check_image_lists.py
  exit 0
fi

# This job compares arms on one card, never across cards, hence --any-flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/Pier-Jean/llvq-runner-cuda \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-draft-levers-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
