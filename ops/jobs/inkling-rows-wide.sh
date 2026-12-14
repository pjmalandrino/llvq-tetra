#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the wide rows kernels of the verification pass and `--spec-k auto`, on one card, in one
# image, short (under 15 minutes on an L4). In this order, so that an early stop still leaves the most useful numbers:
#   rows : `--rows-ab 3` at a 500-token context of w0, rows 1, 2, 4, 8, the old rows kernels (f<T>) against the wide
#          ones (w<T>), three calls an arm a round, arm order rotated: each row's logits against the one-row reference
#          bit for bit, the commit check under both kernel sets, the ratio over the served step, the kernel census of
#          d1, f4, w4, f8, w8. Then the same at rows 4 and 8 under `--attn-q8 on --p1 best`.
#   spec : preflight `--spec 0 --spec-max-new 16 --spec-k 3,auto --spec-moe wide`; then plain against w3, w5 and
#          auto on a reasoning, a code and a chat prompt, 200 new tokens, the token gate every round, one timed round,
#          in base and in `--attn-q8 on --p1 best`.
# FLAVOR=l4x1 (default) or l40sx1. SPEC_ROUNDS=1, ROWS_ROUNDS=3 by default.
# Preregistered: proofs/preregistration-inkling-rows-wide-2026-12-12.md.
# Cost, estimated: 11 to 14 minutes, $0.15 to $0.19 on l4x1 at 0.80 $/h; 25-minute timeout, so at most $0.34.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-rows-wide-2026-12-12.md
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=${SPEC_ROUNDS:-1}
ROWS_ROUNDS=${ROWS_ROUNDS:-3}
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
# The prompt ids and the drafter's shape travel inside the job script, checked on the card by sha256.
SPEC_PROMPTS_B64=$(base64 < ops/inkling/spec-prompts-2026-12-11.json | tr -d '\n')
SPEC_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-2026-12-11.json | cut -d' ' -f1)
MTP_CONFIG_B64=$(base64 < ops/inkling/mtp-config-2026-12-11.json | tr -d '\n')
MTP_CONFIG_SHA=$(shasum -a 256 ops/inkling/mtp-config-2026-12-11.json | cut -d' ' -f1)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
# The SHA-256 of the decoded int8 values on the native file (docs/mesures/inkling-attn-int8-mac-2026-12-11.txt).
Q8_DIGEST=d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71
OUT_NAME=inkling-rows-wide-$FLAVOR-2026-12-12
EVENTS=${EVENTS:-off}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
TIMEOUT=${TIMEOUT:-25m}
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

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nROWS_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nQ8_DIGEST=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$ROWS_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$Q8_DIGEST" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code (stage A deviation 1). The pipe's
# status is grep's alone, so pipefail cannot turn a present message into a stop.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='--spec-auto 0,0.25,8: kmax,stop_p,plain_run, with auto in --spec-k'; probe --spec-auto 0,0.25,8 \
  || { echo 'STOP: this inkrun has no --spec-auto (an image before the wide rows)' >&2; exit 1; }
grep -a -q 'tv_emb_q4_xf_rows' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no wide head' >&2; exit 1; }
grep -a -q 'moe_slots_wide' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no wide experts' >&2; exit 1; }
grep -a -q 'NVRTC attn rows q8 unit' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no int8 rows step' >&2; exit 1; }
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
SPEC=(--tokens "$L/tokens.json" --spec-prompts "$L/spec-prompts.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json")
ROWS=(--tokens "$L/w0.json" --prompt-key ids --contexts 500 --reps 3 --rows-kinds f,w)

# ---- rows: old against wide, base first (the target), then under q8+best
run rows-base 5 "${ROWS[@]}" --rows-ab "$ROWS_ROUNDS" --rows 1,2,4,8
[ "$RC" = 0 ] || stop "rows-ab base failed"
# ---- spec preflight: the wide rows and auto, 16 tokens; the job stops on a failed gate
run spec-pre 4 "${SPEC[@]}" --spec 0 --spec-max-new 16 --spec-k 3,auto --spec-moe wide
[ "$RC" = 0 ] || stop "the spec preflight failed"
run spec-base 7 "${SPEC[@]}" --spec "$SPEC_ROUNDS" --spec-k 3,5,auto --spec-moe wide --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-base.txt" | grep -v 'spec round' | sed 's/^/base: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under base failed (the gate or the run)"
run spec-q8best 7 "${SPEC[@]}" --attn-q8 on --p1 best --spec "$SPEC_ROUNDS" --spec-k 3,5,auto --spec-moe wide --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-q8best.txt" | grep -v 'spec round' | sed 's/^/q8+best: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under q8+best failed (the gate or the run)"
run rows-q8best 4 "${ROWS[@]}" --attn-q8 on --p1 best --rows-ab "$ROWS_ROUNDS" --rows 4,8
[ "$RC" = 0 ] || stop "rows-ab q8+best failed"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
for name in ("rows-base", "rows-q8best"):
    r = rep(name)
    if not r:
        print(f"== {name}: no report"); continue
    for c in r["contexts"]:
        print(f"== {name}, context {c['context']}: memory at the end {c['memory_end'].get('used', 0) / 1e9:.3f} GB")
        for a in c["arms"]:
            q = a["ratio_over_dseq"]
            print(f"  {a['arm']:5s} {1e3 * a['median_seconds']:8.2f} ms  {q['median']:7.3f} decode steps  range "
                  f"[{q['range'][0]:.3f}, {q['range'][1]:.3f}]  same logits every call {a['logits_same_every_call']}")
        bad = [x for x in c.get("ft_commit_check", []) if not x["bit_identical"]]
        print(f"  commit check: {len(c.get('ft_commit_check', []))} cases, {len(bad)} not bit-identical {bad if bad else ''}")
        for x in c["rows_vs_one_row_reference"]:
            rows = x["rows"]
            print(f"  {x['arm']:5s} vs one-row: bit-identical {sum(r['bit_identical'] for r in rows)}/{len(rows)}, "
                  f"argmax equal {sum(r['same_argmax'] for r in rows)}/{len(rows)}, max |diff| {max(r['max_abs_diff'] for r in rows):.4g}")
        for arm, ce in c["census"].items():
            ks = sorted(ce["kernels"], key=lambda k: -k["seconds"])[:10]
            print(f"  census {arm}: {ce['counted_launches']} counted launches; " + ", ".join(
                f"{k['kernel']} {k['launches']}x {1e3 * k['seconds']:.2f} ms" for k in ks))
for name in ("spec-base", "spec-q8best"):
    r = rep(name)
    if not r:
        print(f"== {name}: no report"); continue
    m = r["memory"]
    print(f"== {name}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches); "
          f"largest used after a generation {m['used_max_after_a_generation'] / 1e9:.3f} GB")
    for kind in ("reasoning", "code", "chat"):
        per = r["summary"].get(kind, {})
        plain = per.get("plain", {})
        print(f"  {kind:9s} plain {plain.get('tok_per_s_median', float('nan')):6.1f} tok/s; " + "; ".join(
            f"{k} {v['tok_per_s_median']:.1f} tok/s x{v['ratio_median']:.3f} {v['tokens_per_pass']:.2f}/pass"
            for k, v in per.items() if k != "plain"))
    for x in r["runs"]:
        if x["arm"] == "auto" and x["round"] > 0:
            print(f"  auto {x['kind']:9s} drafts chosen a pass {x['chosen']}, kept {x['hist']}")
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
  --name "inkling-rows-wide-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
