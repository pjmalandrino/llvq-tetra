#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the copy drafter (2026-12-12): drafts copied from the prompt and the text emitted so far
# (`inkrun --spec-draft`, llvq-llm/src/inkling/copy.rs and spec_auto.rs), verified by the rows pass as the head's are.
# Arms of every spec run: plain, auto (the head, rule 5,0.8,0,0,8,0), auto-copy-follow, auto-copy-follow+head, in one
# process, the order rotated a prompt and a round, round 0 the token gate (every arm against plain), then 3 timed.
#   pre  : q8+five (`--attn-q8 on --p1 five`), the first two edit prompts, 400 new tokens, round 0 only: the gate of
#          the copy arms under the int8 rows (the copies start after the model's preamble, about 250 tokens).
#   edit : base, the first two edit prompts of ops/inkling/spec-prompts-copy-edit-2026-12-12.json (Python and
#          TypeScript, a whole file rewritten with one rename), 2,400 new tokens (the preamble and the whole file).
#   held : base, the six held-out prompts (ops/inkling/spec-prompts-heldout-2026-12-12.json), 200 new tokens.
#   mem  : base, a 2,000-token prompt of w0, the four arms, 64 new tokens, the drafter loaded, `--peak-probe on`.
# FLAVOR=l40sx1 (default) or l4x1.
# Preregistered: proofs/preregistration-inkling-copy-cuda-2026-12-12.md.
# Duration, computed (prereg section Cost): edit 2 prompts x 4 rounds x (2,300 tokens at 63, 85, 95 and 100 tok/s,
# plus four 2,100-token prefills) = 8 x 116 s = 15.5 min; held 24 x 9 s = 3.6 min; pre 1 min; mem 0.5 min; four
# model loads 4 min; inputs and oracle 4 min: about 28 minutes on l40sx1, $0.84 at 1.80 $/h (estimated). Trimmed to
# fit 30 minutes: edits on two prompts of four and in base only (q8+five keeps its gate, no timing), held-out and
# memory in base only. On l4x1 about twice as long (55 min, $0.73). Timeout 45 min on l40sx1 (at most $1.35) and
# 75 min on l4x1 (at most $1.00).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-copy-cuda-2026-12-12.md
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
EDIT_PER_KIND=2
EDIT_MAX_NEW=2400
DRAFT=copy-follow,copy-follow+head
AUTO=${AUTO:-5,0.8,0,0,8,0}
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
# The prompt ids and the drafter's shape travel inside the job script, checked on the card by sha256.
SPEC_PROMPTS_B64=$(base64 < ops/inkling/spec-prompts-heldout-2026-12-12.json | tr -d '\n')
SPEC_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-heldout-2026-12-12.json | cut -d' ' -f1)
EDIT_PROMPTS_B64=$(base64 < ops/inkling/spec-prompts-copy-edit-2026-12-12.json | tr -d '\n')
EDIT_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-copy-edit-2026-12-12.json | cut -d' ' -f1)
MTP_CONFIG_B64=$(base64 < ops/inkling/mtp-config-2026-12-11.json | tr -d '\n')
MTP_CONFIG_SHA=$(shasum -a 256 ops/inkling/mtp-config-2026-12-11.json | cut -d' ' -f1)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
# The SHA-256 of the decoded int8 values on the native file (docs/mesures/inkling-attn-int8-mac-2026-12-11.txt).
Q8_DIGEST=d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71
OUT_NAME=inkling-copy-$FLAVOR-2026-12-12
EVENTS=${EVENTS:-off}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
if [ "$FLAVOR" = l4x1 ]; then TIMEOUT=${TIMEOUT:-75m}; else TIMEOUT=${TIMEOUT:-45m}; fi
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

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nEDIT_PROMPTS_B64=%q\nEDIT_PROMPTS_SHA=%q\nEDIT_PER_KIND=%q\nEDIT_MAX_NEW=%q\nDRAFT=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nAUTO=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nQ8_DIGEST=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$EDIT_PROMPTS_B64" "$EDIT_PROMPTS_SHA" "$EDIT_PER_KIND" "$EDIT_MAX_NEW" "$DRAFT" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$AUTO" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$Q8_DIGEST" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code (stage A deviation 1). The pipe's
# status is grep's alone, so pipefail cannot turn a present message into a stop.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='at most kmax, prior'; probe --spec 0 --spec-prompts x --mtp x --mtp-config x --spec-k auto --spec-auto 3,0.2,0,4,2,0 \
  || { echo 'STOP: this inkrun has no six-field --spec-auto' >&2; exit 1; }
PROBE_MSG='the sources of the auto arms of --spec'; probe --spec-draft copy-follow \
  || { echo 'STOP: this inkrun has no --spec-draft' >&2; exit 1; }
grep -a -q 'moe_shared_wide' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no shared experts' >&2; exit 1; }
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
printf '%s' "$EDIT_PROMPTS_B64" | base64 -d > "$L/edit-prompts.json"
test "$(sha256sum "$L/edit-prompts.json" | cut -d' ' -f1)" = "$EDIT_PROMPTS_SHA"
printf '%s' "$MTP_CONFIG_B64" | base64 -d > "$L/mtp-config.json"
test "$(sha256sum "$L/spec-prompts.json" | cut -d' ' -f1)" = "$SPEC_PROMPTS_SHA"
test "$(sha256sum "$L/mtp-config.json" | cut -d' ' -f1)" = "$MTP_CONFIG_SHA"
sha256sum "$L/unembed.q4g64.llvqraw" "$L/w0.json" "$L/mtp.safetensors" "$L/spec-prompts.json" "$L/edit-prompts.json" "$L/mtp-config.json" | tee -a "$O/files.sha256"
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
ARMS=(--spec-moe shared --spec-k auto --spec-auto "$AUTO" --spec-draft "$DRAFT")
COMMON=(--tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json")
Q8FIVE=(--attn-q8 on --p1 five)
# the 2,000-token prompt of the memory reading: the first 2,000 ids of w0, as a spec prompt
python3 - "$L" <<'PY' | tee "$O/mem-prompt.txt"
import json, sys
d = sys.argv[1]
ids = json.load(open(f"{d}/w0.json"))["ids"][:2000]
assert len(ids) == 2000, len(ids)
json.dump({"stop": [200010], "prompts": [{"kind": "reasoning", "id": "w0-2000", "ids": ids}]}, open(f"{d}/mem-prompt.json", "w"))
print("memory prompt: 2000 ids of w0")
PY

# ---- preflight: the copy arms under q8+five on the edit prompts, 400 tokens (past the preamble), round 0 only
run pre-q8five 6 "${COMMON[@]}" --spec-prompts "$L/edit-prompts.json" "${Q8FIVE[@]}" "${ARMS[@]}" --spec 0 \
  --spec-per-kind "$EDIT_PER_KIND" --spec-max-new 400
[ "$RC" = 0 ] || stop "the preflight under q8+five failed (the gate or the run)"
# ---- edits, base: the whole file
run edit-base 26 "${COMMON[@]}" --spec-prompts "$L/edit-prompts.json" "${ARMS[@]}" --spec "$SPEC_ROUNDS" \
  --spec-per-kind "$EDIT_PER_KIND" --spec-max-new "$EDIT_MAX_NEW"
grep 'inkrun: spec ' "$O/inkrun-edit-base.txt" | grep -v 'spec round' | sed 's/^/edit base: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "edits under base failed (the gate or the run)"
# ---- held-out reasoning, code, chat, base
run held-base 8 "${COMMON[@]}" --spec-prompts "$L/spec-prompts.json" "${ARMS[@]}" --spec "$SPEC_ROUNDS" \
  --spec-per-kind 2 --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-held-base.txt" | grep -v 'spec round' | sed 's/^/held base: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "the held-out prompts under base failed (the gate or the run)"
# ---- memory, measured, drafter loaded, every arm after a 2,000-token prompt
run mem-base 3 "${COMMON[@]}" --spec-prompts "$L/mem-prompt.json" "${ARMS[@]}" --spec 0 --spec-max-new 64 --peak-probe on
[ "$RC" = 0 ] || stop "memory under base failed"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
COPY = ("auto-copy-follow", "auto-copy-follow+head")
for name in ("pre-q8five", "edit-base", "held-base", "mem-base"):
    r = rep(name)
    if not r:
        print(f"== {name}: no report"); continue
    print(f"== {name}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches), "
          f"{len(r['prompts'])} prompts, max_new {r['max_new']}, arms {r['arms']}")
keep = []
for name, kinds in (("edit-base", ("edit",)), ("held-base", ("reasoning", "code", "chat"))):
    r = rep(name)
    if not r:
        continue
    for kind in kinds:
        per = r["summary"].get(kind, {})
        plain = per.get("plain", {})
        print(f"  {kind:9s} plain {plain.get('tok_per_s_median', float('nan')):6.1f} tok/s")
        for arm in ("auto",) + COPY:
            v = per.get(arm)
            if not v:
                print(f"    {arm}: no figure"); continue
            line = (f"    {arm:22s} {v['tok_per_s_median']:6.1f} tok/s  x{v['ratio_median']:.3f} "
                    f"[{v['ratio_range'][0]:.3f}, {v['ratio_range'][1]:.3f}] over plain, {v['tokens_per_pass']:.2f} tokens a pass")
            if "over_auto_median" in v:
                lo, hi = v["over_auto_range"]
                line += f"; x{v['over_auto_median']:.3f} [{lo:.3f}, {hi:.3f}] over auto"
                line += f"; copied passes {v.get('copy_passes')}/{v.get('passes')}, copies kept {v.get('copy_accepted')}/{v.get('copy_drafted')}"
                keep.append((kind, arm, v["over_auto_median"], lo))
            print(line)
print("== keep criterion (prereg): edit, copy-follow or copy-follow+head >= 1.25 x auto in the median and every round > 1.10;")
print("   reasoning, code, chat: copy-follow+head >= 0.98 x auto in the median")
ed = [k for k in keep if k[0] == "edit" and k[2] >= 1.25 and k[3] > 1.10]
ot = {k[0]: k[2] >= 0.98 for k in keep if k[0] != "edit" and k[1] == "auto-copy-follow+head"}
print(f"   edit: {'MET by ' + ', '.join(k[1] for k in ed) if ed else 'NOT met'}; "
      + "; ".join(f"{k}: {'met' if v else 'NOT met'}" for k, v in ot.items()))
r = rep("mem-base")
if r:
    m = r["memory"]
    peak = (m.get("peak_probe") or {}).get("whole_run") or 0
    print(f"== memory base, 2,000-token prompt, drafter loaded, four arms of 64 tokens: used after a generation "
          f"{m['used_max_after_a_generation'] / 1e9:.3f} GB, peak {peak / 1e9:.3f} GB: "
          f"{'inside' if 0 < peak < 16e9 else 'NOT inside'} 16 GB (measured, driver total minus free)")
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
  --name "inkling-copy-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
