#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the consolidated headline of the speculative decode (2026-12-12): every lever kept today in
# one table, configuration by usage. Decides nothing new.
#   arms : plain and auto, auto on the fused drafter (`inkrun --draft-path fused`), rule 5,0.8,0,0,8,0 on the shared
#          rows kernels (`--spec-moe shared --spec-k auto`), in one process, the order rotated a prompt and a round;
#          round 0 the token gate (every drafted generation equals plain), then 3 timed rounds.
#   configurations: base, and q8+five (`--attn-q8 on --p1 five`).
#   usages: edit, the first two prompts of ops/inkling/spec-prompts-copy-edit-2026-12-12.json (Python 2,109 and
#          TypeScript 1,743 prompt tokens, a whole file rewritten with one rename), 2,400 new tokens; reasoning, code,
#          chat, the six held-out prompts (ops/inkling/spec-prompts-heldout-2026-12-12.json), 200 new tokens.
#   memory: `--peak-probe on`, drafter loaded, both arms, both configurations, round 0 and one more (the first drafted
#          generation of a process stays on plain steps): a 2,000-token prompt of w0 with 64 new tokens, and the
#          Python edit prompt with 2,400 new tokens, 4,509 positions, the largest context of the bench.
# FLAVOR=l40sx1 (default) or l4x1.
# Preregistered: proofs/preregistration-inkling-headline-final-2026-12-12.md.
# Duration, estimated from the raw files of the copy and draft-levers jobs (prereg section Duration): every arm of
# every round prefills its prompt again, 18.1 s and 14.8 s for the two edit prompts on the L40S (measured), the
# error that put the copy job at 34.4 minutes against 28. Edits 11.6 min under q8+five and 12.4 in base, held-out
# 6.2, memory 3.7, edit peak 8.4, inputs 2.2: about 45 minutes on l40sx1, 42 to 50, $1.35 at 1.80 $/h. On l4x1 about
# 75 minutes, $1.00 at 0.80 $/h. Timeout 65 min on l40sx1 (at most $1.95) and 110 min on l4x1 (at most $1.47).
# Two edit prompts of four: the other two would add about 25 minutes and $0.75 on the L40S.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-headline-final-2026-12-12.md
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
EDIT_PER_KIND=2
EDIT_MAX_NEW=2400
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
OUT_NAME=inkling-headline-final-$FLAVOR-2026-12-12
EVENTS=${EVENTS:-off}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
# The job's timeout, and each inkrun's cap in minutes (memory, held-out, edits, edit peak), about 1.5 times its estimate.
if [ "$FLAVOR" = l4x1 ]; then
  TIMEOUT=${TIMEOUT:-110m}; CAPS="5 9 34 11"
else
  TIMEOUT=${TIMEOUT:-65m}; CAPS="4 6 19 7"
fi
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

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nEDIT_PROMPTS_B64=%q\nEDIT_PROMPTS_SHA=%q\nEDIT_PER_KIND=%q\nEDIT_MAX_NEW=%q\nCAPS=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nAUTO=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nQ8_DIGEST=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$EDIT_PROMPTS_B64" "$EDIT_PROMPTS_SHA" "$EDIT_PER_KIND" "$EDIT_MAX_NEW" "$CAPS" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$AUTO" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$Q8_DIGEST" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code (stage A deviation 1). The pipe's
# status is grep's alone, so pipefail cannot turn a present message into a stop.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='at most kmax, prior'; probe --spec 0 --spec-prompts x --mtp x --mtp-config x --spec-k auto --spec-auto 3,0.2,0,4,2,0 \
  || { echo 'STOP: this inkrun has no six-field --spec-auto' >&2; exit 1; }
PROBE_MSG='the drafter of the auto arms of --spec'; probe --draft-path fused \
  || { echo 'STOP: this inkrun has no --draft-path' >&2; exit 1; }
grep -a -q 'NVRTC draft unit' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no draft unit' >&2; exit 1; }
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
read -r CAP_MEM CAP_HELD CAP_EDIT CAP_PEAK <<< "$CAPS"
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
# a run's gate and path, read from its report: the job stops unless both hold
gated() {
  python3 - "$O/inkrun-$1.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
ok = r["gate_identical"] and r["draft_path"] == "fused" and r["arms"] == ["plain", "auto"]
print(f"{sys.argv[1]}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches), "
      f"path {r['draft_path']}, arms {r['arms']}, fused unit {r['draft_fused_unit_sha256']}")
sys.exit(0 if ok else 1)
PY
}
ARMS=(--spec-moe shared --spec-k auto --spec-auto "$AUTO" --draft-path fused)
COMMON=(--tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json")
Q8FIVE=(--attn-q8 on --p1 five)
# the memory prompts: the first 2,000 ids of w0; the Python edit prompt alone (the longest of the two edits run)
python3 - "$L" <<'PY' | tee "$O/mem-prompt.txt"
import json, sys
d = sys.argv[1]
ids = json.load(open(f"{d}/w0.json"))["ids"][:2000]
assert len(ids) == 2000, len(ids)
json.dump({"stop": [200010], "prompts": [{"kind": "reasoning", "id": "w0-2000", "ids": ids}]}, open(f"{d}/mem-prompt.json", "w"))
e = json.load(open(f"{d}/edit-prompts.json"))
p = e["prompts"][0]
assert p["id"] == "edit-py-ledger" and len(p["ids"]) == 2109, (p["id"], len(p["ids"]))
json.dump({"stop": e["stop"], "prompts": [p]}, open(f"{d}/peak-prompt.json", "w"))
print("memory prompts: 2000 ids of w0; edit-py-ledger, 2109 ids")
PY

# ---- q8+five
run mem-q8five "$CAP_MEM" "${COMMON[@]}" --spec-prompts "$L/mem-prompt.json" "${Q8FIVE[@]}" "${ARMS[@]}" --spec 1 \
  --spec-max-new 64 --peak-probe on
gated mem-q8five | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "memory 2,000 under q8+five failed (the gate, the path or the run)"
run held-q8five "$CAP_HELD" "${COMMON[@]}" --spec-prompts "$L/spec-prompts.json" "${Q8FIVE[@]}" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-max-new 200
gated held-q8five | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "held-out under q8+five failed"
run edit-q8five "$CAP_EDIT" "${COMMON[@]}" --spec-prompts "$L/edit-prompts.json" "${Q8FIVE[@]}" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind "$EDIT_PER_KIND" --spec-max-new "$EDIT_MAX_NEW"
gated edit-q8five | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "edits under q8+five failed"
# ---- base
run held-base "$CAP_HELD" "${COMMON[@]}" --spec-prompts "$L/spec-prompts.json" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-max-new 200
gated held-base | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "held-out under base failed"
run edit-base "$CAP_EDIT" "${COMMON[@]}" --spec-prompts "$L/edit-prompts.json" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind "$EDIT_PER_KIND" --spec-max-new "$EDIT_MAX_NEW"
gated edit-base | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "edits under base failed"
# ---- memory at the largest context, then at 2,000 in base
run peak-q8five "$CAP_PEAK" "${COMMON[@]}" --spec-prompts "$L/peak-prompt.json" "${Q8FIVE[@]}" "${ARMS[@]}" --spec 1 \
  --spec-max-new "$EDIT_MAX_NEW" --peak-probe on
gated peak-q8five | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "the edit peak under q8+five failed"
run peak-base "$CAP_PEAK" "${COMMON[@]}" --spec-prompts "$L/peak-prompt.json" "${ARMS[@]}" --spec 1 \
  --spec-max-new "$EDIT_MAX_NEW" --peak-probe on
gated peak-base | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "the edit peak under base failed"
run mem-base "$CAP_MEM" "${COMMON[@]}" --spec-prompts "$L/mem-prompt.json" "${ARMS[@]}" --spec 1 \
  --spec-max-new 64 --peak-probe on
gated mem-base | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "memory 2,000 under base failed"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
def peak(a):
    r = rep(a)
    return ((r or {}).get("memory", {}).get("peak_probe") or {}).get("whole_run") or 0
print("== the headline: plain and auto on the fused drafter, rule 5,0.8,0,0,8,0, shared rows; medians of 3 timed rounds,")
print("   ratio ranges formed round by round; peak: largest used (total minus free), drafter loaded (measured)")
print(f"{'configuration':13s} {'usage':9s} {'plain':>7s} {'auto':>7s}  {'ratio [range]':24s} {'tok/pass':>8s} {'peak GB':>8s}")
for cfg, label in (("base", "base"), ("q8five", "q8+five")):
    for run, kinds, pk in ((f"edit-{cfg}", ("edit",), f"peak-{cfg}"), (f"held-{cfg}", ("reasoning", "code", "chat"), f"mem-{cfg}")):
        r = rep(run)
        for kind in kinds:
            per = (r or {}).get("summary", {}).get(kind, {})
            p, a = per.get("plain"), per.get("auto")
            if not (p and a):
                print(f"{label:13s} {kind:9s} no figure"); continue
            lo, hi = a["ratio_range"]
            print(f"{label:13s} {kind:9s} {p['tok_per_s_median']:7.1f} {a['tok_per_s_median']:7.1f}  "
                  f"x{a['ratio_median']:.3f} [{lo:.3f}, {hi:.3f}]{'':4s} {a['tokens_per_pass']:8.2f} {peak(pk) / 1e9:8.3f}")
print("   peak of edit: the Python edit prompt with 2,400 new tokens (4,509 positions); of reasoning, code, chat: the")
print("   2,000-token prompt with 64 new tokens, an upper bound for their contexts of at most 350 positions")
for a in ("mem-q8five", "peak-q8five", "mem-base", "peak-base"):
    r = rep(a)
    if r:
        m = r["memory"]
        print(f"== {a}: peak {peak(a) / 1e9:.3f} GB, used after a generation {m['used_max_after_a_generation'] / 1e9:.3f} GB, "
              f"after the drafter {m['after_drafter'].get('used', 0) / 1e9:.3f} GB: {'inside' if 0 < peak(a) < 16e9 else 'NOT inside'} 16 GB")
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
  --name "inkling-headline-final-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
