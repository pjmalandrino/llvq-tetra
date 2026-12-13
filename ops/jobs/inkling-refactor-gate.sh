#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the refactor of 2026-12-12/13 on a card (docs/mesures/inkling-refactor-2026-12-13.txt): the
# switches of the CUDA path became the model's state (audit S8), and S2, S10, S24, S25 changed host code around the
# kernels. No kernel text changed. This job reruns preregistered questions on the new code; it asks none and
# replaces no headline.
#   token gate: the copy-gate job's arms again (plain, auto, auto-copy-gate+head; the fused drafter; rule
#          5,0.8,0,0,8,0 on the shared rows kernels), base and q8+five (`--attn-q8 on --p1 five`), on the six held-out
#          prompts (200 new tokens) and the TypeScript edit prompt (2,400 new tokens); round 0 the gate (every drafted
#          generation equals plain, 0 mismatches), then 3 timed rounds. Every drafted pass goes through the CUDA
#          target's `check_gate` (decode::check_gate), which refuses a commit outside 1..=a+1.
#   rows : `--rows-ab 1` at a 500-token context of w0, kinds f,w,s,o, rows 1,4,8, base then q8+five: the commit check
#          (keep m of n rows, one one-row step, bit for bit the reference row), 32 cases a configuration.
#   S24  : the edit prompt under base, plain and auto on the fused drafter, `--draft-prealloc on`, gate round and one
#          timed round: the gate, and auto beside the edit-base auto of this job (a reading, one round).
#   speed: each arm's median of 3 rounds beside the copy-gate job's rounds (job 6b1d89eecc12545d6565dbb4,
#          docs/mesures/inkling-copy-gate-2026-12-12.txt), verdict "within" when the median lies in that job's round
#          range widened by 2 % on each side; held-out plain and auto also beside section 14 of
#          docs/mesures/inkling-nuit-cuda-2026-12-12.txt (job 6b1d568183f78225c4a16dde; its edit row is two prompts, so
#          not comparable).
#   memory: used after a generation, beside the copy-gate job's same runs; "within" at or under the reference plus 2 %.
# Not in it: the Qwen arms (specrun on the sealed 4B). Staging the 4B and a drafter adds more than the 1 minute this
# budget leaves (the 4B lookup job of 2026-11-08 ran 16 minutes).
# FLAVOR=l40sx1. Duration, estimated from the copy-gate job's clock (1,695 s, every arm of every round prefilling the
# edit prompt again, 15 to 18 s): inputs 2.3 min, held-out 4.6 + 4.3, edits 8.2 + 8.6, rows 2.0, S24 3.4, oracle and
# start 0.5: about 34 minutes, $1.02 at 1.80 $/h. Timeout 45 min (at most $1.35).
#
#   DRY_RUN=1 bash ops/jobs/inkling-refactor-gate.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-refactor-gate.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

# The preregs whose questions this job reruns; checked committed, never edited.
PREREGS=(proofs/preregistration-inkling-copy-gate-2026-12-12.md proofs/preregistration-inkling-headline-final-2026-12-12.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
EDIT_MAX_NEW=2400
AUTO=${AUTO:-5,0.8,0,0,8,0}
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SPEC_PROMPTS_B64=$(base64 < ops/inkling/spec-prompts-heldout-2026-12-12.json | tr -d '\n')
SPEC_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-heldout-2026-12-12.json | cut -d' ' -f1)
EDIT_PROMPTS_B64=$(gzip -9nc ops/inkling/spec-prompts-copy-edit-2026-12-12.json | base64 | tr -d '\n')  # gzipped: the job script is one argument, capped at 128 KiB
EDIT_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-copy-edit-2026-12-12.json | cut -d' ' -f1)
MTP_CONFIG_B64=$(base64 < ops/inkling/mtp-config-2026-12-11.json | tr -d '\n')
MTP_CONFIG_SHA=$(shasum -a 256 ops/inkling/mtp-config-2026-12-11.json | cut -d' ' -f1)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
OUT_NAME=inkling-refactor-gate-$FLAVOR-2026-12-13
EVENTS=${EVENTS:-off}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the references are L40S figures" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-45m}
# each inkrun's cap in minutes: held-out, edit, rows, S24 (about 1.5 times its estimate)
CAPS="7 13 3 6"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The references, computed from the raw files of the copy-gate job (inkling-copy-gate-2026-12-12-brut/, tok/s of the
# 3 timed rounds, min and max; used after a generation in bytes) and of section 14 (inkling-headline-final-2026-12-12-brut/).
REFS='{
 "copy_gate": {
  "base":   {"edit": {"plain": [66.71, 66.98], "auto": [147.43, 149.51], "auto-copy-gate+head": [169.26, 170.86]},
             "reasoning": {"plain": [71.52, 72.18], "auto": [133.93, 134.67], "auto-copy-gate+head": [133.43, 134.62]},
             "code": {"plain": [71.76, 72.41], "auto": [102.50, 103.19], "auto-copy-gate+head": [102.42, 103.02]},
             "chat": {"plain": [71.80, 72.12], "auto": [80.13, 80.26], "auto-copy-gate+head": [79.88, 80.12]}},
  "q8five": {"edit": {"plain": [78.11, 78.47], "auto": [151.75, 154.39], "auto-copy-gate+head": [167.59, 170.50]},
             "reasoning": {"plain": [83.76, 84.17], "auto": [141.17, 141.95], "auto-copy-gate+head": [141.40, 142.12]},
             "code": {"plain": [84.12, 84.50], "auto": [108.92, 111.82], "auto-copy-gate+head": [111.07, 111.91]},
             "chat": {"plain": [83.49, 83.94], "auto": [88.15, 88.92], "auto-copy-gate+head": [88.06, 88.77]}}},
 "headline_s14": {
  "base":   {"reasoning": {"plain": [72.42, 72.57], "auto": [134.95, 135.41]}, "code": {"plain": [72.73, 72.82], "auto": [103.36, 103.67]},
             "chat": {"plain": [72.54, 72.59], "auto": [80.49, 80.83]}},
  "q8five": {"reasoning": {"plain": [84.85, 84.98], "auto": [143.05, 143.25]}, "code": {"plain": [85.08, 85.34], "auto": [110.26, 110.97]},
             "chat": {"plain": [84.72, 84.94], "auto": [88.81, 89.76]}}},
 "memory": {"held-base": 11085742080, "held-q8five": 10448207872, "edit-base": 11656167424, "edit-q8five": 11085742080}
}'

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 mtp/mtp.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw windows/w0.json
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the refactor commit>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nEDIT_PROMPTS_B64=%q\nEDIT_PROMPTS_SHA=%q\nEDIT_MAX_NEW=%q\nCAPS=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nAUTO=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nREFS=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$EDIT_PROMPTS_B64" "$EDIT_PROMPTS_SHA" "$EDIT_MAX_NEW" "$CAPS" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$AUTO" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$REFS")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='the drafter of the auto arms of --spec'; probe --draft-path fused \
  || { echo 'STOP: this inkrun has no --draft-path' >&2; exit 1; }
PROBE_MSG='the sources of the auto arms of --spec'; probe --spec-draft copy-gate+head \
  || { echo 'STOP: this inkrun has no copy gate' >&2; exit 1; }
PROBE_MSG="the drafter's context of the drafted arms of --spec"; probe --draft-prealloc on \
  || { echo 'STOP: this inkrun has no --draft-prealloc (built before the refactor)' >&2; exit 1; }
grep -a -q 'decode: the gate kept' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no check_gate' >&2; exit 1; }
grep -a -q 'rows undo failed' "$(command -v inkrun)" || { echo 'STOP: this inkrun predates S2' >&2; exit 1; }
grep -a -q 'NVRTC draft unit' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no draft unit' >&2; exit 1; }
grep -a -q 'moe_shared_wide' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no shared experts' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L40S' "$O/gpu-before.txt" || { echo 'STOP: not an L40S; the references are L40S figures' >&2; exit 1; }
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
test "$(sha256sum "$L/spec-prompts.json" | cut -d' ' -f1)" = "$SPEC_PROMPTS_SHA"
printf '%s' "$EDIT_PROMPTS_B64" | base64 -d | gunzip > "$L/edit-prompts.json"
test "$(sha256sum "$L/edit-prompts.json" | cut -d' ' -f1)" = "$EDIT_PROMPTS_SHA"
printf '%s' "$MTP_CONFIG_B64" | base64 -d > "$L/mtp-config.json"
test "$(sha256sum "$L/mtp-config.json" | cut -d' ' -f1)" = "$MTP_CONFIG_SHA"
printf '%s' "$REFS" > "$O/references.json"
sha256sum "$L/unembed.q4g64.llvqraw" "$L/w0.json" "$L/mtp.safetensors" "$L/spec-prompts.json" "$L/edit-prompts.json" "$L/mtp-config.json" | tee -a "$O/files.sha256"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_HELD CAP_EDIT CAP_ROWS CAP_S24 <<< "$CAPS"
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
# a spec run's gate, path and arms, read from its report: the job stops unless all hold
gated() {
  python3 - "$O/inkrun-$1.json" "$2" "$3" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
arms = sys.argv[2].split(",")
prealloc = sys.argv[3] == "on"
ok = (r["gate_identical"] and not r["mismatches"] and r["draft_path"] == "fused" and r["arms"] == arms
      and r.get("draft_prealloc", False) == prealloc)
print(f"{sys.argv[1]}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches), "
      f"path {r['draft_path']}, arms {r['arms']}, prealloc {r.get('draft_prealloc')}, fused unit {r['draft_fused_unit_sha256']}")
sys.exit(0 if ok else 1)
PY
}
# a rows run's commit check: every case bit-identical, 32 cases (4 kernel sets x rows 1, 4, 8 x kept counts)
committed() {
  python3 - "$O/inkrun-$1.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
cs = [x for c in r["contexts"] for x in c["ft_commit_check"]]
bad = [x for x in cs if not x["bit_identical"]]
rows = [(a["arm"], sum(y["bit_identical"] for y in a["rows"]), len(a["rows"])) for c in r["contexts"] for a in c["rows_vs_one_row_reference"]]
print(f"{sys.argv[1]}: commit check {len(cs) - len(bad)}/{len(cs)} bit-identical; arms vs one row: "
      + ", ".join(f"{a} {k}/{n}" for a, k, n in rows))
sys.exit(0 if cs and len(cs) == 32 and not bad and all(k == n for _, k, n in rows) else 1)
PY
}
THREE=plain,auto,auto-copy-gate+head
ARMS=(--spec-moe shared --spec-k auto --spec-auto "$AUTO" --draft-path fused --spec-draft copy-gate+head)
COMMON=(--tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json")
ROWS=(--tokens "$L/w0.json" --prompt-key ids --contexts 500 --reps 1 --rows-kinds f,w,s,o --rows 1,4,8 --rows-ab 1)
Q8FIVE=(--attn-q8 on --p1 five)
python3 - "$L" <<'PY' | tee "$O/edit-prompt.txt"
import json, sys
d = sys.argv[1]
e = json.load(open(f"{d}/edit-prompts.json"))
p = [p for p in e["prompts"] if p["id"] == "edit-ts-lru"]
assert len(p) == 1 and len(p[0]["ids"]) == 1743 and p[0]["kind"] == "edit", [(q["id"], len(q["ids"])) for q in p]
json.dump({"stop": e["stop"], "prompts": p}, open(f"{d}/edit-ts.json", "w"))
print("edit prompt: edit-ts-lru, 1743 ids")
PY

# ---- rows: the commit check, base then q8+five (short; a failure here stops the job before the long runs)
run rows-base "$CAP_ROWS" "${ROWS[@]}"
committed rows-base | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "the rows commit check under base failed"
run rows-q8five "$CAP_ROWS" "${ROWS[@]}" "${Q8FIVE[@]}"
committed rows-q8five | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "the rows commit check under q8+five failed"
# ---- q8+five
run held-q8five "$CAP_HELD" "${COMMON[@]}" --spec-prompts "$L/spec-prompts.json" "${Q8FIVE[@]}" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-max-new 200
gated held-q8five "$THREE" off | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "held-out under q8+five failed"
run edit-q8five "$CAP_EDIT" "${COMMON[@]}" --spec-prompts "$L/edit-ts.json" "${Q8FIVE[@]}" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind 1 --spec-max-new "$EDIT_MAX_NEW"
gated edit-q8five "$THREE" off | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "edit under q8+five failed"
# ---- base
run held-base "$CAP_HELD" "${COMMON[@]}" --spec-prompts "$L/spec-prompts.json" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-max-new 200
gated held-base "$THREE" off | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "held-out under base failed"
run edit-base "$CAP_EDIT" "${COMMON[@]}" --spec-prompts "$L/edit-ts.json" "${ARMS[@]}" \
  --spec "$SPEC_ROUNDS" --spec-per-kind 1 --spec-max-new "$EDIT_MAX_NEW"
gated edit-base "$THREE" off | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "edit under base failed"
# ---- S24: the drafter's context preallocated, edit under base, plain and auto, one timed round
run edit-base-prealloc "$CAP_S24" "${COMMON[@]}" --spec-prompts "$L/edit-ts.json" \
  --spec-moe shared --spec-k auto --spec-auto "$AUTO" --draft-path fused --draft-prealloc on \
  --spec 1 --spec-per-kind 1 --spec-max-new "$EDIT_MAX_NEW"
gated edit-base-prealloc plain,auto on | tee -a "$O/summary.txt" && [ "$RC" = 0 ] || stop "the S24 arm failed (gate or run)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
ref = json.load(open(os.path.join(o, "references.json")))
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
def within(x, lo, hi):
    return lo * 0.98 <= x <= hi * 1.02
print("== speed: median of 3 timed rounds (measured) beside the copy-gate job's round range [min, max] (measured);")
print("   within = inside that range widened by 2 % each side; s14 = section 14's rounds, held-out only")
print(f"{'configuration':13s} {'usage':9s} {'arm':20s} {'tok/s':>7s} {'rounds':23s} {'copy-gate':16s} {'verdict':8s} {'s14':16s} {'verdict':8s}")
n_out = 0
for cfg in ("base", "q8five"):
    for run, kinds in ((f"edit-{cfg}", ("edit",)), (f"held-{cfg}", ("reasoning", "code", "chat"))):
        r = rep(run)
        for kind in kinds:
            for arm in ("plain", "auto", "auto-copy-gate+head"):
                x = ((r or {}).get("summary", {}).get(kind, {})).get(arm)
                if not x:
                    print(f"{cfg:13s} {kind:9s} {arm:20s} no figure"); n_out += 1; continue
                m, rs = x["tok_per_s_median"], x["tok_per_s_rounds"]
                lo, hi = ref["copy_gate"][cfg][kind][arm]
                v = within(m, lo, hi); n_out += not v
                s = ref["headline_s14"].get(cfg, {}).get(kind, {}).get(arm)
                s14 = f"[{s[0]:.2f}, {s[1]:.2f}]" if s else "-"
                v14 = ("within" if within(m, *s) else "OUTSIDE") if s else "-"
                print(f"{cfg:13s} {kind:9s} {arm:20s} {m:7.2f} {' '.join(f'{y:.2f}' for y in rs):23s} [{lo:.2f}, {hi:.2f}]{'':1s} "
                      f"{'within' if v else 'OUTSIDE':8s} {s14:16s} {v14:8s}")
print(f"   rows outside the copy-gate band: {n_out} of 24")
print("== memory: used after a generation, drafter loaded (measured), beside the copy-gate job's same run (measured)")
for run, key in (("held-base", "held-base"), ("edit-base", "edit-base"), ("held-q8five", "held-q8five"), ("edit-q8five", "edit-q8five")):
    r = rep(run)
    u = ((r or {}).get("memory") or {}).get("used_max_after_a_generation") or 0
    rf = ref["memory"][key]
    print(f"   {run:12s} {u / 1e9:7.3f} GB, reference {rf / 1e9:7.3f} GB: "
          f"{'within' if 0 < u <= rf * 1.02 else 'OVER'} (+2 %), {'inside' if 0 < u < 16e9 else 'NOT inside'} 16 GB")
s = rep("edit-base-prealloc")
b = rep("edit-base")
if s and b:
    a = s["summary"]["edit"]["auto"]["tok_per_s_median"]
    rs = b["summary"]["edit"]["auto"]["tok_per_s_rounds"]
    print(f"== S24 (a reading, one timed round): auto with the drafter's context preallocated {a:.2f} tok/s; edit-base auto "
          f"of this job [{min(rs):.2f}, {max(rs):.2f}]; x{a / b['summary']['edit']['auto']['tok_per_s_median']:.3f} of its median; "
          f"drafter cache {s['memory'].get('drafter_cache_bytes_max', 0) / 1e6:.1f} MB against {b['memory'].get('drafter_cache_bytes_max', 0) / 1e6:.1f} MB")
print("== the token gate and the commit check: the PASSES lines and the 32/32 lines above, one per run")
PY
ls -la "$O"
exit $RC
JOB

if [ "$DRY" = 1 ]; then
  JOBSCRIPT="set -euo pipefail
$PRE
$BODY"
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  # Linux caps one argument at 128 KiB, and the job script is one argument (job 6b1de692 died on it).
  test "$(printf '%s' "$JOBSCRIPT" | wc -c)" -lt 120000 || { echo "DRY_RUN: job script over 120000 bytes" >&2; exit 1; }
  printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses; nothing launched" >&2
  printf '%s' "$REFS" | python3 -I -c 'import json, sys; json.load(sys.stdin)' || { echo "DRY_RUN: REFS is not JSON" >&2; exit 1; }
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  grep -q -- '--bin inkrun' ops/Dockerfile.cuda && grep -q '/src/target/release/inkrun' ops/Dockerfile.cuda \
    || { echo "DRY_RUN: inkrun is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  python3 -I ops/check_image_lists.py
  exit 0
fi

# This job compares arms with earlier L40S jobs, so the flavor is pinned (no --any-flavor).
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-refactor-gate-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
