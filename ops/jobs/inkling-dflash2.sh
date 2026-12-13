#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: the public DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2 at 4f9088ea) against the model's
# own head, in one inkrun process on one L40S (proofs/preregistration-inkling-dflash2-card-2026-12-13.md).
#   Arms, round by round in a shuffled order: plain; s7, auto, auto-copy-gate+head with the head; df-s7, df-auto,
#   df-auto-copy-gate+head with DFlash2. Served form: the sealed int4 embedding (--embed-tables), --moe-rows batch,
#   --attn-bias device. Six held-out prompts (200 new tokens) then the TypeScript edit prompt (600), round 0 the
#   identity gate then 3 timed rounds; the card's memory polled every 250 ms over each process.
# FLAVOR=l40sx1. Duration, estimated: inputs 3 min (2.3 plus DFlash2's 0.99 GB), oracle 0.5, held-out inkrun 12
# (7 arms, 6 prompts, 4 rounds, load 2.5), edit inkrun 7: about 25 minutes, 18 to 35; $0.75 at 1.80 $/h. Timeout 45
# min (at most $1.35).
#
# DFlash2's weights are read from the bucket. The operator uploads them once, before the first launch:
#   hf buckets cp ~/llvq-inkling-mini/dflash2-4f9088ea/model.safetensors \
#     hf://buckets/Pier-Jean/jobs-artifacts/inkling2-mini-inputs-2026-11-22/dflash2/model.safetensors
# Its config travels in the job (ops/inkling/dflash2-config-4f9088ea.json, Apache-2.0, see NOTICE).
#
#   DRY_RUN=1 bash ops/jobs/inkling-dflash2.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-dflash2.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-dflash2-card-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
TUNED=5,0.8,0,0,8,0
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
DFLASH2_SHA=217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee
DFLASH2_BYTES=989975616
# The job script travels as one argument, which Linux caps at 128 KiB: the embedded files go gzip -9n then base64.
pack() { gzip -9nc < "$1" | base64 | tr -d '\n'; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
SPEC_PROMPTS_GZ=$(pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
EDIT_PROMPTS_GZ=$(pack ops/inkling/spec-prompts-copy-edit-2026-12-12.json)
EDIT_PROMPTS_SHA=$(sha ops/inkling/spec-prompts-copy-edit-2026-12-12.json)
MTP_CONFIG_GZ=$(pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(sha ops/inkling/mtp-config-2026-12-11.json)
DFLASH2_CONFIG_GZ=$(pack ops/inkling/dflash2-config-4f9088ea.json)
DFLASH2_CONFIG_SHA=$(sha ops/inkling/dflash2-config-4f9088ea.json)
[ "$DFLASH2_CONFIG_SHA" = d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa ] \
  || { echo "refused: ops/inkling/dflash2-config-4f9088ea.json is not the publisher's config.json at 4f9088ea" >&2; exit 1; }
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-dflash2-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L40S" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-45m}
# caps in minutes: the held-out inkrun, the edit inkrun (about 1.5 times the estimate)
CAPS="18 11"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors dflash2/model.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  echo "$LS" | awk -v n=/dflash2/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$DFLASH2_BYTES" || { echo "refused: dflash2/model.safetensors is not $DFLASH2_BYTES B in the bucket (the upload command is in this file's header)" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of the DFlash2 port>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nEDIT_PROMPTS_GZ=%q\nEDIT_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nDFLASH2_CONFIG_GZ=%q\nDFLASH2_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nTUNED=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nDFLASH2_SHA=%q\nDFLASH2_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$EDIT_PROMPTS_GZ" "$EDIT_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$DFLASH2_CONFIG_GZ" "$DFLASH2_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$TUNED" "$MTP_SHA" "$MTP_BYTES" "$DFLASH2_SHA" "$DFLASH2_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in inkrun oracle; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
grep -a -q 'DFlash2 weights missing' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no DFlash2 (built before the port)' >&2; exit 1; }
grep -a -q -- '--drafter head|dflash2|head,dflash2' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no --drafter' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L40S' "$O/gpu-before.txt" || { echo 'STOP: not an L40S' >&2; exit 1; }
df -h "${SCRATCH:-/scratch}" /tmp | tee "$O/disk.txt"
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers" "$L/tables"
date -u | tee "$O/clock.txt"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/tokens.json" "$IN/codes.sha256" "$IN/tokenizer.json" "$L/"
test "$(stat -c %s "$L/model.safetensors")" = "$TEXTONLY_BYTES"
for i in $(seq 0 $((LAYERS - 1))); do tar -xf "$IN/layers/L$(printf %02d "$i").tar" -C "$L/layers"; done
test "$(sha256sum "$L/config.json" | cut -d' ' -f1)" = "$CONFIG_SHA"
test "$(sha256sum "$L/model.safetensors" | cut -d' ' -f1)" = "$TEXTONLY_SHA"
test "$(sha256sum "$L/tokens.json" | cut -d' ' -f1)" = "$TOKENS_SHA"
test "$(sha256sum "$L/codes.sha256" | cut -d' ' -f1)" = "$MANIFEST_SHA"
test "$(sha256sum "$L/tokenizer.json" | cut -d' ' -f1)" = "$TOKENIZER_SHA"
(cd "$L/layers" && sha256sum --quiet -c ../codes.sha256) 2>&1 | tee "$O/codes-check.txt"
test "$(grep -c . "$L/codes.sha256")" = "$((LAYERS * 129))"
cp "$IN/tables/unembed.q4g64.llvqraw" "$IN/tables/embed.q4g64.llvqraw" "$L/tables/"
test "$(sha256sum "$L/tables/unembed.q4g64.llvqraw" | cut -d' ' -f1)" = "$UNEMBED_TABLE_SHA"
test "$(sha256sum "$L/tables/embed.q4g64.llvqraw" | cut -d' ' -f1)" = "$EMBED_TABLE_SHA"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(sha256sum "$L/mtp.safetensors" | cut -d' ' -f1)" = "$MTP_SHA"
unpack() { printf '%s' "$1" | base64 -d | gunzip > "$2"; test "$(sha256sum "$2" | cut -d' ' -f1)" = "$3"; }
unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
unpack "$EDIT_PROMPTS_GZ" "$L/edit-prompts-all.json" "$EDIT_PROMPTS_SHA"
mkdir -p "$L/dflash2"
unpack "$DFLASH2_CONFIG_GZ" "$L/dflash2/config.json" "$DFLASH2_CONFIG_SHA"
cp "$IN/dflash2/model.safetensors" "$L/dflash2/model.safetensors"
test "$(stat -c %s "$L/dflash2/model.safetensors")" = "$DFLASH2_BYTES"
test "$(sha256sum "$L/dflash2/model.safetensors" | cut -d' ' -f1)" = "$DFLASH2_SHA"
unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" "$L/tokenizer.json" \
  "$L/tables/unembed.q4g64.llvqraw" "$L/tables/embed.q4g64.llvqraw" "$L/mtp.safetensors" \
  "$L/spec-prompts.json" "$L/edit-prompts-all.json" "$L/mtp-config.json" "$L/dflash2/config.json" \
  "$L/dflash2/model.safetensors" | tee "$O/files.sha256"
python3 - "$L" <<'PY' | tee "$O/edit-prompt.txt"
import json, sys
d = sys.argv[1]
a = json.load(open(f"{d}/edit-prompts-all.json"))
p = [x for x in a["prompts"] if x["id"] == "edit-ts-lru"]
assert len(p) == 1 and p[0]["kind"] == "edit"
json.dump({"stop": a["stop"], "prompts": p}, open(f"{d}/edit-prompt.json", "w"))
print(f"edit prompt: edit-ts-lru, {len(p[0]['ids'])} ids")
PY
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_HELD CAP_EDIT <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }


# ---------------------------------------------------------------- head against DFlash2, one process, served form
run() {
  local arm=$1 cap=$2; shift 2
  echo "== inkrun $arm ($*) =="
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$O/smi-$arm.txt" &
  local smi=$!
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" --embed-tables "$L/tables" \
    --moe-rows batch --attn-bias device \
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 \
    --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
    --drafter head,dflash2 --dflash2 "$L/dflash2" \
    --spec-moe shared --spec-k 7,auto --spec-auto "$TUNED" --spec-draft copy-gate+head --draft-path fused \
    --spec "$SPEC_ROUNDS" "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  kill "$smi" 2>/dev/null || true
  wait "$smi" 2>/dev/null || true
  tail -3 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
run held "$CAP_HELD" --spec-prompts "$L/spec-prompts.json" --spec-per-kind 2 --spec-max-new 200
run edit "$CAP_EDIT" --spec-prompts "$L/edit-prompt.json" --spec-per-kind 1 --spec-max-new 600
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- the readings, by the prereg's rules
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
R = {n: load(f"inkrun-{n}.json") for n in ("held", "edit")}
served, gate = {}, True
for n, r in R.items():
    if not r:
        print(f"== {n}: no report")
        gate = False
        continue
    ok = r["gate_identical"] and not r["mismatches"] and r.get("drafters") == ["head", "dflash2"]
    gate = gate and ok
    print(f"== {n} (measured): gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches), "
          f"arms {r['arms']}, drafters {r.get('drafters')}")
    for kind, per in sorted((r.get("summary") or {}).items()):
        if not isinstance(per, dict):
            continue
        for arm, x in per.items():
            if not isinstance(x, dict) or "tok_per_s_median" not in x:
                continue
            rng = x["tok_per_s_rounds"]
            line = (f"   {kind:9s} {arm:24s} {x['tok_per_s_median']:7.2f} tok/s [{min(rng):.2f}, {max(rng):.2f}]  "
                    f"x{x['ratio_median']:.3f} over plain  {x.get('tokens_per_pass', 0):.2f} tokens a pass")
            if "draft_ms_per_chain" in x:
                line += f"  drafter {x['draft_ms_per_chain']:.2f} ms a chain"
            if "over_head_median" in x:
                lo, hi = x["over_head_range"]
                line += f"  OVER HEAD x{x['over_head_median']:.3f} [{lo:.3f}, {hi:.3f}]"
                if arm == "df-auto-copy-gate+head":
                    served[kind] = x["over_head_median"]
            print(line)
peaks = {}
for n in R:
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    peaks[n] = max(v) / 1024 if v else 0.0
mem = (R.get("held") or {}).get("memory") or {}
head_gib = mem.get("drafter_weight_bytes", 0) / 2**30
peak = max(peaks.values()) - head_gib
print(f"== memory (nvidia-smi, 250 ms): peak {max(peaks.values()):.2f} GiB with both drafters; minus the head's "
      f"{head_gib:.2f} GiB (computed): {peak:.2f} GiB; DFlash2 weights {mem.get('dflash2_weight_bytes', 0) / 1e9:.3f} GB")
need = {"reasoning": 1.10, "code": 1.10, "chat": 0.97, "edit": 0.97}
miss = [k for k, t in need.items() if served.get(k, 0) < t]
keep = gate and not miss and 0 < peak < 14.9
verdict = "KEEP (the served default stays the head; the operator decides)" if keep else "DROP"
if miss:
    verdict += f" (short: {miss})"
if not gate:
    verdict += " (gate failed or a report is missing)"
print("== rule, served form (df-auto-copy-gate+head over auto-copy-gate+head): "
      + ", ".join(f"{k} x{served.get(k, 0):.3f}" for k in need) + f": {verdict}")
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
  N=$(printf '%s\n' "$JOBSCRIPT" | wc -c | tr -d ' ')
  [ "$N" -le 120000 ] || { echo "DRY_RUN: the job script is $N bytes; one argument holds 128 KiB on Linux, refused over 120000" >&2; exit 1; }
  echo "DRY_RUN: job script $N bytes" >&2
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  for b in inkrun oracle; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  exit 0
fi

# The figures are read against arms of this same process, on a pinned flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-dflash2-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
