#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, stage A of the visit study (docs/mesures/inkling-visite-etude-2026-12-11.txt section 3):
# one decode visit in fewer kernels, the nine folds of `inkrun --visit fold` against the served launches
# (`--visit base`), under the whole stack, on one card.
#   gate  : base and fold, logits written by each, at a 32-token prompt and at 2,000 tokens of the WikiText-2 window
#           w0, with the full cache and with the bounded one (`--kv-window bounded`, as the runtime serves); then
#           fold with the rollback gate on the bounded cache. Each fold file is compared with its base byte for byte.
#   ab    : `--visit-ab 5`, base and fold alternated round by round in one process at the 32-token prompt, 31 steps
#           an arm and a round: medians, round ranges, host issue time, and the logits of every round.
#   ktimes: fold with `--kernel-times on`, the new census.
# FLAVOR=l40sx1 (default) or l4x1. Preregistered: proofs/preregistration-inkling-visite-a-2026-12-11.md.
# Cost, estimated: 12 to 16 minutes, $0.36 to $0.48 on l40sx1; 15 to 20 minutes, $0.20 to $0.27 on l4x1;
# 35-minute timeout.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-visite-a-2026-12-11.md
FLAVOR=${FLAVOR:-l40sx1}
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
OUT_NAME=inkling-visite-a-$FLAVOR-2026-12-11
EVENTS=${EVENTS:-off}
ROUNDS=${ROUNDS:-5}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
TIMEOUT=${TIMEOUT:-35m}
NTOK=32
LAYERS=24
# Pinned by the staging script, which prints these values; refused below while a pin is unset.
TEXTONLY_SHA=${TEXTONLY_SHA:-}
CONFIG_SHA=${CONFIG_SHA:-}
TOKENS_SHA=${TOKENS_SHA:-}
MANIFEST_SHA=${MANIFEST_SHA:-}
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  for v in TEXTONLY_SHA CONFIG_SHA TOKENS_SHA MANIFEST_SHA; do
    [ -n "${!v}" ] || { echo "refused: $v unset; ops/inkling/stage-first-card.sh prints it" >&2; exit 1; }
  done
  { test -f "$PREREG" && test -f "$PREREG.ots"; } || { echo "refused: $PREREG(.ots) missing" >&2; exit 1; }
  git diff --quiet HEAD -- "$PREREG" || { echo "refused: $PREREG differs from its commit" >&2; exit 1; }
  # every input in the bucket, by name and size, before a card is rented
  LS=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  if hf buckets ls "hf://buckets/$BUCKET/${O#/out/}/" 2>/dev/null | grep -v '^(empty)$' | grep -q .; then
    echo "refused: ${O#/out/}/ already exists" >&2; exit 1
  fi
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of stage A>}
  NOW=$(uv run --quiet --with huggingface_hub python -c \
    'from huggingface_hub import HfApi; print(HfApi().space_info("Pier-Jean/llvq-runner-cuda").sha)')
  [ "$NOW" = "$IMAGE_SHA" ] || { echo "refused: the Space is at $NOW, expected $IMAGE_SHA" >&2; exit 1; }
  echo "bucket inputs present; image $NOW"
fi

PRE=$(printf 'EVENTS=%q\nROUNDS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nO=%q\nIN=%q\nNTOK=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$EVENTS" "$ROUNDS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$O" "$IN" "$NTOK" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
{ inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x --visit-ab 0 2>&1 || true; } | grep -q -- '--visit-ab 0: at least one round' \
  || { echo 'STOP: this inkrun has no --visit-ab (an image before stage A)' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
df -h "${SCRATCH:-/scratch}" /tmp | tee "$O/disk.txt"
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers"
date -u
cp "$IN/config.json" "$IN/model.safetensors" "$IN/tokens.json" "$IN/codes.sha256" "$L/"
test "$(stat -c %s "$L/model.safetensors")" = "$TEXTONLY_BYTES"
for i in $(seq 0 $((LAYERS - 1))); do tar -xf "$IN/layers/L$(printf %02d "$i").tar" -C "$L/layers"; done
date -u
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
date -u
RC=0
run() {
  local arm=$1; shift
  echo "== inkrun $arm ($*) =="
  set +e
  timeout 8m inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --n "$NTOK" --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/unembed.q4g64.llvqraw" --events "$EVENTS" "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  grep -n 'NVRTC .*unit\|keeps the one-expert path' "$O/inkrun-$arm.txt" | head -12 || true
  echo "inkrun $arm exit $r" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
P32="--tokens $L/tokens.json"
P2K="--tokens $L/w0.json --prompt-key ids --prompt-len 2000"
# the gate: base then fold at each prompt and cache
for V in base fold; do
  run "${V}-p32-full" $P32 --kv-window full --visit "$V" --logits-out "$O/logits-${V}-p32-full.f32"
  run "${V}-p32-bounded" $P32 --kv-window bounded --visit "$V" --logits-out "$O/logits-${V}-p32-bounded.f32"
  run "${V}-p2000-full" $P2K --kv-window full --visit "$V" --logits-out "$O/logits-${V}-p2000-full.f32"
  run "${V}-p2000-bounded" $P2K --kv-window bounded --visit "$V" --logits-out "$O/logits-${V}-p2000-bounded.f32"
done
run fold-p32-bounded-rollback $P32 --kv-window bounded --visit fold --rollback-gate on \
  --logits-out "$O/logits-fold-p32-bounded-rollback.f32"
# the speed: the two arms alternated in one process
run ab-p32-full $P32 --kv-window full --visit-ab "$ROUNDS" --logits-out "$O/logits-ab-p32-full.f32"
# the census
run ktimes-fold-p32 $P32 --kv-window full --visit fold --kernel-times on
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
sha256sum "$O"/logits-*.f32* | tee -a "$O/summary.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rd(p):
    p = os.path.join(o, p)
    return open(p, "rb").read() if os.path.exists(p) else None
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
pairs = [(f"base-{c}", f"fold-{c}") for c in ("p32-full", "p32-bounded", "p2000-full", "p2000-bounded")]
pairs.append(("base-p32-bounded", "fold-p32-bounded-rollback"))
files = {"logits-ab-p32-full.f32.base": "base-p32-full", "logits-ab-p32-full.f32.fold": "base-p32-full"}
ok = True
for b, f in pairs:
    lb, lf = rd(f"logits-{b}.f32"), rd(f"logits-{f}.f32")
    same = lb is not None and lb == lf
    ok &= same
    print(f"GATE {f} vs {b}: {'IDENTICAL' if same else 'DIFFER'} ({None if lb is None else len(lb)} and {None if lf is None else len(lf)} bytes)")
for name, b in files.items():
    lb, lf = rd(f"logits-{b}.f32"), rd(name)
    same = lb is not None and lb == lf
    ok &= same
    print(f"GATE {name} vs {b}: {'IDENTICAL' if same else 'DIFFER'}")
r = rep("fold-p32-bounded-rollback")
rb = r and r.get("rollback_gate") or {}
ok &= bool(rb.get("bit_for_bit"))
print(f"GATE rollback on the bounded cache, fold: bit for bit {rb.get('bit_for_bit')}, rows differing {rb.get('differing_rows')}")
ab = rep("ab-p32-full")
if ab:
    ok &= bool(ab["logits_identical"])
    print(f"GATE ab rounds: logits identical across arms and rounds {ab['logits_identical']}")
print(f"GATE overall: {'IDENTICAL' if ok else 'NOT IDENTICAL'}")
for a in [x for p in pairs for x in p if x != "base-p32-bounded"] + ["base-p32-bounded"]:
    r = rep(a)
    if r is None:
        print(f"{a}: no report"); continue
    kl = sorted(set(r.get("kernel_launches_per_step", [])))
    print(f"{a}: prompt {r['prompt_tokens']}, median step {r['step_seconds_median']:.4f} s, {r['tokens_per_second_median_step']:.2f} tok/s, "
          f"counted launches a step {kl}, GB at the end {r['memory']['end'].get('used', 0) / 1e9:.3f}, visit {r['provenance'].get('visit')}")
if ab:
    for arm in ("base", "fold"):
        x = ab[arm]
        print(f"AB {arm}: {x['tokens_per_second_median']:.2f} tok/s median of {ab['rounds']} round medians, "
              f"round range {[round(v, 2) for v in x['tokens_per_second_round_range']]}; "
              f"step {1e3 * x['step_median_of_rounds']:.2f} ms, host issue {1e3 * x['issue_median_of_rounds']:.2f} ms")
    q = ab["ratio_fold_over_base_tokens_per_second"]
    print(f"AB ratio fold over base: median {q['median']:.4f}, round range {[round(v, 4) for v in q['range']]}, per round {[round(v, 4) for v in q['per_round']]}")
    rb_, rf_ = ab["base"]["tokens_per_second_round_range"], ab["fold"]["tokens_per_second_round_range"]
    print(f"AB round ranges disjoint (fold above base): {rf_[0] > rb_[1]}")
    for arm in ("base", "fold"):
        rows = [x for x in ab["rows"] if x["arm"] == arm]
        kl = sorted({k for x in rows for k in x["kernel_launches_per_step"]})
        print(f"AB {arm}: counted launches a step {kl}; host issue below the step in every round: "
              f"{all(x['issue_median'] < x['step_median'] for x in rows)}")
r = rep("ktimes-fold-p32")
if r:
    steps = len(r["step_seconds"]); kt = r.get("kernel_times", [])
    tot = sum(k["seconds"] for k in kt)
    print(f"CENSUS fold: {sum(k['launches'] for k in kt) / max(steps, 1):.1f} counted launches a step, {1e3 * tot / max(steps, 1):.2f} ms of drained kernels a step")
    for k in sorted(kt, key=lambda k: -k["seconds"]):
        print(f"  {k['kernel']:24s} {k['launches'] / steps:6.1f} a step  {1e6 * k['seconds'] / k['launches']:7.1f} us each  "
              f"{1e3 * k['seconds'] / steps:6.2f} ms a step")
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

# l4x1 is not in BENCH_FLAVORS (a bench ratio there is not comparable to the Metal one); this job compares two arms
# on one card, never across cards, hence --any-flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/Pier-Jean/llvq-runner-cuda \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-visite-a-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
