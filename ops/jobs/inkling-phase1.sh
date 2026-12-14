#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, phase 1 of the decode step: the eight levers of `inkrun --p1` (`llvq_llm::inkling::p1`),
# each meant to keep every logit bit, against the served launches (`--p1 none`), under the whole stack, on one card.
#   preflight: base then all at a 4-token prompt (3 steps), logits compared; the job stops at the first failure.
#   ab       : `--p1-ab 5` at the 32-token prompt, full cache: base, each lever alone, then all, the order rotated by
#              one arm a round, 31 steps an arm and a round: medians, round ranges, host issue time, and whether every
#              arm of every round wrote the logits of round 0 of base, byte for byte; round 0 of each arm to a file.
#   gate     : base and all at the 32-token prompt on the bounded cache (as the runtime serves), and at 2,000 tokens
#              of the WikiText-2 window w0 on the bounded cache, each file compared byte for byte.
#   ktimes   : all with `--kernel-times on`, the census.
# FLAVOR=l4x1 (default) or l40sx1. Preregistered: proofs/preregistration-inkling-phase1-2026-12-11.md.
# Cost, estimated: 10 to 15 minutes, $0.13 to $0.20 on l4x1; 8 to 12 minutes, $0.24 to $0.36 on l40sx1;
# 35-minute timeout.
# ARMS=<list> is the short job: the preflight on base and each arm, then `--p1-ab ROUNDS --p1-arms ARMS` (base
# first, then the arms, comma-separated `--p1` lists), nothing else; 7 rounds by default. ARMS=five is preregistered
# in proofs/preregistration-inkling-phase1-five-2026-12-11.md: 6 to 8 minutes, $0.08 to $0.11 on l4x1, $0.18 to
# $0.24 on l40sx1, 15-minute timeout.
# ARMS=five,down2,gu2,best is phase 2 (proofs/preregistration-inkling-phase2-experts-2026-12-11.md): the preflight on
# none and best (PREFLIGHT), the five arms alternated, then the census of best (CENSUS); 8 to 11 minutes, $0.11 to
# $0.15 on l4x1, $0.24 to $0.33 on l40sx1, 15-minute timeout.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

ARMS=${ARMS:-}
case "$ARMS" in
  "") PREREG=proofs/preregistration-inkling-phase1-2026-12-11.md ;;
  five) PREREG=proofs/preregistration-inkling-phase1-five-2026-12-11.md ;;
  five,down2,gu2,best) PREREG=proofs/preregistration-inkling-phase2-experts-2026-12-11.md
    PREFLIGHT=${PREFLIGHT:-best}; CENSUS=${CENSUS:-best} ;;
  *) PREREG=${PREREG:?ARMS=$ARMS has no prereg of its own: set PREREG=<its stamped file>} ;;
esac
PREFLIGHT=${PREFLIGHT:-${ARMS:-all}}
CENSUS=${CENSUS:-}
for v in "$ARMS" "$PREFLIGHT" "$CENSUS"; do
  case "$v" in *[!a-z0-9+,]*) echo "refused: $v, lever lists joined by + and separated by ," >&2; exit 1 ;; esac
done
FLAVOR=${FLAVOR:-l4x1}
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
OUT_NAME=inkling-phase1${ARMS:+-$(printf %s "$ARMS" | tr ',+' '__')}-$FLAVOR-2026-12-11
EVENTS=${EVENTS:-off}
if [ -n "$ARMS" ]; then ROUNDS=${ROUNDS:-7}; TIMEOUT=${TIMEOUT:-15m}; fi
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
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of phase 1>}
  NOW=$(uv run --quiet --with huggingface_hub python -c \
    'from huggingface_hub import HfApi; print(HfApi().space_info("Pier-Jean/llvq-runner-cuda").sha)')
  [ "$NOW" = "$IMAGE_SHA" ] || { echo "refused: the Space is at $NOW, expected $IMAGE_SHA" >&2; exit 1; }
  echo "bucket inputs present; image $NOW"
fi

PRE=$(printf 'ARMS=%q\nPREFLIGHT=%q\nCENSUS=%q\nEVENTS=%q\nROUNDS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nO=%q\nIN=%q\nNTOK=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$ARMS" "$PREFLIGHT" "$CENSUS" "$EVENTS" "$ROUNDS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$O" "$IN" "$NTOK" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on this refusal by design: read the message, not the exit code (stage A deviation 1)
{ inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x --p1-ab 0 --p1-arms best 2>&1 || true; } \
  | grep -q -- '--p1-ab 0: at least one round' \
  || { echo 'STOP: this inkrun has no --p1-ab with the set best (an image before phase 2)' >&2; exit 1; }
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
  local arm=$1 n=$2; shift 2
  echo "== inkrun $arm (n $n, $*) =="
  set +e
  timeout 8m inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --n "$n" --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/unembed.q4g64.llvqraw" --events "$EVENTS" "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  grep -n 'NVRTC .*unit\|keeps the one-expert path' "$O/inkrun-$arm.txt" | head -12 || true
  echo "inkrun $arm exit $r" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
P4="--tokens $L/tokens.json --prompt-len 4"
P32="--tokens $L/tokens.json"
P2K="--tokens $L/w0.json --prompt-key ids --prompt-len 2000"
# the preflight: every arm compiles, launches and keeps the bits on a short prompt, or nothing else runs
PF="none $PREFLIGHT"
for V in ${PF//,/ }; do
  run "pre-$V-p4" 4 $P4 --kv-window full --p1 "$V" --logits-out "$O/logits-pre-$V-p4.f32"
  [ "$RC" = 0 ] || { echo "STOP: preflight $V failed" | tee -a "$O/summary.txt"; exit "$RC"; }
  cmp "$O/logits-pre-none-p4.f32" "$O/logits-pre-$V-p4.f32" \
    || { echo "STOP: preflight logits differ, $V against none" | tee -a "$O/summary.txt"; exit 1; }
done
echo "preflight: $PF write the logits of none, byte for byte" | tee -a "$O/summary.txt"
# the speed and the per-arm gate: every arm alternated in one process
run ab-p32-full "$NTOK" $P32 --kv-window full --p1-ab "$ROUNDS" ${ARMS:+--p1-arms "$ARMS"} --logits-out "$O/logits-ab-p32-full.f32"
if [ -z "$ARMS" ]; then
  # the gate on the served cache, and at 2,000 tokens
  for V in none all; do
    run "$V-p32-bounded" "$NTOK" $P32 --kv-window bounded --p1 "$V" --logits-out "$O/logits-$V-p32-bounded.f32"
    run "$V-p2000-bounded" "$NTOK" $P2K --kv-window bounded --p1 "$V" --logits-out "$O/logits-$V-p2000-bounded.f32"
  done
  # the census
  run ktimes-all-p32 "$NTOK" $P32 --kv-window full --p1 all --kernel-times on
elif [ -n "$CENSUS" ]; then
  run "ktimes-$CENSUS-p32" "$NTOK" $P32 --kv-window full --p1 "$CENSUS" --kernel-times on
fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
sha256sum "$O"/logits-*.f32* | tee -a "$O/summary.txt"
python3 - "$O" "$ARMS" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o, short = sys.argv[1], bool(sys.argv[2])
# the short job's rule: five's prereg asks 1.03, phase 2's prereg 1.02 for each of its arms; every round above 1.00
def bar_of(arm):
    return (1.03 if arm == "five" else 1.02) if short else 1.05
def rd(p):
    p = os.path.join(o, p)
    return open(p, "rb").read() if os.path.exists(p) else None
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
ok = True
for c in () if short else ("p32-bounded", "p2000-bounded"):
    lb, lf = rd(f"logits-none-{c}.f32"), rd(f"logits-all-{c}.f32")
    same = lb is not None and lb == lf
    ok &= same
    print(f"GATE all-{c} vs none-{c}: {'IDENTICAL' if same else 'DIFFER'} ({None if lb is None else len(lb)} and {None if lf is None else len(lf)} bytes)")
ab = rep("ab-p32-full")
if ab is None:
    ok = False
    print("GATE ab: no report")
else:
    base = rd("logits-ab-p32-full.f32.base")
    for a in ab["arms"]:
        f = rd(f"logits-ab-p32-full.f32.{a['arm']}")
        same = bool(a["logits_identical"]) and base is not None and f == base
        ok &= same
        print(f"GATE ab {a['arm']}: every round as round 0 of base {a['logits_identical']}, round 0 file {'IDENTICAL' if f == base else 'DIFFER'}")
print(f"GATE overall: {'IDENTICAL' if ok else 'NOT IDENTICAL'}")
if ab:
    for a in ab["arms"]:
        q = a["ratio_over_base_tokens_per_second"]
        lo, hi = q["range"]
        keep = a["arm"] != "base" and a["logits_identical"] and q["median"] >= 1.02 and lo > 1.0
        bar = bar_of(a["arm"])
        serve = a["logits_identical"] and q["median"] >= bar and lo > 1.0
        if a["arm"] == "base":
            rule = ""
        elif short or a["arm"] == "all":
            rule = f"; rule (x{bar}): {'SERVE' if serve else 'NOT SERVED'}"
        else:
            rule = f"; rule: {'KEEP' if keep else 'DROP'}"
        print(f"AB {a['arm']:9s}: {a['tokens_per_second_median']:.2f} tok/s median of {ab['rounds']} round medians, "
              f"round range {[round(v, 2) for v in a['tokens_per_second_round_range']]}; step {1e3 * a['step_median_of_rounds']:.2f} ms, "
              f"host issue {1e3 * a['issue_median_of_rounds']:.2f} ms; ratio over base median {q['median']:.4f} "
              f"range {[round(v, 4) for v in q['range']]}{rule}")
    for a in ab["arms"]:
        rows = [x for x in ab["rows"] if x["arm"] == a["arm"]]
        kl = sorted({k for x in rows for k in x["kernel_launches_per_step"]})
        print(f"AB {a['arm']}: counted launches a step {kl}; host issue below the step in every round: "
              f"{all(x['issue_median'] < x['step_median'] for x in rows)}")
for a in ("none-p32-bounded", "all-p32-bounded", "none-p2000-bounded", "all-p2000-bounded"):
    r = rep(a)
    if r is None:
        print(f"{a}: no report"); continue
    print(f"{a}: prompt {r['prompt_tokens']}, median step {r['step_seconds_median']:.4f} s, {r['tokens_per_second_median_step']:.2f} tok/s, "
          f"GB at the end {r['memory']['end'].get('used', 0) / 1e9:.3f}, p1 {r['provenance'].get('p1')}")
r = rep("ktimes-all-p32") or next((rep(f[len("inkrun-"):-len(".json")]) for f in sorted(os.listdir(o))
                                    if f.startswith("inkrun-ktimes-") and f.endswith(".json")), None)
if r:
    steps = len(r["step_seconds"]); kt = r.get("kernel_times", [])
    tot = sum(k["seconds"] for k in kt)
    print(f"CENSUS {r['provenance'].get('p1')}: {sum(k['launches'] for k in kt) / max(steps, 1):.1f} counted launches a step, {1e3 * tot / max(steps, 1):.2f} ms of drained kernels a step")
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

# l4x1 is not in BENCH_FLAVORS (a bench ratio there is not comparable to the Metal one); this job compares arms on
# one card, never across cards, hence --any-flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/Pier-Jean/llvq-runner-cuda \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-phase1-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
