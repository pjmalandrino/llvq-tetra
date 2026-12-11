#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, lever L1: the attention rows read as int8 g64 by the GEMV kernels (`inkrun --attn-q8 on`,
# `kernels/ink_attn_q8.cu`), against the served BF16 rows, under the whole stack, on one card. Class B.
#   preflight: base then q8 at a 4-token prompt (3 steps); q8 must print the SHA-256 of the Mac reading's decoded
#              values (d4cb2bf2...); the job stops at the first failure.
#   ab       : `--q8-ab 5` at the 32-token prompt, full cache: base and q8 alternated round by round (both forms held),
#              31 steps an arm and a round: medians, round ranges, tokens of round 0; then the teacher-forced pass on
#              WikiText-2 window w0: 300 positions after a 32-token prefill, KL of q8 from base, max |dlogit|, top-1.
#   ab-p1    : the same rounds with `--p1 all` on both arms (phase 1's switches), no KL.
#   tokens   : base and q8 alone (q8 with the BF16 buffers dropped) at 32 and 2,000 tokens, bounded cache: the
#              greedy tokens, the step, the device memory at the end and its peak (`--peak-probe on` at 2,000).
#   ktimes   : base and q8 with `--kernel-times on`: the census, and the GB/s of ad_products_q8 and ad_out_q8.
# FLAVOR=l4x1 (default) or l40sx1. Preregistered: proofs/preregistration-inkling-attn-q8-cuda-2026-12-11.md.
# Cost, estimated: 12 to 18 minutes, $0.16 to $0.24 on l4x1; 10 to 15 minutes, $0.30 to $0.45 on l40sx1;
# 40-minute timeout.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-attn-q8-cuda-2026-12-11.md
FLAVOR=${FLAVOR:-l4x1}
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
# The SHA-256 of the decoded int8 values, in the order of `Inkling::round_attention_q8`, on the native file
# (docs/mesures/inkling-attn-int8-mac-2026-12-11.txt, control C1).
Q8_DIGEST=d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71
OUT_NAME=inkling-attn-q8-$FLAVOR-2026-12-11
EVENTS=${EVENTS:-off}
ROUNDS=${ROUNDS:-5}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
TIMEOUT=${TIMEOUT:-40m}
NTOK=32
LAYERS=24
# The pins of the inputs, as ops/inkling/stage-first-card.sh printed them on 2026-11-22
# (docs/mesures/inkling-first-card-2026-11-22-brut/card/stage.log).
TEXTONLY_SHA=${TEXTONLY_SHA:-aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8}
CONFIG_SHA=${CONFIG_SHA:-3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff}
TOKENS_SHA=${TOKENS_SHA:-0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf}
MANIFEST_SHA=${MANIFEST_SHA:-2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1}
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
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
  for f in tables/unembed.q4g64.llvqraw windows/w0.json; do
    hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/$(dirname "$f")/" 2>/dev/null | grep -q "/$(basename "$f")\$" \
      || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  if hf buckets ls "hf://buckets/$BUCKET/${O#/out/}/" 2>/dev/null | grep -v '^(empty)$' | grep -q .; then
    echo "refused: ${O#/out/}/ already exists" >&2; exit 1
  fi
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this lever>}
  NOW=$(uv run --quiet --with huggingface_hub python -c \
    'from huggingface_hub import HfApi; print(HfApi().space_info("Pier-Jean/llvq-runner-cuda").sha)')
  [ "$NOW" = "$IMAGE_SHA" ] || { echo "refused: the Space is at $NOW, expected $IMAGE_SHA" >&2; exit 1; }
  echo "bucket inputs present; image $NOW"
fi

PRE=$(printf 'EVENTS=%q\nROUNDS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nQ8_DIGEST=%q\nO=%q\nIN=%q\nNTOK=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$EVENTS" "$ROUNDS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$Q8_DIGEST" "$O" "$IN" "$NTOK" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on this refusal by design: read the message, not the exit code (stage A deviation 1)
{ inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x --q8-ab 0 2>&1 || true; } | grep -q -- '--q8-ab 0: at least one round' \
  || { echo 'STOP: this inkrun has no --q8-ab (an image before lever L1)' >&2; exit 1; }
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
  grep -n 'NVRTC .*unit\|int8 g64 kernels\|keeps the one-expert path' "$O/inkrun-$arm.txt" | head -12 || true
  echo "inkrun $arm exit $r" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
stop() { echo "STOP: $*" | tee -a "$O/summary.txt"; exit "${RC:-1}"; }
P4="--tokens $L/tokens.json --prompt-len 4"
P32="--tokens $L/tokens.json"
P2K="--tokens $L/w0.json --prompt-key ids --prompt-len 2000"
# the preflight: the int8 kernels compile, launch and read the Mac's values on a short prompt, or nothing else runs
run pre-base-p4 4 $P4 --kv-window full
[ "$RC" = 0 ] || stop "preflight base failed"
run pre-q8-p4 4 $P4 --kv-window full --attn-q8 on
[ "$RC" = 0 ] || stop "preflight q8 failed"
grep -q "int8 g64 kernels (on): .* sha256 $Q8_DIGEST" "$O/inkrun-pre-q8-p4.txt" \
  || { RC=1; stop "the int8 values are not the Mac reading's (sha256 $Q8_DIGEST)"; }
echo "preflight: q8 runs and decodes the Mac reading's values (sha256 $Q8_DIGEST)" | tee -a "$O/summary.txt"
# the speed, the tokens of round 0 and the KL: both forms held, the arms alternated in one process
run ab-p32-full "$NTOK" $P32 --kv-window full --q8-ab "$ROUNDS" --q8-kl "$L/w0.json" --q8-kl-from 32 --q8-kl-n 300 \
  --logits-out "$O/logits-ab-p32-full.f32"
[ "$RC" = 0 ] || stop "the ab run failed"
run ab-p1-p32-full "$NTOK" $P32 --kv-window full --q8-ab "$ROUNDS" --p1 all
# the candidate alone: tokens, memory, the served cache
for V in base q8; do
  Q=""; [ "$V" = q8 ] && Q="--attn-q8 on"
  run "$V-p32-bounded" "$NTOK" $P32 --kv-window bounded $Q --logits-out "$O/logits-$V-p32-bounded.f32"
  run "$V-p2000-bounded" "$NTOK" $P2K --kv-window bounded --peak-probe on $Q
done
# the census
run ktimes-base-p32 "$NTOK" $P32 --kv-window full --kernel-times on
run ktimes-q8-p32 "$NTOK" $P32 --kv-window full --kernel-times on --attn-q8 on
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
sha256sum "$O"/logits-*.f32* | tee -a "$O/summary.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
def gb(r, k):
    m = (r or {}).get("memory", {}).get(k, {})
    return m.get("used", 0) / 1e9
verdict = {}
for name in ("ab-p32-full", "ab-p1-p32-full"):
    ab = rep(name)
    if ab is None:
        print(f"{name}: no report"); continue
    q = ab["ratio_q8_over_base_tokens_per_second"]
    lo, hi = q["range"]
    for arm in ("base", "q8"):
        a = ab[arm]
        print(f"{name} {arm:4s}: {a['tokens_per_second_median']:.2f} tok/s median of {ab['rounds']} round medians, round range "
              f"{[round(v, 2) for v in a['tokens_per_second_round_range']]}; step {1e3 * a['step_median_of_rounds']:.2f} ms, "
              f"host issue {1e3 * a['issue_median_of_rounds']:.2f} ms; own round 0 logits repeated {a['logits_repeat_own_round0']}")
    print(f"{name} ratio q8 over base: median {q['median']:.4f}, rounds {[round(v, 4) for v in q['per_round']]}, range "
          f"[{lo:.4f}, {hi:.4f}]; tokens of round 0 equal {ab['tokens_equal_round0']}, first difference at step "
          f"{ab['first_token_difference']}; p1 {ab['p1']}")
    b = ab.get("q8_bytes_per_token")
    if b:
        print(f"{name} int8 bytes a token: ad_products_q8 {b['ad_products_q8'] / 1e9:.4f} GB, ad_out_q8 {b['ad_out_q8'] / 1e9:.4f} GB")
    kl = ab.get("kl")
    if kl:
        print(f"{name} KL of q8 from base, teacher-forced on w0, {kl['positions']} positions after {kl['from']}: mean "
              f"{kl['kl_mean']:.6f}, median {kl['kl_median']:.6f}, p95 {kl['kl_p95']:.6f}, max {kl['kl_max']:.6f}; "
              f"top-1 agreement {kl['top1_agree']}/{kl['positions']}; max |dlogit| {kl['max_abs_dlogit']:.4f}")
    verdict[name] = (q["median"], lo, kl["kl_mean"] if kl else None)
m = verdict.get("ab-p32-full")
if m:
    ratio, lo, klm = m
    ok = ratio >= 1.08 and lo > 1.0 and klm is not None and klm <= 0.005
    print(f"RULE (ratio >= 1.08, lowest round above 1.00, KL mean <= 0.005): ratio {ratio:.4f}, lowest {lo:.4f}, KL {klm}: "
          f"{'SERVED CANDIDATE' if ok else 'NOT A CANDIDATE'}")
for v in ("base", "q8"):
    for c in ("p32-bounded", "p2000-bounded"):
        r = rep(f"{v}-{c}")
        if r is None:
            print(f"{v}-{c}: no report"); continue
        pk = r.get("peak_probe") or {}
        print(f"{v}-{c}: prompt {r['prompt_tokens']}, median step {r['step_seconds_median']:.4f} s, "
              f"{r['tokens_per_second_median_step']:.2f} tok/s, GB at the end {gb(r, 'end'):.3f}, after dense "
              f"{gb(r, 'after_dense'):.3f}, peak {(pk.get('whole_run') or 0) / 1e9:.3f}; attn_q8 "
              f"{(r['provenance'].get('attn_q8') or {}).get('kernels')}")
for c in ("p32-bounded", "p2000-bounded"):
    b, q = rep(f"base-{c}"), rep(f"q8-{c}")
    if b and q:
        tb, tq = b["tokens"], q["tokens"]
        d = next((i for i, (x, y) in enumerate(zip(tb, tq)) if x != y), None)
        print(f"TOKENS {c}: equal {tb == tq}, first difference at {d}; memory at the end q8 minus base "
              f"{gb(q, 'end') - gb(b, 'end'):+.3f} GB")
for v in ("base", "q8"):
    r = rep(f"ktimes-{v}-p32")
    if not r:
        print(f"ktimes-{v}: no report"); continue
    steps = len(r["step_seconds"]); kt = r.get("kernel_times", [])
    tot = sum(k["seconds"] for k in kt)
    print(f"CENSUS {v}: {sum(k['launches'] for k in kt) / max(steps, 1):.1f} counted launches a step, "
          f"{1e3 * tot / max(steps, 1):.2f} ms of drained kernels a step")
    for k in sorted(kt, key=lambda k: -k["seconds"])[:14]:
        print(f"  {k['kernel']:28s} {k['launches'] / steps:6.1f} a step  {1e6 * k['seconds'] / k['launches']:7.1f} us each  "
              f"{1e3 * k['seconds'] / steps:6.2f} ms a step")
    bpt = r["provenance"].get("attention_q8_bytes_per_token")
    if v == "q8" and bpt:
        by = {k["kernel"]: k["seconds"] / steps for k in kt}
        for name, nb in (("attn-dense-products-q8", bpt[0]), ("attn-dense-out-q8", bpt[1])):
            s = by.get(name)
            print(f"GBPS {name}: {nb / 1e9:.4f} GB a token in {1e3 * s:.3f} ms of drained time: {nb / s / 1e9:.1f} GB/s" if s else f"GBPS {name}: not in the census")
    if v == "base":
        by = {k["kernel"]: k["seconds"] / steps for k in kt}
        for name in ("attn-dense-products", "attn-dense-out"):
            if name in by:
                print(f"BASE {name}: {1e3 * by[name]:.3f} ms a step of drained time")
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
  --name "inkling-attn-q8-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
