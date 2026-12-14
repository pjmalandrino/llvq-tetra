#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the night's composition: phase 1 and 2 (`--p1`), the int8 attention (`--attn-q8 on`) and
# lossless speculative decoding (`--spec`), under the whole stack, on one card, in one image. In this order, so that
# an early stop still leaves the most useful numbers:
#   preflight: base, best, q8, q8+best at a 4-token prompt (3 steps): best writes base's logits byte for byte, q8
#              prints the Mac reading's digest, q8+best writes q8's logits byte for byte; stop at the first failure.
#   (i)   p1 : `--p1-ab 7 --p1-arms five,down2,gu2,best` at 32 tokens, full cache (the arms of the phase 2 prereg,
#              proofs/preregistration-inkling-phase2-experts-2026-12-11.md), identity gate per arm.
#   (ii)  q8 : `--q8-ab 5 --q8-p1 best` at 32 tokens, full cache: base, q8, q8+best rotated a round; tokens of round
#              0, q8+best against q8 byte for byte, and the teacher-forced KL of q8 from base on w0 (300 positions).
#   (iii) spec: preflight `--spec 0 --spec-max-new 16 --spec-k 3` under q8+best (the whole composition); then plain
#              against `--spec` K = 3, 5, 7 on a reasoning, a code and a chat prompt, 200 new tokens, token gate
#              against plain under the same switches every round, in three configurations: base, best, q8+best.
#   (iv)  mem: base, best and q8+best alone at a 2,000-token prompt of w0, bounded cache: memory at the end and the
#              peak (`--peak-probe on`); then the kernel census of the fastest configuration of (i) and (ii).
# FLAVOR=l40sx1 (default) or l4x1. SPEC_MOE=union (default), slot or both: how the rows step reads the experts.
# Preregistered: proofs/preregistration-inkling-nuit-final-2026-12-12.md (compositions, spec configurations) and
# proofs/preregistration-inkling-phase2-experts-2026-12-11.md (the arms of (i)).
# Cost, estimated: 20 to 25 minutes, $0.60 to $0.75 on l40sx1 at 1.80 $/h; 40-minute timeout, so at most $1.20.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-nuit-final-2026-12-12.md
PREREG_P2=proofs/preregistration-inkling-phase2-experts-2026-12-11.md
FLAVOR=${FLAVOR:-l40sx1}
SPEC_MOE=${SPEC_MOE:-union}
case "$SPEC_MOE" in slot|union|both) ;; *) echo "refused: SPEC_MOE=$SPEC_MOE, slot, union or both" >&2; exit 1 ;; esac
SPEC_ROUNDS=${SPEC_ROUNDS:-2}
P1_ROUNDS=${P1_ROUNDS:-7}
Q8_ROUNDS=${Q8_ROUNDS:-5}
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
OUT_NAME=inkling-nuit-final-$FLAVOR-2026-12-12
EVENTS=${EVENTS:-off}
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
TIMEOUT=${TIMEOUT:-40m}
NTOK=32
LAYERS=24
# The pins of the inputs, as ops/inkling/stage-first-card.sh printed them on 2026-11-22.
TEXTONLY_SHA=${TEXTONLY_SHA:-aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8}
CONFIG_SHA=${CONFIG_SHA:-3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff}
TOKENS_SHA=${TOKENS_SHA:-0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf}
MANIFEST_SHA=${MANIFEST_SHA:-2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1}
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  for P in "$PREREG" "$PREREG_P2"; do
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

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_MOE=%q\nSPEC_ROUNDS=%q\nP1_ROUNDS=%q\nQ8_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nQ8_DIGEST=%q\nO=%q\nIN=%q\nNTOK=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_MOE" "$SPEC_ROUNDS" "$P1_ROUNDS" "$Q8_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$Q8_DIGEST" "$O" "$IN" "$NTOK" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code (stage A deviation 1). The pipe's
# status is grep's alone, so pipefail cannot turn a present message into a stop.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='--p1-ab 0: at least one round'; probe --p1-ab 0 --p1-arms best \
  || { echo 'STOP: this inkrun has no --p1-ab with the set best (an image before phase 2)' >&2; exit 1; }
PROBE_MSG='--q8-p1 goes with --q8-ab'; probe --q8-p1 best \
  || { echo 'STOP: this inkrun has no --q8-p1 (an image before the night integration)' >&2; exit 1; }
grep -a -q 'spec gate: every drafted generation' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no --spec' >&2; exit 1; }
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
# One inkrun, capped: `run NAME CAP_MINUTES ARGS...` under the whole stack.
run() {
  local arm=$1 cap=$2; shift 2
  echo "== inkrun $arm ($*) =="
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/unembed.q4g64.llvqraw" --events "$EVENTS" "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  grep -n 'NVRTC .*unit\|int8 g64 kernels\|keeps the one-expert path' "$O/inkrun-$arm.txt" | head -14 || true
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
stop() { echo "STOP: $*" | tee -a "$O/summary.txt"; date -u | tee -a "$O/clock.txt"; ls -la "$O"; exit "$([ "$RC" = 0 ] && echo 1 || echo "$RC")"; }
P4="--tokens $L/tokens.json --prompt-len 4"
P32="--tokens $L/tokens.json"
P2K="--tokens $L/w0.json --prompt-key ids --prompt-len 2000"
SPEC=(--tokens "$L/tokens.json" --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128
      --spec-prompts "$L/spec-prompts.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" --spec-moe "$SPEC_MOE")

# ---- preflight at 4 tokens: every configuration compiles, launches and keeps its claim, or nothing else runs
run pre-base-p4 4 --n 4 $P4 --kv-window full --logits-out "$O/logits-pre-base-p4.f32"
[ "$RC" = 0 ] || stop "preflight base failed"
run pre-best-p4 4 --n 4 $P4 --kv-window full --p1 best --logits-out "$O/logits-pre-best-p4.f32"
[ "$RC" = 0 ] || stop "preflight best failed"
cmp "$O/logits-pre-base-p4.f32" "$O/logits-pre-best-p4.f32" || stop "preflight: best does not write base's logits"
run pre-q8-p4 5 --n 4 $P4 --kv-window full --attn-q8 on --logits-out "$O/logits-pre-q8-p4.f32"
[ "$RC" = 0 ] || stop "preflight q8 failed"
grep -q "int8 g64 kernels (on): .* sha256 $Q8_DIGEST" "$O/inkrun-pre-q8-p4.txt" || stop "the int8 values are not the Mac reading's"
run pre-q8best-p4 5 --n 4 $P4 --kv-window full --attn-q8 on --p1 best --logits-out "$O/logits-pre-q8best-p4.f32"
[ "$RC" = 0 ] || stop "preflight q8+best failed"
cmp "$O/logits-pre-q8-p4.f32" "$O/logits-pre-q8best-p4.f32" || stop "preflight: q8+best does not write q8's logits"
echo "preflight: best writes base's logits, q8 decodes the Mac's values, q8+best writes q8's logits" | tee -a "$O/summary.txt"

# ---- (i) phase 1 and 2 arms alternated, identity gate per arm
run p1ab-p32-full 8 --n "$NTOK" $P32 --kv-window full --p1-ab "$P1_ROUNDS" --p1-arms five,down2,gu2,best \
  --logits-out "$O/logits-p1ab-p32-full.f32"
[ "$RC" = 0 ] || stop "(i) the p1 rounds failed"

# ---- (ii) base, q8 and q8+best rotated, tokens and KL
run q8ab-p32-full 10 --n "$NTOK" $P32 --kv-window full --q8-ab "$Q8_ROUNDS" --q8-p1 best \
  --q8-kl "$L/w0.json" --q8-kl-from 32 --q8-kl-n 300 --logits-out "$O/logits-q8ab-p32-full.f32"
[ "$RC" = 0 ] || stop "(ii) the q8 rounds failed"

# ---- (iii) speculative decoding: the whole composition at 16 tokens first, then the three configurations
run spec-pre-q8best 6 "${SPEC[@]}" --attn-q8 on --p1 best --spec 0 --spec-max-new 16 --spec-k 3
[ "$RC" = 0 ] || stop "(iii) the spec preflight under q8+best failed"
for C in base best q8best; do
  case "$C" in base) F=() ;; best) F=(--p1 best) ;; q8best) F=(--attn-q8 on --p1 best) ;; esac
  run "spec-$C" 9 "${SPEC[@]}" "${F[@]}" --spec "$SPEC_ROUNDS" --spec-k 3,5,7 --spec-max-new 200
  grep 'inkrun: spec ' "$O/inkrun-spec-$C.txt" | grep -v 'spec round' | sed "s/^/$C: /" | tee -a "$O/summary.txt" || true
  [ "$RC" = 0 ] || stop "(iii) spec under $C failed (the gate or the run)"
done

# ---- (iv) memory at a 2,000-token prompt, then the census of the fastest configuration
for C in base best q8best; do
  case "$C" in base) F=() ;; best) F=(--p1 best) ;; q8best) F=(--attn-q8 on --p1 best) ;; esac
  run "mem-$C-p2000" 6 --n "$NTOK" $P2K --kv-window bounded --peak-probe on "${F[@]}"
  [ "$RC" = 0 ] || stop "(iv) memory under $C failed"
done
FAST=$(python3 - "$O" <<'PY'
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
best = ("base", 1.0)
p1 = rep("p1ab-p32-full")
for a in (p1 or {}).get("arms", []):
    if a["arm"] != "base" and a["logits_identical"] and a["ratio_over_base_tokens_per_second"]["median"] > best[1]:
        best = (a["arm"], a["ratio_over_base_tokens_per_second"]["median"])
q = rep("q8ab-p32-full")
if q:
    for name, key in (("q8", "ratio_q8_over_base_tokens_per_second"), ("q8best", "ratio_q8p1_over_base_tokens_per_second")):
        if q.get(key) and q[key]["median"] > best[1]:
            best = (name, q[key]["median"])
print(best[0])
PY
)
case "$FAST" in
  base) F=() ;; five|down2|gu2|best) F=(--p1 "$FAST") ;; q8) F=(--attn-q8 on) ;; q8best) F=(--attn-q8 on --p1 best) ;;
  *) stop "no fastest configuration read: $FAST" ;;
esac
echo "fastest configuration of (i) and (ii), by its ratio over base in its own process: $FAST" | tee -a "$O/summary.txt"
run "ktimes-$FAST-p32" 6 --n "$NTOK" $P32 --kv-window full --kernel-times on "${F[@]}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
sha256sum "$O"/logits-*.f32* | tee -a "$O/summary.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
def rd(p):
    p = os.path.join(o, p)
    return open(p, "rb").read() if os.path.exists(p) else None
def gb(x):
    return f"{x / 1e9:.2f}" if x else "-"
rows = []  # configuration, tok/s median, round range, ratio over base, tokens, GB
mem = {}
for c in ("base", "best", "q8best"):
    r = rep(f"mem-{c}-p2000")
    if r:
        mem[c] = (r["memory"]["end"].get("used", 0), (r.get("peak_probe") or {}).get("whole_run") or 0)
print("== (i) phase 1 and 2 arms, one process, rounds rotated (prereg: phase 2 experts)")
p1 = rep("p1ab-p32-full")
if p1:
    base_file = rd("logits-p1ab-p32-full.f32.base")
    for a in p1["arms"]:
        q = a["ratio_over_base_tokens_per_second"]
        f = rd(f"logits-p1ab-p32-full.f32.{a['arm']}")
        same = bool(a["logits_identical"]) and f is not None and f == base_file
        lo, hi = q["range"]
        keep = a["arm"] == "base" or (same and q["median"] >= (1.03 if a["arm"] == "five" else 1.02) and lo > 1.0)
        print(f"  {a['arm']:6s} {a['tokens_per_second_median']:7.2f} tok/s, rounds {[round(v, 2) for v in a['tokens_per_second_round_range']]}, "
              f"x{q['median']:.4f} [{lo:.4f}, {hi:.4f}] over base, logits as base {same}"
              + ("" if a["arm"] == "base" else f", phase 2 rule: {'KEEP' if keep else 'DROP'}"))
        m = mem.get("best" if a["arm"] == "best" else "base") if a["arm"] in ("base", "best") else None
        rows.append((a["arm"], a["tokens_per_second_median"], a["tokens_per_second_round_range"], q["median"], "logits = base" if same else "LOGITS DIFFER", m))
else:
    print("  no report")
print("== (ii) base, q8, q8+best, one process, rounds rotated")
q8 = rep("q8ab-p32-full")
if q8:
    for name, key, rk in (("base", "base", None), ("q8", "q8", "ratio_q8_over_base_tokens_per_second"), ("q8+best", "q8p1", "ratio_q8p1_over_base_tokens_per_second")):
        a = q8[key]
        r = q8[rk] if rk else {"median": 1.0, "range": [1.0, 1.0]}
        print(f"  {name:8s} {a['tokens_per_second_median']:7.2f} tok/s, rounds {[round(v, 2) for v in a['tokens_per_second_round_range']]}, "
              f"x{r['median']:.4f} [{r['range'][0]:.4f}, {r['range'][1]:.4f}] over base, own round 0 repeated {a['logits_repeat_own_round0']}")
    print(f"  tokens of round 0, q8 against base: equal {q8['tokens_equal_round0']}, first difference at step {q8['first_token_difference']}")
    print(f"  q8+best writes q8's round 0 logits byte for byte: {q8['q8p1_logits_equal_q8_round0']}")
    kl = q8.get("kl")
    if kl:
        print(f"  KL of q8 from base, teacher-forced on w0, {kl['positions']} positions: mean {kl['kl_mean']:.6f}, p95 {kl['kl_p95']:.6f}, "
              f"max {kl['kl_max']:.6f}; top-1 agreement {kl['top1_agree']}/{kl['positions']}; max |dlogit| {kl['max_abs_dlogit']:.4f}")
    tq = "tokens = base" if q8["tokens_equal_round0"] else f"tokens differ from base at step {q8['first_token_difference']} (class B)"
    rows.append(("q8 (process ii)", q8["q8"]["tokens_per_second_median"], q8["q8"]["tokens_per_second_round_range"],
                 q8["ratio_q8_over_base_tokens_per_second"]["median"], tq, None))
    rows.append(("q8+best (process ii)", q8["q8p1"]["tokens_per_second_median"], q8["q8p1"]["tokens_per_second_round_range"],
                 q8["ratio_q8p1_over_base_tokens_per_second"]["median"],
                 ("logits = q8, " if q8["q8p1_logits_equal_q8_round0"] else "LOGITS DIFFER FROM q8, ") + tq, mem.get("q8best")))
else:
    print("  no report")
print("== (iii) speculative decoding, tokens gated against plain decode under the same switches")
for c, label in (("base", "base"), ("best", "best"), ("q8best", "q8+best")):
    r = rep(f"spec-{c}")
    if not r:
        print(f"  {label}: no report"); continue
    m = r["memory"]
    print(f"  {label}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches); drafter "
          f"{m['drafter_weight_bytes'] / 1e9:.3f} GB of weights, its cache at most {m['drafter_cache_bytes_max'] / 1e6:.1f} MB; "
          f"largest used after a generation {gb(m['used_max_after_a_generation'])} GB")
    for kind in ("reasoning", "code", "chat"):
        per = r["summary"].get(kind, {})
        if not per:
            continue
        plain = per.get("plain", {})
        print(f"    {kind:9s} plain {plain.get('tok_per_s_median', float('nan')):6.1f} tok/s; " + "; ".join(
            f"{k} {v['tok_per_s_median']:.1f} tok/s x{v['ratio_median']:.3f} [{v['ratio_range'][0]:.3f}, {v['ratio_range'][1]:.3f}] "
            f"{v['tokens_per_pass']:.2f}/pass" for k, v in per.items() if k != "plain"))
    per = r["summary"].get("reasoning", {})
    ks = [(k, v) for k, v in per.items() if k != "plain"]
    if ks:
        k, v = max(ks, key=lambda kv: kv[1]["ratio_median"])
        tps = v["tok_per_s_rounds"]
        add = (m["drafter_weight_bytes"] + m["drafter_cache_bytes_max"])
        mm = mem.get(c)
        rows.append((f"{label} + spec {k}, reasoning", v["tok_per_s_median"], [min(tps), max(tps)], None,
                     (f"tokens = plain {label}" if r["gate_identical"] else "GATE FAILS") + f"; x{v['ratio_median']:.3f} over plain {label}",
                     (mm[0] + add, mm[1] + add) if mm else None))
        print(f"    best K on reasoning: {k}, x{v['ratio_median']:.3f} over plain {label} in the same process")
print("== (iv) memory at a 2,000-token prompt of w0, bounded cache (16 GB card budget)")
for c, (end, peak) in mem.items():
    print(f"  {c:7s} end {gb(end)} GB, peak {gb(peak)} GB: {'inside' if peak and peak < 16e9 else 'NOT inside'} 16 GB")
print("  a spec configuration adds the drafter's weights and cache to its row (computed, not measured at 2,000 tokens)")
print()
print("== FINAL TABLE (tok/s: median of round medians; range: round medians; ratio: over base in the same process)")
print(f"{'configuration':34s} {'tok/s':>7s} {'round range':>17s} {'x base':>7s}  {'GB end/peak@2000':>17s}  tokens")
for name, tps, rng, ratio, tok, m in rows:
    rr = f"[{rng[0]:.2f}, {rng[1]:.2f}]"
    print(f"{name:34s} {tps:7.2f} {rr:>17s} {('-' if ratio is None else f'{ratio:.3f}'):>7s}  "
          f"{(gb(m[0]) + ' / ' + gb(m[1])) if m else '-':>17s}  {tok}")
print("spec rows: ratio over plain under the same switches is in (iii); their GB adds the drafter (computed).")
r = next((rep(f[len("inkrun-"):-len(".json")]) for f in sorted(os.listdir(o)) if f.startswith("inkrun-ktimes-") and f.endswith(".json")), None)
if r:
    steps = len(r["step_seconds"]); kt = r.get("kernel_times", [])
    tot = sum(k["seconds"] for k in kt)
    print(f"== CENSUS p1 {r['provenance'].get('p1')} attn_q8 {(r['provenance'].get('attn_q8') or {}).get('kernels')}: "
          f"{sum(k['launches'] for k in kt) / max(steps, 1):.1f} counted launches a step, {1e3 * tot / max(steps, 1):.2f} ms of drained kernels a step")
    for k in sorted(kt, key=lambda k: -k["seconds"])[:16]:
        print(f"  {k['kernel']:28s} {k['launches'] / steps:6.1f} a step  {1e6 * k['seconds'] / k['launches']:7.1f} us each  "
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

# This job compares arms on one card, never across cards, hence --any-flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/Pier-Jean/llvq-runner-cuda \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-nuit-final-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
