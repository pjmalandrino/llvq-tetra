#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the headline of the speculative route with the rows levers (2026-12-12): the job of
# ops/jobs/inkling-headline.sh plus one arm, `--rows-levers on` (the int8 attention rows dequantized once a chunk,
# `rotreg` in the rows' down rotation), so one run shows the old rows against the new under q8+five.
#   levers: spec under q8+five with `--rows-levers on`, plain, s3 and auto on the same prompts; rows-ab o<T> beside
#          w<T> and s<T> in both configurations.
#   spec : `--spec 1 --spec-per-kind 2 --spec-moe shared --spec-k 2,3,5,auto` (auto tuned off the card by
#          ops/inkling/spec_sim.py, AUTO=kmax,stop_p,plain_run,kmin,prior,count_draft = 5,0.8,0,0,8,0): plain, s2,
#          s3, s5 and auto on the six held-out prompts (ops/inkling/spec-prompts-heldout-2026-12-12.json: two
#          reasoning, two code, two chat), 200 new tokens, round 0 the token gate (every arm against plain under the same
#          switches) then one timed round, the arm order rotated a prompt; in base, then `--attn-q8 on --p1 five`.
#   rows : `--rows-ab 2 --rows-kinds w,s,o --rows 1,4,8` at 500 tokens of w0, base then q8+five: the wide rows with
#          and without each expert of the union read once, bit for bit against the one-row step, and the census.
#   mem  : a 2,000-token prompt of w0 then a drafted generation of 64 tokens (plain and auto), the drafter loaded,
#          `--peak-probe on` (the largest used after every layer visit, every rows pass and every generation), in
#          base and q8+five: measured, under 16 GB or the job says so.
# FLAVOR=l40sx1 or l4x1 (default).
# Preregistered: proofs/preregistration-inkling-rows-levers-2026-12-12.md.
# Cost, estimated: 20 to 25 minutes, $0.27 to $0.33 on l4x1; 17 to 21 minutes, $0.51 to $0.63 on l40sx1; 35-minute
# timeout, so at most $0.47 on l4x1 and $1.05 on l40sx1.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-rows-levers-2026-12-12.md
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=1
ROWS_ROUNDS=2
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
OUT_NAME=inkling-headline-levers-$FLAVOR-2026-12-12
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
PROBE_MSG='the rows passes of --spec, so --spec'; probe --rows-levers on \
  || { echo 'STOP: this inkrun has no --rows-levers' >&2; exit 1; }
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
ROWS=(--tokens "$L/w0.json" --prompt-key ids --contexts 500 --reps 3 --rows-kinds w,s,o --rows 1,4,8 --rows-ab "$ROWS_ROUNDS")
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
MEM=(--tokens "$L/tokens.json" --spec-prompts "$L/mem-prompt.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json"
     --spec 0 --spec-max-new 64 --spec-moe shared --spec-k auto --spec-auto "$AUTO" --peak-probe on)

# ---- preflight: the composition at 16 tokens under q8+five, every arm; the job stops on a failure
run spec-pre 4 "${SPEC[@]}" "${Q8FIVE[@]}" --spec 0 --spec-max-new 16 --spec-moe shared --spec-k 3,auto --spec-auto "$AUTO"
[ "$RC" = 0 ] || stop "the spec preflight failed"
# ---- the headline: spec under base, then q8+five
run spec-base 8 "${SPEC[@]}" --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-moe shared --spec-k 2,3,5,auto --spec-auto "$AUTO" --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-base.txt" | grep -v 'spec round' | sed 's/^/base: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under base failed (the gate or the run)"
run spec-q8five 8 "${SPEC[@]}" "${Q8FIVE[@]}" --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-moe shared --spec-k 2,3,5,auto --spec-auto "$AUTO" --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-q8five.txt" | grep -v 'spec round' | sed 's/^/q8+five: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under q8+five failed (the gate or the run)"
# ---- the added arm: the same prompts under q8+five with the rows levers
run spec-q8five-levers 6 "${SPEC[@]}" "${Q8FIVE[@]}" --rows-levers on --spec "$SPEC_ROUNDS" --spec-per-kind 2 --spec-moe shared --spec-k 3,auto --spec-auto "$AUTO" --spec-max-new 200
grep 'inkrun: spec ' "$O/inkrun-spec-q8five-levers.txt" | grep -v 'spec round' | sed 's/^/q8+five levers: /' | tee -a "$O/summary.txt" || true
[ "$RC" = 0 ] || stop "spec under q8+five with the rows levers failed (the gate or the run)"
# ---- memory, measured, drafter loaded, a drafted generation after a 2,000-token prompt
run mem-q8five 3 "${MEM[@]}" "${Q8FIVE[@]}"
[ "$RC" = 0 ] || stop "memory under q8+five failed"
run mem-base 3 "${MEM[@]}"
[ "$RC" = 0 ] || stop "memory under base failed"
# ---- rows: wide against shared, base then q8+five
run rows-base 3 "${ROWS[@]}"
[ "$RC" = 0 ] || stop "rows-ab base failed"
run rows-q8five 3 "${ROWS[@]}" "${Q8FIVE[@]}"
[ "$RC" = 0 ] || stop "rows-ab q8+five failed"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
def rep(a):
    p = os.path.join(o, f"inkrun-{a}.json")
    return json.load(open(p)) if os.path.exists(p) else None
rows = []
for cfg, label in (("base", "base"), ("q8five", "q8+five"), ("q8five-levers", "q8+5 lev")):
    r = rep(f"spec-{cfg}")
    if not r:
        print(f"== spec {label}: no report"); continue
    print(f"== spec {label}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches), "
          f"{len(r['prompts'])} prompts")
    for kind in ("reasoning", "code", "chat"):
        per = r["summary"].get(kind, {})
        plain = per.get("plain", {})
        print(f"  {kind:9s} plain {plain.get('tok_per_s_median', float('nan')):6.1f} tok/s; " + "; ".join(
            f"{k} {v['tok_per_s_median']:.1f} tok/s x{v['ratio_median']:.3f} {v['tokens_per_pass']:.2f}/pass"
            for k, v in per.items() if k != "plain"))
        fixed = max((v["ratio_median"] for k, v in per.items() if k not in ("plain", "auto")), default=float("nan"))
        a = per.get("auto", {}).get("ratio_median", float("nan"))
        print(f"    auto x{a:.3f} against the best fixed K x{fixed:.3f}: gap {a - fixed:+.3f} "
              f"({'PASSES' if a >= fixed - 0.03 and a >= 1.0 else 'FAILS'} the gate of best fixed - 0.03 and at least x1.0)")
        rows.append((label, kind, plain.get("tok_per_s_median"), per.get("auto", {}).get("tok_per_s_median"), a,
                     max(((k, v["tok_per_s_median"], v["ratio_median"]) for k, v in per.items() if k != "plain"), key=lambda x: x[2], default=None)))
    for x in r["runs"]:
        if x["arm"] == "auto" and x["round"] > 0:
            print(f"  auto {x['kind']:9s} {x['id']:16s} drafts chosen a pass {x['chosen']}, kept {x['hist']}")
# old rows against new, same prompts, same card: auto and s3 under q8+five
old, new = rep("spec-q8five"), rep("spec-q8five-levers")
if old and new:
    print("== rows levers under q8+five: tok/s old -> new (ratio new over old)")
    for kind in ("reasoning", "code", "chat"):
        line = []
        for arm in ("plain", "s3", "auto"):
            a = old["summary"].get(kind, {}).get(arm, {}).get("tok_per_s_median")
            b = new["summary"].get(kind, {}).get(arm, {}).get("tok_per_s_median")
            if a and b:
                line.append(f"{arm} {a:.1f} -> {b:.1f} (x{b / a:.3f})")
        print(f"  {kind:9s} " + "; ".join(line))
mem = {}
for cfg in ("q8five", "base"):
    r = rep(f"mem-{cfg}")
    if not r:
        print(f"== memory {cfg}: no report"); continue
    m = r["memory"]
    peak = (m.get("peak_probe") or {}).get("whole_run") or 0
    mem[cfg] = (m["used_max_after_a_generation"], peak)
    print(f"== memory {cfg}, 2,000-token prompt, drafter loaded, plain and auto generations of 64: gate "
          f"{'PASSES' if r['gate_identical'] else 'FAILS'}; used after a generation {m['used_max_after_a_generation'] / 1e9:.3f} GB, "
          f"peak {peak / 1e9:.3f} GB: {'inside' if 0 < peak < 16e9 else 'NOT inside'} 16 GB (measured, driver total minus free)")
for name in ("rows-base", "rows-q8five"):
    r = rep(name)
    if not r:
        print(f"== {name}: no report"); continue
    for c in r["contexts"]:
        print(f"== {name}, context {c['context']}: " + ", ".join(
            f"{a['arm']} {a['ratio_over_dseq']['median']:.3f} [{a['ratio_over_dseq']['range'][0]:.3f}, {a['ratio_over_dseq']['range'][1]:.3f}]"
            for a in c["arms"]))
        bad = [x for x in c.get("ft_commit_check", []) if not x["bit_identical"]]
        print(f"  commit check: {len(c.get('ft_commit_check', []))} cases, {len(bad)} not bit-identical")
        for x in c["rows_vs_one_row_reference"]:
            rr = x["rows"]
            print(f"  {x['arm']:5s} vs one-row: bit-identical {sum(y['bit_identical'] for y in rr)}/{len(rr)}")
        for arm, ce in c["census"].items():
            ks = sorted(ce["kernels"], key=lambda k: -k["seconds"])[:8]
            print(f"  census {arm}: " + ", ".join(f"{k['kernel']} {1e3 * k['seconds']:.2f} ms" for k in ks))
print()
print("== FINAL TABLE (tok/s: the timed round; x: over plain of the same configuration and prompt kind, same process)")
print(f"{'configuration':10s} {'usage':9s} {'plain':>7s} {'auto':>7s} {'x auto':>7s}  best arm               GB peak@2000")
for label, kind, p, a, ra, best in rows:
    m = mem.get("base" if label == "base" else "q8five")
    print(f"{label:10s} {kind:9s} {p or float('nan'):7.1f} {a or float('nan'):7.1f} {ra:7.3f}  "
          f"{(f'{best[0]} {best[1]:.1f} x{best[2]:.3f}' if best else '-'):22s} {(f'{m[1] / 1e9:.2f}' if m else '-')}")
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
  --name "inkling-headline-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
