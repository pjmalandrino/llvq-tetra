#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, stage S1 of the draft route: what a pass of T rows costs after a held context, in served
# decode steps, through the served prompt path (`inkrun --rows-ab`), with and without the lean switch (each layer's
# attention matrices widened once and kept), and how far each row's logits sit from the one-row step's.
#   preflight: `--rows-ab 1` at a 16-token context of the 32-token prompt, rows 1 and 4, one rep; the job stops on
#              any failure.
#   main     : `--rows-ab 5` at contexts of 500 and 4,000 tokens of WikiText-2 (windows w0 then w1, joined), rows 1,
#              2, 3, 4, 8, three calls an arm a round, the arm order rotated a round: medians, round ranges, the ratio
#              over the served step, lean against prompt byte for byte, every row against the one-row reference, a
#              drained phase split and the kernel census of d1, p4, l4, f4, p8, l8, f8.
#   arm fT   : the same rows through the fused one-row kernels (`Inkling::forward_rows`), each row against the
#              one-row reference bit for bit, and the commit check (keep m of T rows, then one one-row step).
#   spec (S2): greedy decoding with the block drafter verified by the rows step (`inkrun --spec`), plain against
#              K = 3, 5, 7 on one reasoning, one code and one chat prompt, 200 new tokens: the token gate every round,
#              then tokens a second over three timed rounds, and the memory the drafter adds.
# FLAVOR=l4x1 (default) or l40sx1. Preregistered: proofs/preregistration-inkling-spec-s1-2026-12-11.md, its
# deviation file, proofs/preregistration-inkling-spec-ft-2026-12-11.md for arm fT and
# proofs/preregistration-inkling-spec-s2-2026-12-11.md for the spec run.
#   union    : arms uT and the spec arms uK read each expert of the rows' union once (same bits on the host replay).
# Cost, estimated: 18 to 28 minutes, $0.24 to $0.37 on l4x1; 15 to 23 minutes, $0.45 to $0.69 on l40sx1;
# 40-minute timeout.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

PREREG=proofs/preregistration-inkling-spec-s1-2026-12-11.md
PREREG_FT=proofs/preregistration-inkling-spec-ft-2026-12-11.md
PREREG_S2=proofs/preregistration-inkling-spec-s2-2026-12-11.md
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SPEC_ROUNDS=${SPEC_ROUNDS:-3}
# The prompt ids and the drafter's shape travel inside the job script (11 KB), checked on the card by sha256.
SPEC_PROMPTS_B64=$(base64 < ops/inkling/spec-prompts-2026-12-11.json | tr -d '\n')
SPEC_PROMPTS_SHA=$(shasum -a 256 ops/inkling/spec-prompts-2026-12-11.json | cut -d' ' -f1)
MTP_CONFIG_B64=$(base64 < ops/inkling/mtp-config-2026-12-11.json | tr -d '\n')
MTP_CONFIG_SHA=$(shasum -a 256 ops/inkling/mtp-config-2026-12-11.json | cut -d' ' -f1)
FLAVOR=${FLAVOR:-l4x1}
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
W1_SHA=a35f1f08071c37fe0a09124afb349f5af6d1ba53d00a2dd5bd2c01d91024af43
OUT_NAME=inkling-spec-s1-$FLAVOR-2026-12-11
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
  for P in "$PREREG" "$PREREG_FT" "$PREREG_S2"; do
    { test -f "$P" && test -f "$P.ots"; } || { echo "refused: $P(.ots) missing" >&2; exit 1; }
    git diff --quiet HEAD -- "$P" "$P.ots" || { echo "refused: $P differs from its commit" >&2; exit 1; }
    git ls-files --error-unmatch "$P" "$P.ots" > /dev/null 2>&1 || { echo "refused: $P(.ots) not committed" >&2; exit 1; }
  done
  git ls-files --error-unmatch "${PREREG%.md}-ECARTS.md" > /dev/null 2>&1 && git diff --quiet HEAD -- "${PREREG%.md}-ECARTS.md" \
    || { echo "refused: the S1 deviation file is not committed as is" >&2; exit 1; }
  # every input in the bucket, by name and size, before a card is rented
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 mtp/mtp.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  if hf buckets ls "hf://buckets/$BUCKET/${O#/out/}/" 2>/dev/null | grep -v '^(empty)$' | grep -q .; then
    echo "refused: ${O#/out/}/ already exists" >&2; exit 1
  fi
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this prereg>}
  NOW=$(uv run --quiet --with huggingface_hub python -c \
    'from huggingface_hub import HfApi; print(HfApi().space_info("Pier-Jean/llvq-runner-cuda").sha)')
  [ "$NOW" = "$IMAGE_SHA" ] || { echo "refused: the Space is at $NOW, expected $IMAGE_SHA" >&2; exit 1; }
  echo "bucket inputs present; image $NOW"
fi

PRE=$(printf 'SPEC_PROMPTS_B64=%q\nSPEC_PROMPTS_SHA=%q\nMTP_CONFIG_B64=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nEVENTS=%q\nROUNDS=%q\nW0_SHA=%q\nW1_SHA=%q\nUNEMBED_TABLE_SHA=%q\nO=%q\nIN=%q\nNTOK=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_B64" "$SPEC_PROMPTS_SHA" "$MTP_CONFIG_B64" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$EVENTS" "$ROUNDS" "$W0_SHA" "$W1_SHA" "$UNEMBED_TABLE_SHA" "$O" "$IN" "$NTOK" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
command -v inkrun > /dev/null || { echo 'STOP: no inkrun in the image (rebuild with ops/Dockerfile.cuda)' >&2; exit 1; }
# inkrun exits 1 on this refusal by design: read the message, not the exit code (stage A deviation 1)
{ inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x --rows-ab 0 2>&1 || true; } | grep -q -- '--rows-ab 0: at least one round' \
  || { echo 'STOP: this inkrun has no --rows-ab (an image before stage S1)' >&2; exit 1; }
grep -a -q 'fT commit check' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no arm fT (an image before d61cdd83)' >&2; exit 1; }
grep -a -q 'spec gate: every drafted generation' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no --spec (an image before stage S2)' >&2; exit 1; }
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
cp "$IN/windows/w0.json" "$IN/windows/w1.json" "$L/"
test "$(sha256sum "$L/w0.json" | cut -d' ' -f1)" = "$W0_SHA"
test "$(sha256sum "$L/w1.json" | cut -d' ' -f1)" = "$W1_SHA"
# the 4,000-token context: the ids of w0, then those of w1
python3 - "$L" <<'PY' | tee "$O/context.txt"
import json, sys
d = sys.argv[1]
ids = json.load(open(f"{d}/w0.json"))["ids"] + json.load(open(f"{d}/w1.json"))["ids"]
assert len(ids) >= 4009, len(ids)
json.dump({"ids": ids}, open(f"{d}/ctx.json", "w"))
print(f"context file: {len(ids)} ids, w0 then w1")
PY
sha256sum "$L/ctx.json" | tee -a "$O/files.sha256"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(sha256sum "$L/mtp.safetensors" | cut -d' ' -f1)" = "$MTP_SHA"
sha256sum "$L/mtp.safetensors" | tee -a "$O/files.sha256"
printf '%s' "$SPEC_PROMPTS_B64" | base64 -d > "$L/spec-prompts.json"
printf '%s' "$MTP_CONFIG_B64" | base64 -d > "$L/mtp-config.json"
test "$(sha256sum "$L/spec-prompts.json" | cut -d' ' -f1)" = "$SPEC_PROMPTS_SHA"
test "$(sha256sum "$L/mtp-config.json" | cut -d' ' -f1)" = "$MTP_CONFIG_SHA"
sha256sum "$L/spec-prompts.json" "$L/mtp-config.json" | tee -a "$O/files.sha256"
date -u
RC=0
run() {
  local arm=$1; shift
  echo "== inkrun $arm ($*) =="
  set +e
  timeout 14m inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/unembed.q4g64.llvqraw" --events "$EVENTS" \
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -4 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
# the preflight: every arm runs at a short context, or nothing else runs
run pre --tokens "$L/tokens.json" --rows-ab 1 --contexts 16 --rows 1,4 --reps 1
[ "$RC" = 0 ] || { echo "STOP: preflight failed" | tee -a "$O/summary.txt"; exit "$RC"; }
if grep -q 'no fT arm' "$O/inkrun-pre.txt"; then echo "STOP: the preflight ran no fT arm" | tee -a "$O/summary.txt"; exit 1; fi
grep 'fT commit check\|vs one-row reference' "$O/inkrun-pre.txt" | tee -a "$O/summary.txt" || true
SPEC=(--spec-prompts "$L/spec-prompts.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json")
run spre --tokens "$L/tokens.json" --spec 0 --spec-max-new 16 --spec-k 3 --spec-moe both "${SPEC[@]}"
[ "$RC" = 0 ] || { echo "STOP: spec preflight failed" | tee -a "$O/summary.txt"; exit "$RC"; }
run main --tokens "$L/ctx.json" --prompt-key ids --rows-ab "$ROUNDS" --contexts 500,4000 --rows 1,2,3,4,8 --reps 3
run spec --tokens "$L/tokens.json" --spec "$SPEC_ROUNDS" --spec-k 3,5,7 --spec-max-new 200 --spec-moe both "${SPEC[@]}"
grep 'inkrun: spec ' "$O/inkrun-spec.txt" | grep -v 'spec round' | tee -a "$O/summary.txt" || true
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, sys
o = sys.argv[1]
p = os.path.join(o, "inkrun-main.json")
if not os.path.exists(p):
    print("no main report"); sys.exit(0)
r = json.load(open(p))
print(f"== fT refusal: {r.get('ft_refusal')}")
for c in r["contexts"]:
    n = c["context"]
    print(f"== context {n}: prefill {c['seconds_prefill']:.2f} s, memory at the end {c['memory_end'].get('used', 0) / 1e9:.3f} GB")
    for a in c["arms"]:
        q = a["ratio_over_dseq"]
        print(f"  {a['arm']:5s} {1e3 * a['median_seconds']:8.2f} ms  {q['median']:7.3f} decode steps  range "
              f"[{q['range'][0]:.3f}, {q['range'][1]:.3f}]  same logits every call {a['logits_same_every_call']}")
    print(f"  lean identical to prompt: {c['lean_identical_to_prompt']}")
    for x in c.get("ft_commit_check", []):
        print(f"  fT commit: rows {x['rows']} kept {x['kept']}: next argmax {x['next_argmax']} vs {x['reference_argmax']}, "
              f"bit-identical {x['bit_identical']}")
    for x in c["rows_vs_one_row_reference"]:
        rows = x["rows"]
        print(f"  {x['arm']:5s} vs one-row: argmax equal {sum(r['same_argmax'] for r in rows)}/{len(rows)}, "
              f"bit-identical {sum(r['bit_identical'] for r in rows)}/{len(rows)}, max |diff| "
              f"{max(r['max_abs_diff'] for r in rows):.4g}, smallest reference margin {min(r['reference_margin'] for r in rows):.4g}")
    for arm, ph in c["phases"].items():
        parts = sorted(ph["parts"].items(), key=lambda kv: -kv[1])
        print(f"  phases {arm}: total {1e3 * ph['total']:.1f} ms; " + ", ".join(f"{k} {1e3 * v:.1f}" for k, v in parts if v > 0))
    for arm, ce in c["census"].items():
        ks = sorted(ce["kernels"], key=lambda k: -k["seconds"])[:8]
        print(f"  census {arm}: {ce['counted_launches']} counted launches; " + ", ".join(
            f"{k['kernel']} {k['launches']}x {1e3 * k['seconds']:.2f} ms" for k in ks))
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
  --name "inkling-spec-s1-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
