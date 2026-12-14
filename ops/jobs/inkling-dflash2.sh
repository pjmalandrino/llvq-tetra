#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: the public DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2 at 4f9088ea) against the model's
# own head, in the runtime engine, on one L40S (proofs/preregistration-inkling-dflash2-card-2026-12-13.md and its
# -ECARTS.md, which moves the headline to the servers).
#   Headline: six `llvq serve --local` runs, one after the other: plain, the head and DFlash2 (`--speculative on`, the
#   drafter named by the local file's `drafter` field), in BF16 attention then in int8 (`--attn-q8 off|on`); each asked
#   the six held-out prompts (200 new tokens) and the TypeScript edit prompt (2,400) on /api/chat at temperature 0,
#   round 0 then 3 timed rounds, then a second turn and a streamed answer: 30 answers a server, each speculative
#   server's compared with the plain server's of its attention form; the card's memory polled every 250 ms.
#   Diagnostics: one inkrun process in the server's form (--embed-tables, --moe-rows batch, --attn-bias device,
#   --attn-q8 on), both drafters, arms plain, s7, auto, auto-copy-gate+head and their DFlash2 twins, the held-out
#   prompts: tokens a pass and the drafter's milliseconds a chain. Its plain answers are checked against the plain
#   int8 server's (the cross-check gate).
# FLAVOR=l40sx1. Duration, estimated: inputs 3 min, oracle 0.5, plain servers 2 x 4.5, head servers 2 x 2.7, DFlash2
# servers 2 x 3.5, inkrun 9: about 34 minutes, 26 to 40; $1.02 at 1.80 $/h. Timeout 50 min (at most $1.50).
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
ECARTS=proofs/preregistration-inkling-dflash2-card-2026-12-13-ECARTS.md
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
SERVE_PROMPTS_GZ=$(pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(sha ops/inkling/serve-prompts-perf-2026-12-13.json)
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
TIMEOUT=${TIMEOUT:-50m}
# caps in minutes: the inkrun diagnostics, one server's requests (about 1.5 to 2 times the estimate)
CAPS="15 9"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  git ls-files --error-unmatch "$ECARTS" > /dev/null 2>&1 && git diff --quiet HEAD -- "$ECARTS" \
    || { echo "refused: $ECARTS is not committed as it stands" >&2; exit 1; }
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

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nDFLASH2_CONFIG_GZ=%q\nDFLASH2_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nTUNED=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nDFLASH2_SHA=%q\nDFLASH2_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$DFLASH2_CONFIG_GZ" "$DFLASH2_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$TUNED" "$MTP_SHA" "$MTP_BYTES" "$DFLASH2_SHA" "$DFLASH2_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in inkrun llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
llvq serve --help 2>&1 | grep -q -- '--attn-q8' || { echo 'STOP: this llvq has no --attn-q8' >&2; exit 1; }
grep -a -q 'drafter dflash2' "$(command -v llvq)" || { echo 'STOP: this llvq has no DFlash2 drafter' >&2; exit 1; }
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
unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
mkdir -p "$L/dflash2"
unpack "$DFLASH2_CONFIG_GZ" "$L/dflash2/config.json" "$DFLASH2_CONFIG_SHA"
cp "$IN/dflash2/model.safetensors" "$L/dflash2/model.safetensors"
test "$(stat -c %s "$L/dflash2/model.safetensors")" = "$DFLASH2_BYTES"
test "$(sha256sum "$L/dflash2/model.safetensors" | cut -d' ' -f1)" = "$DFLASH2_SHA"
unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" "$L/tokenizer.json" \
  "$L/tables/unembed.q4g64.llvqraw" "$L/tables/embed.q4g64.llvqraw" "$L/mtp.safetensors" \
  "$L/spec-prompts.json" "$L/serve-prompts.json" "$L/mtp-config.json" "$L/dflash2/config.json" \
  "$L/dflash2/model.safetensors" | tee "$O/files.sha256"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_HELD CAP_SERVE <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }


# ---------------------------------------------------------------- headline: six servers, plain / head / dflash2 x BF16 / int8
cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT: every prompt every round on /api/chat, then a second turn and a stream."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5]
def chat(messages, n, stream=False):
    body = {"model": model, "messages": messages, "think": True, "stream": stream, "keep_alive": -1,
            "options": {"temperature": 0, "num_predict": n}}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        if not stream:
            a = json.load(r)
            a["wall_s"] = time.time() - t0
            return a
        chunks, content, thinking, last = 0, "", "", None
        for line in r:
            if not line.strip():
                continue
            x = json.loads(line)
            m = x.get("message") or {}
            if m.get("content") or m.get("thinking"):
                chunks += 1
            content += m.get("content") or ""
            thinking += m.get("thinking") or ""
            last = x
        last["message"] = {"role": "assistant", "content": content, "thinking": thinking}
        last["chunks"] = chunks
        last["wall_s"] = time.time() - t0
        return last
def rec(a, r, p, what):
    m = a.get("message") or {}
    return {"round": r, "id": p["id"], "kind": p["kind"], "what": what, "content": m.get("content", ""),
            "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"), "eval_duration": a.get("eval_duration"),
            "prompt_eval_count": a.get("prompt_eval_count"), "done_reason": a.get("done_reason"),
            "chunks": a.get("chunks"), "wall_s": a["wall_s"]}
res = []
for r in range(rounds + 1):
    for p in prompts:
        a = chat([{"role": "user", "content": p["text"]}], p["max_new"])
        res.append(rec(a, r, p, "first"))
        print(f"round {r} {p['id']}: {a.get('eval_count')} tokens in {a.get('eval_duration', 0) / 1e9:.3f} s, {a.get('done_reason')}", flush=True)
p = prompts[0]
first = next(x for x in res if x["round"] == 0 and x["id"] == p["id"])
two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
res.append(rec(chat(two, 200), 0, p, "second turn"))
q = next(x for x in prompts if x["kind"] == "reasoning")
res.append(rec(chat([{"role": "user", "content": q["text"]}], q["max_new"], stream=True), 0, q, "stream"))
json.dump(res, open(out, "w"), indent=1)
PY
serve() {
  local name=$1 drafter=$2; shift 2
  local home="$L/home-$name"
  mkdir -p "$home"
  python3 - "$L" "$drafter" <<'PY'
import json, sys
d, drafter = sys.argv[1], sys.argv[2]
f = {"name": "inkling2-mini:dflash2", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json",
     "dflash2": "dflash2/model.safetensors", "dflash2_config": "dflash2/config.json"}
if drafter == "dflash2":
    f["drafter"] = "dflash2"
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
PY
  cp "$L/inkling.json" "$O/inkling-$name.json"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$O/smi-$name.txt" &
  local smi=$!
  env LLVQ_HOME="$home" LLVQ_HOST=127.0.0.1:11435 LLVQ_KEEP_ALIVE=-1 \
    llvq serve --local "$L/inkling.json" "$@" > "$O/server-$name.log" 2>&1 &
  local srv=$!
  local up=0
  for _ in $(seq 1 120); do
    if curl -sS --max-time 2 http://127.0.0.1:11435/api/version > /dev/null 2>&1; then up=1; break; fi
    kill -0 "$srv" 2>/dev/null || break
    sleep 1
  done
  if [ "$up" = 1 ]; then
    local t0
    t0=$(date +%s.%N)
    curl -sS --max-time 600 -H 'Content-Type: application/json' \
      --data-binary '{"model": "inkling2-mini:dflash2", "messages": [], "stream": false, "keep_alive": -1}' \
      http://127.0.0.1:11435/api/chat > "$O/load-$name.json" 2>&1 || true
    echo "server $name: loaded in $(python3 -c "import time; print(round(time.time() - $t0, 1))") s" | tee -a "$O/summary.txt"
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:dflash2 "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    tail -3 "$O/client-$name.txt"
    echo "server $name: client exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
    [ "$r" = 0 ] || RC=$r
  else
    echo "server $name: did not answer /api/version within 120 s" | tee -a "$O/summary.txt"
    tail -20 "$O/server-$name.log"
    RC=1
  fi
  kill "$srv" 2>/dev/null || true
  wait "$srv" 2>/dev/null || true
  kill "$smi" 2>/dev/null || true
  wait "$smi" 2>/dev/null || true
}
for form in bf16 q8; do
  q8=off; [ "$form" = q8 ] && q8=on
  serve "plain-$form" head --speculative off --attn-q8 "$q8"
  serve "head-$form" head --speculative on --attn-q8 "$q8"
  serve "dflash2-$form" dflash2 --speculative on --attn-q8 "$q8"
done
for n in head-bf16 head-q8; do
  grep -q 'speculative: on' "$O/server-$n.log" && ! grep -q 'drafter dflash2' "$O/server-$n.log" \
    && note "server $n: its log names the head" || { note "server $n: NOT the head's speculative line"; RC=1; }
done
for n in dflash2-bf16 dflash2-q8; do
  grep -q 'speculative: on.*drafter dflash2' "$O/server-$n.log" && note "server $n: its log names DFlash2" \
    || { note "server $n: NO DFlash2 line in its log"; RC=1; }
done
for n in plain-bf16 plain-q8; do
  grep -q 'speculative: on' "$O/server-$n.log" && { note "server $n: a speculative line in its log"; RC=1; } || true
done
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- diagnostics: inkrun in the server's form
run() {
  local arm=$1 cap=$2; shift 2
  echo "== inkrun $arm ($*) =="
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores --attn-q8 on \
    --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" --embed-tables "$L/tables" \
    --moe-rows batch --attn-bias device \
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 \
    --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
    --drafter head,dflash2 --dflash2 "$L/dflash2" --spec-tokenizer "$L/tokenizer.json" \
    --spec-moe shared --spec-k 7,auto --spec-auto "$TUNED" --spec-draft copy-gate+head --draft-path fused \
    --spec "$SPEC_ROUNDS" "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
run held "$CAP_HELD" --spec-prompts "$L/spec-prompts.json" --spec-per-kind 2 --spec-max-new 200
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- the readings, by the prereg's rules and its ECARTS
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
S = {n: load(f"serve-{n}.json") for f in ("bf16", "q8") for n in (f"plain-{f}", f"head-{f}", f"dflash2-{f}")}
key = lambda x: (x["round"], x["id"], x["what"])
FIELDS = ("content", "thinking", "eval_count", "done_reason")
def same(a, b):
    A, B = {key(x): x for x in a}, {key(x): x for x in b}
    return sum(1 for k in A if k in B and all(A[k][f] == B[k][f] for f in FIELDS)), len(A)
def rate(d, kind, r):
    xs = [x for x in d if x["kind"] == kind and x["round"] == r and x["what"] == "first"]
    return sum(x["eval_count"] for x in xs) / (sum(x["eval_duration"] for x in xs) / 1e9)
gate, ratios = True, {}
print("== headline, the servers (measured): tok/s = eval_count / eval_duration summed over a kind's prompts, a round")
for f in ("bf16", "q8"):
    p, h, d = S[f"plain-{f}"], S[f"head-{f}"], S[f"dflash2-{f}"]
    if not (p and h and d):
        print(f"   {f}: a server run failed, no figure")
        gate = False
        continue
    for n, x in ((f"head-{f}", h), (f"dflash2-{f}", d)):
        k, t = same(p, x)
        gate = gate and k == t == 30
        print(f"   identity {n} against plain-{f}: {k} of {t} answers equal (text, reasoning, eval_count, done_reason)")
    rounds = sorted({x["round"] for x in p if x["round"] > 0})
    for kind in sorted({x["kind"] for x in p}):
        rp, rh, rd = ([rate(s, kind, r) for r in rounds] for s in (p, h, d))
        q = [b / a for a, b in zip(rh, rd)]
        ratios[(f, kind)] = med(q)
        print(f"   {f} {kind:9s} plain {med(rp):7.2f} [{min(rp):.2f}, {max(rp):.2f}]  head {med(rh):7.2f} [{min(rh):.2f}, {max(rh):.2f}]"
              f"  dflash2 {med(rd):7.2f} [{min(rd):.2f}, {max(rd):.2f}]  dflash2/head x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]")
peaks = {}
for n in S:
    pth = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(pth) if l.strip().isdigit()] if os.path.exists(pth) else []
    peaks[n] = max(v) / 1024 if v else 0.0
    print(f"   memory used at the peak, server {n}: {peaks[n]:.2f} GiB (nvidia-smi, 250 ms)")
print("== diagnostics, inkrun in the server's form (measured)")
I = load("inkrun-held.json")
cross = 0
if I:
    print(f"   gate {'PASSES' if I['gate_identical'] else 'FAILS'} ({len(I['mismatches'])} mismatches), arms {I['arms']}")
    for kind, per in sorted((I.get("summary") or {}).items()):
        if not isinstance(per, dict):
            continue
        for arm, x in per.items():
            if not isinstance(x, dict) or "tok_per_s_median" not in x:
                continue
            line = f"   {kind:9s} {arm:24s} {x['tok_per_s_median']:7.2f} tok/s  {x.get('tokens_per_pass', 0):.2f} tokens a pass"
            if "draft_ms_per_chain" in x:
                line += f"  drafter {x['draft_ms_per_chain']:.2f} ms a chain over {x['chains']} chains"
            if "over_head_median" in x:
                line += f"  over the head x{x['over_head_median']:.3f} [{x['over_head_range'][0]:.3f}, {x['over_head_range'][1]:.3f}]"
            print(line)
    # The cross-check: inkrun's plain answer against the plain int8 server's, prompt by prompt (round 0).
    flat = lambda t: "".join(t.split())
    srv = {x["id"]: x for x in (S["plain-q8"] or []) if x["round"] == 0 and x["what"] == "first"}
    for x in I["runs"]:
        if x["round"] != 0 or x["arm"] != "plain" or x["id"] not in srv:
            continue
        s = srv[x["id"]]
        ok = x.get("text") is not None and len(x["token_ids"]) == s["eval_count"] and flat(x["text"]) == flat(s["thinking"] + s["content"])
        cross += ok
        print(f"   cross-check {x['id']}: inkrun plain {len(x['token_ids'])} tokens, server plain-q8 {s['eval_count']}: "
              f"{'the same answer' if ok else 'DIFFERENT'}")
print(f"== cross-check: {cross} prompt(s) where inkrun's plain answer is the plain server's"
      + ("" if cross else ": NO bench figure of this job is published"))
need = {"reasoning": 1.10, "code": 1.10, "chat": 0.97, "edit": 0.97}
miss = [(f, k) for f in ("bf16", "q8") for k, t in need.items() if ratios.get((f, k), 0) < t]
dpeak = max(peaks.get("dflash2-bf16", 0), peaks.get("dflash2-q8", 0))
keep = gate and cross > 0 and not miss and 0 < dpeak < 14.9
verdict = "KEEP (the served default stays the head; the operator decides)" if keep else "DROP"
if miss:
    verdict += f" (short: {miss})"
if not gate:
    verdict += " (identity not 30 of 30, or a server failed)"
if not cross:
    verdict += " (no cross-check)"
print(f"== rule (ECARTS): dflash2 over head, servers, both attention forms; DFlash2 peak {dpeak:.2f} GiB: {verdict}")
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
  test -f "$ECARTS" || { echo "DRY_RUN: $ECARTS missing" >&2; exit 1; }
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  for b in inkrun llvq; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  exit 0
fi

# The servers are read against each other, on a pinned flavor; inkrun against its own arms, on a pinned flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-dflash2-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
