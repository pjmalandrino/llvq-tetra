#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: three levers of the speculative server's verify pass, each an option of `llvq serve`, on one
# L40S (proofs/preregistration-inkling-rows-2026-12-13.md).
#   Headline: five `llvq serve --local` runs, one after the other, in the served form (int8 attention, the head
#   drafter, sources copy-gate+head): plain (`--speculative off`), then s0 (shared rows, host pick, TUNED), s1 (wide),
#   s2 (wide, device pick), s3 (wide, device pick, STEADY), each speculative server given all three options so that no
#   arm leans on the image's defaults. Each asked the six held-out prompts (200 new tokens) and the TypeScript edit
#   prompt (2,400) on /api/chat at temperature 0, round 0 then 3 timed rounds, then a second turn and a streamed
#   answer: 30 answers a server, each speculative server's compared with the plain server's; the card's memory polled
#   every 250 ms; each server's load line checked against its arm (the served-form guard).
#   Diagnostics: inkrun in the server's form (--attn-q8 on --embed-tables --moe-rows batch --attn-bias device), one
#   timed round of spec arms w1..w7, s1..s7 and auto (STEADY) with the trace; then --rows-ab on w0 (kinds w,s, rows
#   1,2,4,8, contexts 500 and 2,000, 3 rounds, --kernel-times on). inkrun's plain answers are checked against the plain
#   server's (the cross-check gate).
# FLAVOR=l40sx1. Duration, estimated from the DFlash2 job's clock: inputs 3 min, oracle 0.5, plain server 4.5, four
# speculative servers 4 x 2.7, inkrun spec 7, rows-ab 3: about 29 minutes, 24 to 40; $0.87 at 1.80 $/h. Timeout 50 min
# (at most $1.50).
#
#   DRY_RUN=1 bash ops/jobs/inkling-rows.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-rows.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-rows-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
DIAG_ROUNDS=1
STEADY=5,0.8,0,0,8,0,0,1
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
# The job script travels as one argument, which Linux caps at 128 KiB: the embedded files go gzip -9n then base64.
pack() { gzip -9nc < "$1" | base64 | tr -d '\n'; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
SPEC_PROMPTS_GZ=$(pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
SERVE_PROMPTS_GZ=$(pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
OUT_NAME=inkling-rows-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L40S" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-50m}
# caps in minutes: inkrun spec, inkrun rows-ab, one server's requests (about 1.5 to 2 times the estimate)
CAPS="12 6 9"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors windows/w0.json; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this branch>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nDIAG_ROUNDS=%q\nSTEADY=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nW0_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$DIAG_ROUNDS" "$STEADY" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$W0_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in inkrun llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
H=$(llvq serve --help 2>&1)
for o in --attn-q8 --spec-rows --device-pick --spec-rule; do
  echo "$H" | grep -q -- "$o" || { echo "STOP: this llvq has no $o" >&2; exit 1; }
done
grep -a -q 'wide_over_shared' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no drained rows-ab (built before 94bf8181)' >&2; exit 1; }
grep -a -q 'steady_plain' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no steady_plain (built before 905f27b3)' >&2; exit 1; }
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
cp "$IN/windows/w0.json" "$L/w0.json"
test "$(sha256sum "$L/w0.json" | cut -d' ' -f1)" = "$W0_SHA"
unpack() { printf '%s' "$1" | base64 -d | gunzip > "$2"; test "$(sha256sum "$2" | cut -d' ' -f1)" = "$3"; }
unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" "$L/tokenizer.json" \
  "$L/tables/unembed.q4g64.llvqraw" "$L/tables/embed.q4g64.llvqraw" "$L/mtp.safetensors" "$L/w0.json" \
  "$L/spec-prompts.json" "$L/serve-prompts.json" "$L/mtp-config.json" | tee "$O/files.sha256"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_SPEC CAP_ROWS CAP_SERVE <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }

# ---------------------------------------------------------------- headline: five servers, plain then s0 to s3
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
# The local file names the head drafter (`mtp`) and no `drafter` field: every speculative server drafts with the head.
python3 - "$L" <<'PY'
import json, sys
d = sys.argv[1]
f = {"name": "inkling2-mini:rows", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json"}
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
PY
cp "$L/inkling.json" "$O/inkling.json"
serve() {
  local name=$1; shift
  local home="$L/home-$name"
  mkdir -p "$home"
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
      --data-binary '{"model": "inkling2-mini:rows", "messages": [], "stream": false, "keep_alive": -1}' \
      http://127.0.0.1:11435/api/chat > "$O/load-$name.json" 2>&1 || true
    echo "server $name: loaded in $(python3 -c "import time; print(round(time.time() - $t0, 1))") s" | tee -a "$O/summary.txt"
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:rows "$L/serve-prompts.json" \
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
serve plain --speculative off
serve s0 --speculative on --spec-rows shared --device-pick off --spec-rule tuned
serve s1 --speculative on --spec-rows wide --device-pick off --spec-rule tuned
serve s2 --speculative on --spec-rows wide --device-pick on --spec-rule tuned
serve s3 --speculative on --spec-rows wide --device-pick on --spec-rule steady
# The served-form guard: each speculative server's load line names its arm, beside the int8 attention and the head.
form() {
  local n=$1 want=$2
  if grep -q 'attention: int8 g64' "$O/server-$n.log" \
    && grep -F 'speculative: on for greedy answers, drafter ' "$O/server-$n.log" | grep -F -- "$want" | grep -q -v 'dflash2'; then
    note "server $n: served-form guard passes ($want)"
  else
    note "server $n: served-form guard FAILS (want: $want)"; RC=1; echo "$n" >> "$O/guard-failed.txt"
  fi
}
T='auto rule TUNED (5,0.8,0,0,8,0,0,0), sources copy-gate+head'
S='auto rule STEADY (5,0.8,0,0,8,0,0,1), sources copy-gate+head'
form s0 "$T, rows kernels shared, greedy picks on the host"
form s1 "$T, rows kernels wide, greedy picks on the host"
form s2 "$T, rows kernels wide, greedy picks on the card"
form s3 "$S, rows kernels wide, greedy picks on the card"
if grep -q 'attention: int8 g64' "$O/server-plain.log" && ! grep -q 'speculative: on' "$O/server-plain.log"; then
  note "server plain: int8 attention, the plain loop"
else
  note "server plain: served-form guard FAILS"; RC=1; echo plain >> "$O/guard-failed.txt"
fi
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
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
run spec "$CAP_SPEC" --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
  --spec-tokenizer "$L/tokenizer.json" --draft-path fused --device-pick on \
  --spec-moe wide,shared --spec-k 1,3,5,7,auto --spec-auto "$STEADY" --spec-trace 7 --spec-draft copy-gate+head \
  --spec "$DIAG_ROUNDS" --spec-prompts "$L/spec-prompts.json" --spec-per-kind 2 --spec-max-new 200
run rows "$CAP_ROWS" --tokens "$L/w0.json" --prompt-key ids --rows-ab 3 --rows-kinds w,s --rows 1,2,4,8 \
  --contexts 500,2000 --reps 3 --kernel-times on
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- the readings, by the prereg's rules
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
ARMS = ("plain", "s0", "s1", "s2", "s3")
S = {n: load(f"serve-{n}.json") for n in ARMS}
gf = os.path.join(o, "guard-failed.txt")
failed = set(open(gf).read().split()) if os.path.exists(gf) else set()
ok = {n: bool(S[n]) and n not in failed for n in ARMS}
key = lambda x: (x["round"], x["id"], x["what"])
FIELDS = ("content", "thinking", "eval_count", "done_reason")
def same(a, b):
    A, B = {key(x): x for x in a}, {key(x): x for x in b}
    return sum(1 for k in A if k in B and all(A[k][f] == B[k][f] for f in FIELDS)), len(A)
def rate(d, kind, r):
    xs = [x for x in d if x["kind"] == kind and x["round"] == r and x["what"] == "first"]
    return sum(x["eval_count"] for x in xs) / (sum(x["eval_duration"] for x in xs) / 1e9)
print("== identity gate: every speculative server's 30 answers against the plain server's")
ident = {}
for n in ARMS[1:]:
    if ok[n] and ok["plain"]:
        k, t = same(S["plain"], S[n])
        ident[n] = k == t == 30
        print(f"   {n}: {k} of {t} answers equal (text, reasoning, eval_count, done_reason)")
    else:
        ident[n] = False
        print(f"   {n}: no reading (a server failed, or a served-form guard failed)")
peaks = {}
for n in ARMS:
    pth = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(pth) if l.strip().isdigit()] if os.path.exists(pth) else []
    peaks[n] = max(v) / 1024 if v else 0.0
print("== headline, the servers (measured): tok/s = eval_count / eval_duration summed over a kind's prompts, a round;")
print("   median of the timed rounds [range]; ratios formed round by round")
kinds = ("reasoning", "code", "chat", "edit")
rounds = sorted({x["round"] for x in S["plain"] if x["round"] > 0}) if S["plain"] else []
R = {(n, k): [rate(S[n], k, r) for r in rounds] for n in ARMS if ok[n] for k in kinds}
for k in kinds:
    print(f"   {k:9s} " + "  ".join(f"{n} {med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]" if (v := R.get((n, k))) else f"{n} -" for n in ARMS))
def ratio(a, b, k):
    x, y = R.get((a, k)), R.get((b, k))
    if not x or not y:
        return None
    q = [p / r for p, r in zip(x, y)]
    return med(q), min(q), max(q)
fmt = lambda q: f"x{q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]" if q else "-"
for n in ARMS[2:]:
    print(f"   {n} over s0: " + ", ".join(f"{k} {fmt(ratio(n, 's0', k))}" for k in kinds))
for n in ARMS:
    print(f"   memory used at the peak, server {n}: {peaks[n]:.2f} GiB (nvidia-smi, 250 ms)")
print("== keep rule, per lever (prereg): no kind under x0.99, two kinds at x1.01 or more, both servers 30 of 30 and through")
print("   the served-form guard, the later server's peak under 14.9 GiB")
for name, new, old, commit in (("A wide rows", "s1", "s0", "0d0220d0"), ("B device pick", "s2", "s1", "220b4851"),
                                ("P steady rule", "s3", "s2", "48b24a85")):
    qs = [ratio(new, old, k) for k in kinds]
    good = all(qs) and all(q[0] >= 0.99 for q in qs) and sum(q[0] >= 1.01 for q in qs) >= 2
    keep = good and ident[new] and ident[old] and 0 < peaks[new] < 14.9
    print(f"   {name} ({new} over {old}): " + ", ".join(f"{k} {fmt(q)}" for k, q in zip(kinds, qs))
          + f": {'KEEP' if keep else 'DROP (revert ' + commit + ')'}")
print("== diagnostics, inkrun in the server's form (measured; quoted only if the cross-check passes)")
I = load("inkrun-spec.json")
cross = 0
if I:
    print(f"   gate {'PASSES' if I['gate_identical'] else 'FAILS'} ({len(I['mismatches'])} mismatches), arms {I['arms']}")
    # V(rows): the median seconds of a pass of the fixed-k arms by its row count, a rows form, the timed rounds
    for form, pre in (("wide", "w"), ("shared", "s")):
        by = {}
        for x in I["runs"]:
            if x["round"] < 1 or not (x["arm"].startswith(pre) and x["arm"][1:].isdigit()):
                continue
            for p in x.get("pass_log") or []:
                if p[0] >= 2:
                    by.setdefault(p[0], []).append(p[2])
        print(f"   V(rows) {form:6s} " + ", ".join(f"{t} rows {1e3 * med(v):.2f} ms ({len(v)})" for t, v in sorted(by.items())))
    flat = lambda t: "".join(t.split())
    srv = {x["id"]: x for x in (S["plain"] or []) if x["round"] == 0 and x["what"] == "first"}
    for x in I["runs"]:
        if x["round"] != 0 or x["arm"] != "plain" or x["id"] not in srv:
            continue
        s = srv[x["id"]]
        same_answer = x.get("text") is not None and len(x["token_ids"]) == s["eval_count"] and flat(x["text"]) == flat(s["thinking"] + s["content"])
        cross += same_answer
        print(f"   cross-check {x['id']}: inkrun plain {len(x['token_ids'])} tokens, server plain {s['eval_count']}: "
              f"{'the same answer' if same_answer else 'DIFFERENT'}")
print(f"== cross-check: {cross} prompt(s) where inkrun's plain answer is the plain server's"
      + ("" if cross else ": NO bench figure of this job is published"))
W = load("inkrun-rows.json")
for c in (W or {}).get("contexts", []):
    for x in c.get("wide_over_shared", []):
        print(f"   rows-ab context {c['context']}: w{x['rows']} over s{x['rows']} x{x['ratio']['median']:.3f} {x['ratio']['range']},"
              f" {x['difference_ms']['median']:+.2f} ms")
    cc = c.get("ft_commit_check", [])
    print(f"   rows-ab context {c['context']}: commit check {sum(1 for r in cc if r.get('bit_identical'))} of {len(cc)} bit identical")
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
  --name "inkling-rows-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
