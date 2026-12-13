#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the served forms of 2026-12-13 (proofs/preregistration-inkling-serve-q8-2026-12-13.md): the
# int8 g64 attention and the speculative loop in `llvq serve`, each named on the command line, on one L40S.
#   servers: `llvq serve --local` five times, each form named explicitly (never the new defaults):
#            plain-bf16      --attn-q8 off --speculative off --p1 none
#            plain-int8      --attn-q8 on  --speculative off --p1 none
#            spec-bf16       --attn-q8 off --speculative on  --p1 none
#            spec-int8       --attn-q8 on  --speculative on  --p1 none
#            spec-int8-five  --attn-q8 on  --speculative on  --p1 five
#          each asked the six held-out prompts (200 new tokens) and the TypeScript edit prompt (2,400) on /api/chat at
#          temperature 0 with the template's effort (think), round 0 then 3 timed rounds, then a second turn and a
#          streamed answer; tok/s = eval_count over eval_duration a kind a round; the card's memory polled every 250 ms.
#   default: one more server with NO form flag, round 0 then 1 timed round: its log must name the int8 attention and
#          the speculative loop, and its answers must equal spec-int8's.
#   quality: `inkrun --q8-ab 3 --q8-kl w0` at the 32-token prompt, both forms held, the KL of int8 from BF16.
# FLAVOR=l40sx1. Duration, estimated: inputs and oracle 3 min, plain-bf16 4.7, plain-int8 4.3, spec-bf16 2.9,
# spec-int8 2.8, spec-int8-five 2.7, default 1.6, q8-ab 3: about 25 minutes, 20 to 35; $0.75 at 1.80 $/h, at most
# $1.05 at 35 minutes. Timeout 50 min (at most $1.50).
#
#   DRY_RUN=1 bash ops/jobs/inkling-serve-q8.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-serve-q8.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-serve-q8-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
Q8_ROUNDS=3
Q8_DIGEST=d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
# The job script travels as one argument, which Linux caps at 128 KiB: the embedded files go gzip -9n then base64.
pack() { gzip -9nc < "$1" | base64 | tr -d '\n'; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
SERVE_PROMPTS_GZ=$(pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
OUT_NAME=inkling-serve-q8-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L40S" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-50m}
# caps in minutes: the q8 A/B, one server's requests (about 1.5 to 2 times the estimate)
CAPS="6 9"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw windows/w0.json
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the campaign commit>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nQ8_ROUNDS=%q\nQ8_DIGEST=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$Q8_ROUNDS" "$Q8_DIGEST" "$MTP_SHA" "$MTP_BYTES" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in inkrun llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
for f in --speculative --attn-q8 --p1; do
  llvq serve --help 2>&1 | grep -q -- "$f" || { echo "STOP: this llvq has no $f" >&2; exit 1; }
done
llvq serve --help 2>&1 | grep -q 'Default: on where the int8 kernels are' \
  || { echo 'STOP: this llvq does not serve the int8 attention by default (built before the switch)' >&2; exit 1; }
llvq serve --help 2>&1 | grep -q 'Default: on where the load can' \
  || { echo 'STOP: this llvq does not decode speculatively by default (built before the switch)' >&2; exit 1; }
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
cp "$IN/windows/w0.json" "$L/"
test "$(sha256sum "$L/w0.json" | cut -d' ' -f1)" = "$W0_SHA"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(sha256sum "$L/mtp.safetensors" | cut -d' ' -f1)" = "$MTP_SHA"
unpack() { printf '%s' "$1" | base64 -d | gunzip > "$2"; test "$(sha256sum "$2" | cut -d' ' -f1)" = "$3"; }
unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" "$L/tokenizer.json" \
  "$L/tables/unembed.q4g64.llvqraw" "$L/tables/embed.q4g64.llvqraw" "$L/w0.json" "$L/mtp.safetensors" \
  "$L/serve-prompts.json" "$L/mtp-config.json" | tee "$O/files.sha256"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_Q8 CAP_SERVE <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }

# ---------------------------------------------------------------- the servers, each form named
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
  local name=$1 rounds=$2; shift 2
  local home="$L/home-$name"
  mkdir -p "$home"
  python3 - "$L" "$name" <<'PY'
import json, sys
d, name = sys.argv[1], sys.argv[2]
json.dump({"name": "inkling2-mini:perf", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
           "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
           "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json"}, open(f"{d}/inkling.json", "w"), indent=1)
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
      --data-binary '{"model": "inkling2-mini:perf", "messages": [], "stream": false, "keep_alive": -1}' \
      http://127.0.0.1:11435/api/chat > "$O/load-$name.json" 2>&1 || true
    echo "server $name: loaded in $(python3 -c "import time; print(round(time.time() - $t0, 1))") s" | tee -a "$O/summary.txt"
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:perf "$L/serve-prompts.json" \
      "$rounds" "$O/serve-$name.json" > "$O/client-$name.txt" 2>&1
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
# Each log must name the form its flags asked for, and only that one.
form() {
  local name=$1 attn=$2 spec=$3 five=$4 ok=1
  local log="$O/server-$name.log"
  case $attn in
    int8) grep -q 'attention: int8 g64' "$log" || ok=0 ;;
    bf16) { grep -q 'attention: BF16' "$log" && ! grep -q 'attention: int8 g64' "$log"; } || ok=0 ;;
  esac
  case $spec in
    on) grep -q 'speculative: on' "$log" || ok=0 ;;
    off) ! grep -q 'speculative: on' "$log" || ok=0 ;;
  esac
  case $five in
    five) grep -q 'phase 1: levers five' "$log" || ok=0 ;;
    none) ! grep -q 'phase 1: levers' "$log" || ok=0 ;;
  esac
  if [ "$ok" = 1 ]; then note "server $name: its log names attention $attn, speculative $spec, phase 1 $five"
  else note "server $name: its log does NOT name attention $attn, speculative $spec, phase 1 $five"; RC=1; fi
}
serve plain-bf16 "$SPEC_ROUNDS" --attn-q8 off --speculative off --p1 none; form plain-bf16 bf16 off none
serve plain-int8 "$SPEC_ROUNDS" --attn-q8 on --speculative off --p1 none; form plain-int8 int8 off none
serve spec-bf16 "$SPEC_ROUNDS" --attn-q8 off --speculative on --p1 none; form spec-bf16 bf16 on none
serve spec-int8 "$SPEC_ROUNDS" --attn-q8 on --speculative on --p1 none; form spec-int8 int8 on none
serve spec-int8-five "$SPEC_ROUNDS" --attn-q8 on --speculative on --p1 five; form spec-int8-five int8 on five
# The default: no form flag at all. It must be the int8 attention and the speculative loop, phase 1 off.
serve default 1; form default int8 on none
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- quality control of the day: int8 against BF16
echo '== inkrun q8-ab (both forms held, the KL of int8 from BF16 on w0) =='
set +e
timeout "${CAP_Q8}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
  --device cuda --n 32 --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
  --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" --events off --kv-window full \
  --tokens "$L/tokens.json" --q8-ab "$Q8_ROUNDS" --q8-kl "$L/w0.json" --q8-kl-from 32 --q8-kl-n 300 \
  --out "$O/inkrun-q8ab.json" > "$O/inkrun-q8ab.txt" 2>&1
r=$?
set -e
tail -3 "$O/inkrun-q8ab.txt"
echo "inkrun q8ab exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
[ "$r" = 0 ] || RC=$r
grep -q "int8 g64 kernels (both): .* sha256 $Q8_DIGEST" "$O/inkrun-q8ab.txt" \
  && note "q8ab: the int8 values are the Mac reading's (sha256 ${Q8_DIGEST:0:16})" \
  || { note "q8ab: the int8 values are NOT the Mac reading's"; RC=1; }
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
NAMES = ("plain-bf16", "plain-int8", "spec-bf16", "spec-int8", "spec-int8-five", "default")
S = {n: load(f"serve-{n}.json") for n in NAMES}
key = lambda x: (x["round"], x["id"], x["what"])
FIELDS = ("content", "thinking", "eval_count", "done_reason")
def same(b, a):
    A, B = {key(x): x for x in a}, {key(x): x for x in b}
    eq = [k for k in B if k in A and all(A[k][f] == B[k][f] for f in FIELDS)]
    return eq, [k for k in B if k not in eq], A, B
def first_diff(x, y):
    s, t = (x["thinking"] or "") + "\x00" + (x["content"] or ""), (y["thinking"] or "") + "\x00" + (y["content"] or "")
    i = next((i for i, (c, d) in enumerate(zip(s, t)) if c != d), None)
    return i if i is not None else min(len(s), len(t))
print("== identity WITHIN each attention form (measured): answers equal in text, reasoning, eval_count, done_reason")
gates = {}
for spec, plain in (("spec-bf16", "plain-bf16"), ("spec-int8", "plain-int8"), ("spec-int8-five", "plain-int8"), ("default", "spec-int8")):
    a, b = S[plain], S[spec]
    if not (a and b):
        print(f"   {spec} against {plain}: no figure (a server run failed)")
        gates[spec] = False
        continue
    eq, diff, A, B = same(b, a)
    gates[spec] = not diff
    print(f"   {spec} against {plain}: {len(eq)} of {len(B)} equal; different: {diff[:6]}")
print("== BETWEEN the forms (a reading, not a gate: int8 is not bit for bit with BF16)")
for x, y in (("plain-int8", "plain-bf16"), ("spec-int8", "spec-bf16")):
    a, b = S[y], S[x]
    if not (a and b):
        print(f"   {x} against {y}: no figure")
        continue
    eq, diff, A, B = same(b, a)
    pos = [first_diff(B[k], A[k]) for k in diff if k in A]
    r0 = [k for k in diff if k[0] == 0 and k[2] == "first"]
    print(f"   {x} against {y}: {len(diff)} of {len(B)} answers differ ({len(r0)} of the 7 round 0 first answers); "
          f"first differing character of reasoning then text, median {med(pos) if pos else '-'}, smallest {min(pos) if pos else '-'}")
print("== tok/s per kind (measured): eval_count / eval_duration summed over a kind's prompts, a round; median [range]")
def rates(d, k):
    out = []
    for r in sorted({x["round"] for x in d if x["round"] > 0}):
        xs = [x for x in d if x["kind"] == k and x["round"] == r and x["what"] == "first"]
        out.append(sum(x["eval_count"] for x in xs) / (sum(x["eval_duration"] for x in xs) / 1e9))
    return out
base = next((d for d in S.values() if d), [])
kinds = sorted({x["kind"] for x in base})
R = {n: {k: rates(d, k) for k in kinds} for n, d in S.items() if d}
for n in R:
    print(f"   {n:15s} " + "  ".join(f"{k} {med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]" for k, v in R[n].items() if v))
print("== ratios formed round by round (measured), median [range]")
ratios = {}
for num, den in (("plain-int8", "plain-bf16"), ("spec-bf16", "plain-bf16"), ("spec-int8", "spec-bf16"),
                 ("spec-int8", "plain-bf16"), ("spec-int8-five", "spec-int8")):
    if num not in R or den not in R:
        print(f"   {num} over {den}: no figure")
        continue
    row = []
    for k in kinds:
        q = [y / x for x, y in zip(R[den][k], R[num][k])]
        ratios[(num, den, k)] = med(q)
        row.append(f"{k} x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]")
    print(f"   {num} over {den}: " + ", ".join(row))
print("== memory at the peak (measured, nvidia-smi every 250 ms over the server's life)")
peaks = {}
for n in NAMES:
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    peaks[n] = max(v) / 1024 if v else 0.0
    st = next((x for x in (S[n] or []) if x["what"] == "stream"), None)
    print(f"   {n:15s} {peaks[n]:.2f} GiB; streamed answer in {st['chunks'] if st else '-'} chunks of {st['eval_count'] if st else '-'} tokens")
d, si = R.get("default"), R.get("spec-int8")
if d and si:
    print("   default, its one timed round over spec-int8's median: " + ", ".join(f"{k} x{d[k][0] / med(si[k]):.3f}" for k in kinds))
print("== quality control of the day (measured, inkrun --q8-ab, teacher-forced on w0)")
q = load("inkrun-q8ab.json")
kl = (q or {}).get("kl") or {}
if kl:
    rq = q["ratio_q8_over_base_tokens_per_second"]
    print(f"   KL mean {kl['kl_mean']:.6f}, median {kl['kl_median']:.6f}, p95 {kl['kl_p95']:.6f}, max {kl['kl_max']:.6f}; "
          f"top-1 {kl['top1_agree']}/{kl['positions']}; max |dlogit| {kl['max_abs_dlogit']:.4f}; one-row step q8 over base "
          f"x{rq['median']:.4f} [{rq['range'][0]:.4f}, {rq['range'][1]:.4f}]; tokens of round 0 equal {q['tokens_equal_round0']}, "
          f"first difference at step {q['first_token_difference']}")
else:
    print("   no figure")
print("== the rules of the prereg")
c3 = bool(gates.get("spec-bf16") and gates.get("spec-int8"))
qok = bool(kl) and kl["kl_mean"] <= 0.005 and kl["top1_agree"] >= 290
print(f"   control 3 (identity within each form): {'HOLDS' if c3 else 'FAILS'}")
print(f"   control 4 (five within int8): {'HOLDS' if gates.get('spec-int8-five') else 'FAILS'}")
print(f"   control 5 (the default is spec-int8, its answers equal): {'HOLDS' if gates.get('default') else 'FAILS'}")
print(f"   control 6 (KL mean 0.005 or less, top-1 290 of 300 or more): {'HOLDS' if qok else 'FAILS'}")
try:
    up = all(ratios[("plain-int8", "plain-bf16", k)] >= 1.05 for k in ("reasoning", "code", "chat"))
    sp = all(ratios[("spec-int8", "spec-bf16", k)] >= 1.0 for k in kinds)
    mem = 0 < peaks["plain-int8"] <= peaks["plain-bf16"] - 0.4 and 0 < peaks["spec-int8"] <= peaks["spec-bf16"] - 0.4
    print(f"   plain-int8 over plain-bf16 x1.05 or more on reasoning, code and chat: {up}; spec-int8 over spec-bf16 "
          f"x1.00 or more on every kind: {sp}; each int8 peak 0.4 GiB or more under its BF16 peak: {mem}")
    ok = c3 and qok and gates.get("default") and up and sp and mem
    print(f"   the int8 default: {'HOLDS' if ok else 'NOT confirmed as written: the operator decides on reverting 4f09464d'}")
    sk = bool(gates.get("spec-int8") and gates.get("default"))
    print(f"   the speculative default: {'HOLDS' if sk else 'NOT confirmed: the operator decides on reverting 291582b5'}")
    print("   five over spec-int8 (a reading; five stays off by default): " + ", ".join(f"{k} x{ratios[('spec-int8-five', 'spec-int8', k)]:.3f}" for k in kinds))
except KeyError as e:
    print(f"   rules: no figure ({e})")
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

# The figures are read against arms of this same job, on a pinned flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-serve-q8-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
