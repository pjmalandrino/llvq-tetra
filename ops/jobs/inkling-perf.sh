#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, the decode campaign of 2026-12-13 (proofs/preregistration-inkling-perf-2026-12-13.md): three
# leads of docs/archive/runtime-optimisation-2026-12-12.md, each off by default, each measured against its own off arm
# in this job, on one L40S.
#   lead 3, the server: `llvq serve --local` twice, plain then `--speculative on` (the drafter in the local file), each
#          asked the six held-out prompts (200 new tokens) and the TypeScript edit prompt (2,400) on /api/chat at
#          temperature 0 with the template's effort (think), round 0 then 3 timed rounds; tok/s = eval_count over
#          eval_duration a kind a round; every answer of the speculative server compared with the plain server's (text,
#          reasoning, eval_count, done_reason); a second turn and a streamed answer on each; the card's memory polled
#          every 250 ms over each server's life.
#   lead 6: `inkrun --spec` arms plain and auto on the fused drafter and the shared rows kernels, the rule TUNED
#          (5,0.8,0,0,8,0) against TUNED with a ledger of 4 (5,0.8,0,0,8,0,4), on the six held-out prompts and on the
#          first 2,000 ids of w0 (200 new tokens), round 0 the gate then 3 timed rounds.
#   lead 4: the held-out run of TUNED again with `--device-pick on`; plain and auto against the TUNED run, and the
#          plain tokens of the two runs compared.
# FLAVOR=l40sx1. Duration, estimated: inputs 2.3 min, oracle 0.5, server plain 4.5, server speculative 2.7, three
# held-out inkrun 7.5, two w0 inkrun 2.8: about 21 minutes, 18 to 30; $0.63 at 1.80 $/h. Timeout 50 min (at most
# $1.50).
#
#   DRY_RUN=1 bash ops/jobs/inkling-perf.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-perf.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-perf-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
TUNED=5,0.8,0,0,8,0
LEDGER=5,0.8,0,0,8,0,4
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
OUT_NAME=inkling-perf-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L40S" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-50m}
# caps in minutes: one held-out inkrun, one w0 inkrun, one server's requests (about 1.5 to 2 times the estimate)
CAPS="5 4 9"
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

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nTUNED=%q\nLEDGER=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nW0_SHA=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$TUNED" "$LEDGER" "$MTP_SHA" "$MTP_BYTES" "$W0_SHA" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in inkrun llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
llvq serve --help 2>&1 | grep -q -- '--speculative' || { echo 'STOP: this llvq has no --speculative (built before lead 3)' >&2; exit 1; }
# inkrun exits 1 on these refusals by design: read the message, not the exit code.
probe() { { inkrun --config x --checkpoint x --layers x --tokens x --device cuda --out x "$@" 2>&1 || true; } | grep -q -- "$PROBE_MSG"; }
PROBE_MSG='the picks of the arms of --spec'; probe --device-pick on \
  || { echo 'STOP: this inkrun has no --device-pick (built before lead 4)' >&2; exit 1; }
grep -a -q 'NVRTC pick unit' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no pick unit' >&2; exit 1; }
grep -a -q 'count_draft\[,ledger\]' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no ledger (built before lead 6)' >&2; exit 1; }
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
unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" "$L/tokenizer.json" \
  "$L/tables/unembed.q4g64.llvqraw" "$L/tables/embed.q4g64.llvqraw" "$L/w0.json" "$L/mtp.safetensors" \
  "$L/spec-prompts.json" "$L/serve-prompts.json" "$L/mtp-config.json" | tee "$O/files.sha256"
python3 - "$L" <<'PY' | tee "$O/w0-prompt.txt"
import json, sys
d = sys.argv[1]
ids = json.load(open(f"{d}/w0.json"))["ids"][:2000]
assert len(ids) == 2000
json.dump({"stop": [200010], "prompts": [{"kind": "reasoning", "id": "w0-2000", "ids": ids}]}, open(f"{d}/w0-prompt.json", "w"))
print("w0 prompt: the first 2000 ids of w0")
PY
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_HELD CAP_W0 CAP_SERVE <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }

# ---------------------------------------------------------------- lead 3: the server, plain then speculative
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
  local name=$1; shift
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
serve plain
serve spec --speculative on
grep -q 'speculative: on' "$O/server-spec.log" && note 'server spec: its log names the speculative path' \
  || { note 'server spec: NO speculative line in its log'; RC=1; }
grep -q 'speculative: on' "$O/server-plain.log" && { note 'server plain: a speculative line in its log'; RC=1; } || true
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- leads 6 and 4: inkrun
run() {
  local arm=$1 cap=$2; shift 2
  echo "== inkrun $arm ($*) =="
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores \
    --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" \
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 \
    --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
    --spec-moe shared --spec-k auto --draft-path fused --spec "$SPEC_ROUNDS" "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
gated() {
  python3 - "$O/inkrun-$1.json" "$2" "$3" <<'PY' | tee -a "$O/summary.txt" || RC=1
import json, sys
r = json.load(open(sys.argv[1]))
ledger, pick = int(sys.argv[2]), sys.argv[3] == "on"
ok = (r["gate_identical"] and not r["mismatches"] and r["draft_path"] == "fused" and r["arms"] == ["plain", "auto"]
      and (r["auto"] or {}).get("ledger", 0) == ledger and r.get("device_pick", False) == pick)
print(f"{sys.argv[1]}: gate {'PASSES' if r['gate_identical'] else 'FAILS'} ({len(r['mismatches'])} mismatches), "
      f"arms {r['arms']}, auto {r['auto']}, device_pick {r.get('device_pick')}: {'as planned' if ok else 'NOT as planned'}")
sys.exit(0 if ok else 1)
PY
}
HELD=(--spec-prompts "$L/spec-prompts.json" --spec-per-kind 2 --spec-max-new 200)
W0=(--spec-prompts "$L/w0-prompt.json" --spec-per-kind 1 --spec-max-new 200)
run held-tuned "$CAP_HELD" "${HELD[@]}" --spec-auto "$TUNED"; gated held-tuned 0 off
run held-pick "$CAP_HELD" "${HELD[@]}" --spec-auto "$TUNED" --device-pick on; gated held-pick 0 on
run held-ledger "$CAP_HELD" "${HELD[@]}" --spec-auto "$LEDGER"; gated held-ledger 4 off
run w0-tuned "$CAP_W0" "${W0[@]}" --spec-auto "$TUNED"; gated w0-tuned 0 off
run w0-ledger "$CAP_W0" "${W0[@]}" --spec-auto "$LEDGER"; gated w0-ledger 4 off
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- the readings, by the prereg's rules
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, os, statistics, sys
o = sys.argv[1]
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
med = statistics.median
print("== lead 3, the server (measured): tok/s = eval_count / eval_duration summed over a kind's prompts, a round")
a, b = load("serve-plain.json"), load("serve-spec.json")
if a and b:
    key = lambda x: (x["round"], x["id"], x["what"])
    A, B = {key(x): x for x in a}, {key(x): x for x in b}
    same = [k for k in A if k in B and all(A[k][f] == B[k][f] for f in ("content", "thinking", "eval_count", "done_reason"))]
    diff = [k for k in A if k not in same]
    print(f"   identity: {len(same)} of {len(A)} answers equal (text, reasoning, eval_count, done_reason); different: {diff[:6]}")
    kinds = sorted({x["kind"] for x in a})
    rounds = sorted({x["round"] for x in a if x["round"] > 0})
    keep = {}
    for k in kinds:
        def rate(d, r):
            xs = [x for x in d if x["kind"] == k and x["round"] == r and x["what"] == "first"]
            return sum(x["eval_count"] for x in xs) / (sum(x["eval_duration"] for x in xs) / 1e9)
        pa, pb = [rate(a, r) for r in rounds], [rate(b, r) for r in rounds]
        ratios = [y / x for x, y in zip(pa, pb)]
        keep[k] = med(ratios)
        print(f"   {k:9s} plain {med(pa):7.2f} [{min(pa):.2f}, {max(pa):.2f}]  speculative {med(pb):7.2f} [{min(pb):.2f}, {max(pb):.2f}]"
              f"  x{med(ratios):.3f} [{min(ratios):.3f}, {max(ratios):.3f}]")
    for d, n in ((a, "plain"), (b, "spec")):
        s = next((x for x in d if x["what"] == "stream"), None)
        print(f"   {n}: the streamed answer came in {s['chunks'] if s else '-'} chunks of {s['eval_count'] if s else '-'} tokens")
    peaks = {}
    for n in ("plain", "spec"):
        p = os.path.join(o, f"smi-{n}.txt")
        v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
        peaks[n] = max(v) / 1024 if v else 0.0
        print(f"   memory used at the peak, server {n}: {peaks[n]:.2f} GiB (nvidia-smi, 250 ms)")
    ok = (not diff and keep.get("edit", 0) >= 1.5 and keep.get("reasoning", 0) >= 1.3 and min(keep.values()) >= 0.97
          and 0 < peaks["spec"] <= peaks["plain"] + 1.0 and peaks["spec"] < 14.9)
    print(f"   lead 3 rule: {'KEEP (default stays off; the operator decides the default)' if ok else 'not kept as written'}")
else:
    print("   no figure: a server run failed")
print("== leads 6 and 4 (measured): auto over plain, median of 3 timed rounds [range]; plain and auto tok/s")
R = {n: load(f"inkrun-{n}.json") for n in ("held-tuned", "held-pick", "held-ledger", "w0-tuned", "w0-ledger")}
def row(n, kind, arm):
    return (((R[n] or {}).get("summary") or {}).get(kind) or {}).get(arm)
for n in R:
    for kind in sorted(((R[n] or {}).get("summary") or {})):
        p, x = row(n, kind, "plain"), row(n, kind, "auto")
        if p and x:
            print(f"   {n:12s} {kind:9s} plain {p['tok_per_s_median']:7.2f}  auto {x['tok_per_s_median']:7.2f}  "
                  f"x{x['ratio_median']:.3f} [{x['ratio_range'][0]:.3f}, {x['ratio_range'][1]:.3f}]")
def gain(a, b, kind, arm, f):
    x, y = row(a, kind, arm), row(b, kind, arm)
    return (y[f] - x[f]) if f == "ratio_median" else (y[f] / x[f]) if (x and y) else None
try:
    w0 = gain("w0-tuned", "w0-ledger", "reasoning", "auto", "ratio_median")
    held = {k: gain("held-tuned", "held-ledger", k, "auto", "ratio_median") for k in ("reasoning", "code", "chat")}
    print(f"   lead 6: w0 ratio {w0:+.3f} with the ledger; held-out " + ", ".join(f"{k} {v:+.3f}" for k, v in held.items()))
    print(f"   lead 6 rule: {'KEEP ledger 4 as a candidate' if w0 >= 0.03 and min(held.values()) >= -0.02 else 'DROP (TUNED stays)'}")
except Exception as e:
    print(f"   lead 6: no figure ({e})")
try:
    def toks(n):
        return {(x["id"], x["arm"]): x["token_ids"] for x in R[n]["runs"] if x["round"] == 0}
    t0, t1 = toks("held-tuned"), toks("held-pick")
    same = all(t0[k] == t1.get(k) for k in t0)
    g = {(k, arm): gain("held-tuned", "held-pick", k, arm, "tok_per_s_median") for k in ("reasoning", "code", "chat") for arm in ("plain", "auto")}
    print(f"   lead 4: tokens of the two runs {'identical' if same else 'DIFFERENT'}; on over off: "
          + ", ".join(f"{k} {arm} x{v:.3f}" for (k, arm), v in g.items()))
    ok = same and max(g.values()) >= 1.01 and min(g.values()) >= 0.995
    print(f"   lead 4 rule: {'KEEP (lever stays off by default; the operator decides)' if ok else 'DROP or not settled'}")
except Exception as e:
    print(f"   lead 4: no figure ({e})")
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
  --name "inkling-perf-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
