#!/usr/bin/env bash
# Inkling 2 Mini on CUDA through `llvq serve`, on one L4: speculative sampling with each pass decided and drawn on the
# card, no row of logits read back (`--sampled-draw card`), over the head's q on the card (`--sampled-head-q card`),
# the served head and the plain server (proofs/preregistration-inkling-sampled2-2026-12-13.md).
#   Servers, one after the other, int8 attention, every form option named: plain (--speculative off), h0 (the served
#   head, --sampled-phases on), h1 (h0 + --sampled-head-q card), h3 (h1 + --sampled-draw card), h3c (h1 +
#   --sampled-draw check, a short set). plain to h3 answer the prompts and seeds of inkling-headq.sh with shorter
#   answers (greedy identity 30 at 64 tokens, sampled timed at T 1.0 / top_p 1.0 and T 0.7 / top_p 0.9 at 128 tokens,
#   a second turn and a stream, the repeat set); plain and h3 also the position-3 and position-5 sets (1,000 seeds
#   each, 3 and 5 tokens). Before them, one inkrun decodes the distribution prompt greedily for 6 tokens and writes
#   the logits of each position: their exact distributions.
# Built from ops/jobs/inkling-headq.sh (itself from ops/jobs/TEMPLATE-inkling-serve.sh); the checks come from
# ops/jobs/lib-card.sh. Gate 3 is deviation E2 of the headq prereg, repaired.
# FLAVOR=l4x1. Duration, estimated: inputs 6 min, oracle 0.5, logits dump 2.5, plain 1.5 + 7 + 3.5, h0 1.5 + 5,
# h1 1.5 + 5, h3 1.5 + 5 + 3.5, h3c 1.5 + 1.5: about 45 minutes, 38 to 55; $0.60 at 0.80 $/h. Timeout 60 min (at
# most $0.80).
#
#   DRY_RUN=1 bash ops/jobs/inkling-sampled2.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-sampled2.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-sampled2-2026-12-13.md)
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=3
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-perf-2026-12-13.json)
SPEC_PROMPTS_GZ=$(card_pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(card_sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-sampled2-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L4" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-60m}
# caps in minutes: the logits dump, one server's client (full set), the check arm's client
CAPS="5 14 5"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named. The plain server takes no option of the loop: llvq serve refuses them with
# --speculative off.
ATTN=(--attn-q8 on --attn-window full)
PLAIN=(--speculative off --speculative-sampling off "${ATTN[@]}")
H0=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned "${ATTN[@]}" --sampled-phases on)
H1=("${H0[@]}" --sampled-head-q card)
H3=("${H1[@]}" --sampled-draw card)
H3C=("${H1[@]}" --sampled-draw check)
card_served_want none "${PLAIN[@]}" > /dev/null
card_served_want head "${H0[@]}" > /dev/null
card_served_want head "${H1[@]}" > /dev/null
card_served_want head "${H3[@]}" > /dev/null
card_served_want head "${H3C[@]}" > /dev/null

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  card_bucket_has "$BUCKET" "${IN#/out/}" config.json model.safetensors codes.sha256 tokenizer.json mtp/mtp.safetensors \
    tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of the draws lever>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

q() { printf '%q ' "$@"; }
PRE=$(printf 'SERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nSPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nPLAIN=(%s)\nH0=(%s)\nH1=(%s)\nH3=(%s)\nH3C=(%s)\nexport HF_HOME=/tmp/hf' \
  "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$(q "${PLAIN[@]}")" "$(q "${H0[@]}")" "$(q "${H1[@]}")" "$(q "${H3[@]}")" "$(q "${H3C[@]}")")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq inkrun oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
H=$(llvq serve --help 2>&1)
for o in --sampled-phases --sampled-head-q --sampled-draw --spec-rows --device-pick --spec-rule; do
  echo "$H" | grep -q -- "$o" || { echo "STOP: this llvq has no $o (built before the draws lever)" >&2; exit 1; }
done
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L4,' "$O/gpu-before.txt" || { echo 'STOP: not an L4' >&2; exit 1; }
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers" "$L/tables"
date -u | tee "$O/clock.txt"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/codes.sha256" "$IN/tokenizer.json" "$L/"
test "$(stat -c %s "$L/model.safetensors")" = "$TEXTONLY_BYTES"
for i in $(seq 0 $((LAYERS - 1))); do tar -xf "$IN/layers/L$(printf %02d "$i").tar" -C "$L/layers"; done
test "$(card_sha "$L/config.json")" = "$CONFIG_SHA"
test "$(card_sha "$L/model.safetensors")" = "$TEXTONLY_SHA"
test "$(card_sha "$L/codes.sha256")" = "$MANIFEST_SHA"
test "$(card_sha "$L/tokenizer.json")" = "$TOKENIZER_SHA"
(cd "$L/layers" && sha256sum --quiet -c ../codes.sha256) 2>&1 | tee "$O/codes-check.txt"
cp "$IN/tables/unembed.q4g64.llvqraw" "$IN/tables/embed.q4g64.llvqraw" "$L/tables/"
test "$(card_sha "$L/tables/unembed.q4g64.llvqraw")" = "$UNEMBED_TABLE_SHA"
test "$(card_sha "$L/tables/embed.q4g64.llvqraw")" = "$EMBED_TABLE_SHA"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(card_sha "$L/mtp.safetensors")" = "$MTP_SHA"
card_unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
card_unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
card_unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
python3 - "$L" <<'PY'
import json, sys
d = sys.argv[1]
f = {"name": "inkling2-mini:sampled2", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json", "drafter": "head"}
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
# The distribution prompt's held-out ids (the template's), under the key inkrun reads.
p = next(x for x in json.load(open(f"{d}/spec-prompts.json"))["prompts"] if x["id"] == "mtbench-084")
json.dump({"first": p["ids"]}, open(f"{d}/first-tokens.json", "w"))
PY
cp "$L/inkling.json" "$O/inkling.json"
cp "$L/first-tokens.json" "$O/first-tokens.json"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_DUMP CAP_SERVE CAP_CHECK <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }

echo '== the exact distributions of tokens 1 to 6 on the greedy path: inkrun in the server form, a row a position =='
set +e
timeout "${CAP_DUMP}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
  --tokens "$L/first-tokens.json" --prompt-key first --n 6 --device cuda --require-layers "$LAYERS" --moe four \
  --glue fused --attn fused+scores --attn-q8 on --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" \
  --embed-tables "$L/tables" --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 \
  --attn-chunk 128 --logits-out "$O/first-logits.f32" --out "$O/inkrun-dump.json" > "$O/inkrun-dump.txt" 2>&1
r=$?
set -e
note "logits dump: inkrun exit $r, $(stat -c %s "$O/first-logits.f32" 2>/dev/null || echo 0) bytes"
[ "$r" = 0 ] || RC=$r

cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT SET: SET full (the shortened set of inkling-headq.sh), sets (full, then
the position-3 and position-5 sets) or check (the sampled timed set's round 0 at both settings). A request the server
refuses is kept with its error. Every request at a temperature above zero is listed in order in OUT's `sampled`
field: the server logs its lines for each, in the same order."""
import json, sys, time, urllib.error, urllib.request
host, model, prompts, rounds, out, which = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5], sys.argv[6]
TEMPS = [(1.0, 1.0), (0.7, 0.9)]
GREEDY_MAX, SAMPLED_MAX = 64, 128
def chat(messages, n, temp=0.0, top_p=None, seed=None, stream=False):
    opts = {"temperature": temp, "num_predict": n}
    if top_p is not None:
        opts["top_p"] = top_p
    if seed is not None:
        opts["seed"] = seed
    body = {"model": model, "messages": messages, "think": True, "stream": stream, "keep_alive": -1, "options": opts}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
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
                if x.get("error"):
                    return {"error": x["error"], "wall_s": time.time() - t0}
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
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:400]!r}", "wall_s": time.time() - t0}
res, sampled = [], []
def rec(a, r, p, what, temp=0.0, top_p=None, seed=None):
    m = a.get("message") or {}
    x = {"round": r, "id": p["id"], "kind": p["kind"], "what": what, "temp": temp, "top_p": top_p, "seed": seed,
         "content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
         "eval_duration": a.get("eval_duration"), "prompt_eval_count": a.get("prompt_eval_count"),
         "done_reason": a.get("done_reason"), "chunks": a.get("chunks"), "wall_s": a["wall_s"], "error": a.get("error")}
    res.append(x)
    if temp > 0:
        sampled.append(len(res) - 1)
    return x
held = [p for p in prompts if p["kind"] != "edit"]
if which != "check":
    for r in range(rounds + 1):
        for p in held:
            x = rec(chat([{"role": "user", "content": p["text"]}], GREEDY_MAX), r, p, "greedy")
            print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
            if r == 0:
                two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                       {"role": "user", "content": "Say it again in fewer words."}]
                rec(chat(two, GREEDY_MAX), 0, p, "greedy second turn")
for ti, (temp, top_p) in enumerate(TEMPS):
    for r in range(1 if which == "check" else rounds + 1):
        for pi, p in enumerate(prompts):
            seed = 1000 * ti + 100 * r + pi
            x = rec(chat([{"role": "user", "content": p["text"]}], SAMPLED_MAX, temp, top_p, seed), r, p, "sampled", temp, top_p, seed)
            print(f"T {temp} round {r} {p['id']}: {x['eval_count']} tokens in {(x['eval_duration'] or 0) / 1e9:.3f} s, {x['done_reason']} {x['error'] or ''}", flush=True)
if which != "check":
    p = held[0]
    first = next(x for x in res if x["what"] == "sampled" and x["temp"] == 1.0 and x["round"] == 0 and x["id"] == p["id"])
    two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
    rec(chat(two, SAMPLED_MAX, 1.0, 1.0, 7), 0, p, "sampled second turn", 1.0, 1.0, 7)
    q = next(x for x in prompts if x["kind"] == "reasoning")
    rec(chat([{"role": "user", "content": q["text"]}], SAMPLED_MAX, 1.0, 1.0, 8, stream=True), 0, q, "sampled stream", 1.0, 1.0, 8)
    # The repeat set: round 1's sampled requests at T 1.0 again, same seeds, at the end: a seed gives one answer.
    for pi, p in enumerate(prompts):
        rec(chat([{"role": "user", "content": p["text"]}], SAMPLED_MAX, 1.0, 1.0, 100 + pi), 1, p, "sampled repeat", 1.0, 1.0, 100 + pi)
if which == "sets":
    d = next(x for x in prompts if x["id"] == "mtbench-084")
    for what, n, base in (("position 3", 3, 20_000), ("position 5", 5, 30_000)):
        for seed in range(1000):
            rec(chat([{"role": "user", "content": d["text"]}], n, 1.0, 1.0, base + seed), 0, d, what, 1.0, 1.0, base + seed)
        print(f"{what} set: 1000 answers", flush=True)
json.dump({"answers": res, "sampled": sampled}, open(out, "w"), indent=1)
PY
# serve NAME SET CAP FLAG...: one server, its memory polled, its client run, its load line guarded, then stopped.
serve() {
  local name=$1 set=$2 cap=$3
  shift 3
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 120; then
    set +e
    timeout "${cap}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:sampled2 "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" "$set" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    tail -2 "$O/client-$name.txt"
    note "server $name: client exit $r ($(date -u +%H:%M:%S))"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 120 s"
    tail -20 "$O/server-$name.log"
    RC=1
  fi
  card_server_stop
  local drafter=head
  [ "$name" = plain ] && drafter=none
  card_served_guard "$O/server-$name.log" "$drafter" "$@" > "$O/guard-$name.txt" 2>&1 || RC=1
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve plain sets "$CAP_SERVE" "${PLAIN[@]}"
serve h0 full "$CAP_SERVE" "${H0[@]}"
serve h1 full "$CAP_SERVE" "${H1[@]}"
serve h3 sets "$CAP_SERVE" "${H3[@]}"
serve h3c check "$CAP_CHECK" "${H3C[@]}"
# Each lever's load line names it.
for x in 'h0 phases timed, head q on the host, rows p on the host, draws on the host' \
  'h1 phases timed, head q on the card, rows p on the host, draws on the host' \
  'h3 phases timed, head q on the card, rows p on the host, draws on the card' \
  'h3c phases timed, head q on the card, rows p on the host, draws on the check'; do
  n=${x%% *}
  if grep -q -F "speculative sampling: ${x#* }" "$O/server-$n.log"; then note "server $n: its levers are named"; else
    note "server $n: NO line 'speculative sampling: ${x#* }'"; RC=1; fi
done
grep -q -F 'NVRTC sampdraw unit:' "$O/server-h3.log" && note 'server h3: the sampdraw unit is compiled' || { note 'server h3: NO sampdraw unit'; RC=1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- the readings, by the prereg's rules
python3 - "$O" "$L/tokenizer.json" <<'PY' | tee -a "$O/summary.txt"
import json, math, os, random, re, statistics, struct, sys
o, tokpath = sys.argv[1], sys.argv[2]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
NAMES = ("plain", "h0", "h1", "h3", "h3c")
SPEC = ("h0", "h1", "h3")
S = {n: load(f"serve-{n}.json") for n in NAMES}
A = {n: (S[n] or {}).get("answers", []) for n in NAMES}
def crit(df, z=3.090232):
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3
LINE = re.compile(r"llvq: (plain|speculative) sampling: (\d+) (?:picks|tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, (\d+) accepted, copies (\d+) of (\d+)),.*?mean ln p (-?[\d.]+|NaN|-?inf) over (\d+) tokens")
PH = re.compile(r"llvq: sampled phases: (\d+) passes, ms draft forward ([\d.-]+), draft q ([\d.-]+), rows read ([\d.-]+), accept ([\d.-]+), residual ([\d.-]+), rest ([\d.-]+)")
RW = re.compile(r"llvq: sampled rows: tests decided on the card (\d+) accepted (\d+) rejected, straddled (\d+), on the host (\d+); passes drawn on the card (\d+), on the host by name (\d+)")
def read_log(n):
    p = os.path.join(o, f"server-{n}.log")
    return open(p, errors="replace").read().splitlines() if os.path.exists(p) else []
info, phases, rows = {}, {}, {}
gate = all(S[n] for n in NAMES)
for n in NAMES:
    if not S[n]:
        print(f"   server {n}: no client file"); continue
    lines = read_log(n)
    L = [m.groups() for m in (LINE.search(l) for l in lines) if m]
    P = [m.groups() for m in (PH.search(l) for l in lines) if m]
    R = [m.groups() for m in (RW.search(l) for l in lines) if m]
    idx = [i for i in S[n]["sampled"] if not A[n][i]["error"]]
    want = "plain" if n == "plain" else "speculative"
    if len(L) != len(idx) or any(g[0] != want for g in L) or (n != "plain" and (len(P) != len(idx) or len(R) != len(idx))):
        print(f"   server {n}: {len(L)} sampled lines, {len(P)} phase lines, {len(R)} rows lines for {len(idx)} answered sampled requests: the log is not read")
        gate = False
        continue
    for k, i in enumerate(idx):
        info[(n, i)] = L[k]
        if n != "plain":
            phases[(n, i)], rows[(n, i)] = P[k], R[k]
summary = open(os.path.join(o, "summary.txt")).read()
for n in NAMES:
    g = open(os.path.join(o, f"guard-{n}.txt")).read() if os.path.exists(os.path.join(o, f"guard-{n}.txt")) else ""
    if "passes" not in g:
        print(f"   server {n}: the served-form guard does not pass"); gate = False
if "NO line" in summary or "NO sampdraw" in summary:
    print("   a lever is not named in its load line"); gate = False
print("== gate 1: greedy identity against plain (30 answers each)")
key = lambda x: (x["round"], x["id"], x["what"])
FIELDS = ("content", "thinking", "eval_count", "done_reason")
greedy = lambda n: {key(x): x for x in A[n] if x["what"].startswith("greedy")}
for n in SPEC:
    P, X = greedy("plain"), greedy(n)
    k = sum(1 for q in P if q in X and all(P[q][f] == X[q][f] for f in FIELDS))
    gate = gate and k == len(P) == 30
    print(f"   {n}: {k} of {len(P)} equal")
print("== gate 2: a seed gives one answer")
def text_of(x):
    return x["thinking"] + "\x00" + x["content"]
def keyed(n, whats):
    return {(x["round"], x["id"], x["what"], x.get("temp"), x.get("top_p"), x.get("seed")): x for x in A[n] if x["what"] in whats and not x["error"]}
for n in ("plain",) + SPEC:
    first = keyed(n, ("sampled",))
    rep = [x for x in A[n] if x["what"] == "sampled repeat" and not x["error"]]
    same = sum(1 for x in rep if (k := (1, x["id"], "sampled", 1.0, 1.0, x["seed"])) in first and text_of(first[k]) == text_of(x) and first[k]["eval_count"] == x["eval_count"])
    ok = len(rep) == 7 and same == 7
    gate = gate and ok
    print(f"   {n}: the same request twice on one server, {same} of {len(rep)} equal: {'PASSES' if ok else 'FAILS'}")
def agree(a, b, sel, what):
    global gate
    P, X = keyed(a, ("sampled",)), keyed(b, ("sampled",))
    shared = [k for k in P if k in X and sel(k)]
    same = sum(1 for k in shared if text_of(P[k]) == text_of(X[k]) and P[k]["eval_count"] == X[k]["eval_count"])
    ok = bool(shared) and same == len(shared)
    gate = gate and ok
    print(f"   {a} and {b}, {what}: {same} of {len(shared)} shared sampled answers equal: {'PASSES' if ok else 'FAILS'}")
agree("h3", "h3c", lambda k: True, "two server starts")
agree("h3", "h1", lambda k: k[3] == 0.7, "T 0.7 / top_p 0.9 (the host path by name)")
P, X = keyed("h0", ("sampled",)), keyed("h1", ("sampled",))
shared = [k for k in P if k in X]
same = sum(1 for k in shared if text_of(P[k]) == text_of(X[k]))
print(f"   reported: h0 and h1 give the same text on {same} of {len(shared)} sampled requests")
# ---- the dump: six rows, the greedy path's distributions, keyed by the server's rendering
tok = json.load(open(tokpath))
vocab = {i: t for t, i in tok["model"]["vocab"].items()}
special = set()
for a_ in tok.get("added_tokens", []):
    vocab[a_["id"]] = a_["content"]
    if a_.get("special"):
        special.add(a_["id"])
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs, k_ = bs[:], 0
for b_ in range(256):
    if b_ not in bs:
        bs.append(b_); cs.append(256 + k_); k_ += 1
dec = {chr(c): b_ for b_, c in zip(bs, cs)}
def skey(i):
    if i in special:
        return ""
    t = vocab.get(i, "")
    try:
        t = bytes(dec[ch] for ch in t).decode("utf-8", "replace")
    except KeyError:
        pass
    return "".join(t.split())
def dist(row, f=1.0):
    m = max(x for x in row if x == x)
    w = [math.exp((x - m) / f) for x in row]
    s = sum(w)
    p = {}
    for i, x in enumerate(w):
        if x > 0:
            kk = skey(i)
            p[kk] = p.get(kk, 0.0) + x / s
    return p
dump = load("inkrun-dump.json") or {}
raw = open(os.path.join(o, "first-logits.f32"), "rb").read() if os.path.exists(os.path.join(o, "first-logits.f32")) else b""
V = (dump.get("logits_file") or {}).get("vocab") or 0
toks = dump.get("tokens") or []
nrows = len(raw) // (4 * V) if V else 0
def row(j):
    return struct.unpack(f"<{V}f", raw[4 * V * j: 4 * V * (j + 1)])
def chi(p0, got, n):
    big = sorted((k for k in p0 if p0[k] * n >= 5), key=lambda k: -p0[k])
    e = [p0[k] * n for k in big] + [(1 - sum(p0[k] for k in big)) * n]
    c = [got.get(k, 0) for k in big] + [n - sum(got.get(k, 0) for k in big)]
    x2 = sum((a - b) ** 2 / b for a, b in zip(c, e) if b > 0)
    df = sum(1 for b in e if b > 0) - 1
    return x2, df, list(zip(big + ["(rest)"], c, [round(x, 1) for x in e]))
def power(p0, n, label):
    big = sorted((k for k in p0 if p0[k] * n >= 5), key=lambda k: -p0[k])
    base = [p0[k] for k in big] + [max(0.0, 1 - sum(p0[k] for k in big))]
    rng = random.Random(17)
    def sim(q):
        hits = 0
        for _ in range(200):
            cnt = [0] * len(q)
            for _ in range(n):
                u, acc = rng.random() * sum(q), 0.0
                for j, v in enumerate(q):
                    acc += v
                    if u < acc:
                        cnt[j] += 1; break
            got = {k: cnt[j] for j, k in enumerate(big)}
            x2, df, _ = chi(p0, got, n)
            hits += df >= 1 and x2 >= crit(df)
        return hits / 200
    out = []
    for tv in (0.01, 0.03):
        q = base[:]
        if len(q) > 1:
            d = min(tv, q[0]); q[0] -= d; q[1] += d
        out.append(f"{sim(q):.2f} at a total variation of {tv} moved from the top to the second")
    print(f"   power on the dump, {label} (computed, 200 trials, {n} answers): " + "; ".join(out) + f"; size {sim(base):.2f}")
print("== gate 3: the first text token (position 3), 1,000 answers, against the dump's row 2, chi-square at 1e-3")
if nrows >= 5 and len(toks) >= 4:
    pre = 1.0
    for j in (0, 1):
        pre *= dist(row(j)).get(skey(toks[j]), 0.0) if toks[j] in special else 0.0
    p3 = {k: v * pre for k, v in dist(row(2)).items()}
    print(f"   greedy path {toks[:6]}; tokens 1 and 2 special, P(t1) P(t2 | t1) = {pre:.9f}")
    for n in ("plain", "h3"):
        got = {}
        for x in A[n]:
            if x["what"] == "position 3" and not x["error"]:
                kk = "".join((x["thinking"] + x["content"]).split())
                got[kk] = got.get(kk, 0) + 1
        N = sum(got.values())
        x2, df, cells = chi(p3, got, N)
        ok = N == 1000 and df >= 1 and x2 < crit(df)
        gate = gate and ok
        print(f"   {n}: chi2 {x2:.2f} on {df} df against {crit(df):.1f}, {N} answers, cells {cells}: {'PASSES' if ok else 'FAILS'}")
    power(p3, 1000, "position 3")
    print("== gate 4: the fifth token after the greedy tokens 3 and 4, against the dump's row 4, chi-square at 1e-3")
    pfx = skey(toks[2]) + skey(toks[3])
    p5 = dist(row(4))
    print(f"   prefix {pfx!r} (tokens {toks[2]}, {toks[3]})")
    n5 = []
    for n in ("plain", "h3"):
        got = {}
        for x in A[n]:
            if x["what"] == "position 5" and not x["error"]:
                kk = "".join((x["thinking"] + x["content"]).split())
                if kk.startswith(pfx):
                    got[kk[len(pfx):]] = got.get(kk[len(pfx):], 0) + 1
        N = sum(got.values())
        n5.append(N)
        x2, df, cells = chi(p5, got, N) if N else (float("inf"), 0, [])
        ok = N >= 500 and df >= 1 and x2 < crit(df)
        gate = gate and ok
        print(f"   {n}: chi2 {x2:.2f} on {df} df against {crit(df) if df else float('nan'):.1f}, {N} of 1000 answers on the prefix, cells {cells}: {'PASSES' if ok else 'FAILS'}")
    power(p5, max(min(n5), 1), "position 5")
else:
    print(f"   the dump is not read ({nrows} rows, tokens {toks})"); gate = False
print("== gate 5: the check arm")
hc_err = [x for x in A["h3c"] if x["error"]]
hc_rows = [rows[k] for k in rows if k[0] == "h3c"]
drawn_c = sum(int(r[4]) for r in hc_rows)
refusals = [l for l in read_log("h3c") if "sampled draw check" in l]
ok = bool(S["h3c"]) and not hc_err and not refusals and drawn_c >= 100
gate = gate and ok
print(f"   {len(hc_err)} refused requests, {len(refusals)} check lines in the log, {drawn_c} passes drawn on the card: {'PASSES' if ok else 'FAILS'}")
for x in hc_err[:5]:
    print(f"   refused: {x['error'][:300]}")
print("== gate 6: h3 draws on the card")
for temp in (1.0, 0.7):
    g = [rows[("h3", i)] for i, x in enumerate(A["h3"]) if x["what"] == "sampled" and x["temp"] == temp and ("h3", i) in rows]
    d, h = sum(int(r[4]) for r in g), sum(int(r[5]) for r in g)
    ok = (d + h > 0 and d / (d + h) >= 0.9) if temp == 1.0 else (d == 0 and h > 0)
    gate = gate and ok
    print(f"   T {temp}: {d} passes drawn on the card, {h} on the host by name: {'PASSES' if ok else 'FAILS'}")
print("== gate 7: mean ln p of the timed sampled answers, minus plain, within 3 SE (Welch)")
def lps(n, temp):
    return [float(info[(n, i)][-2]) for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and (n, i) in info and int(info[(n, i)][-1]) > 0]
for n in SPEC:
    for temp in (1.0, 0.7):
        a, b = lps("plain", temp), lps(n, temp)
        if len(a) < 2 or len(b) < 2:
            print(f"   {n} T {temp}: too few answers"); gate = False; continue
        se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
        d = statistics.mean(b) - statistics.mean(a)
        ok = abs(d) <= 3 * se
        gate = gate and ok
        print(f"   {n} T {temp}: difference {d:+.4f}, 3 SE {3 * se:.4f}: {'PASSES' if ok else 'FAILS'}")
print(f"== gates: {'PASS' if gate else 'FAIL'}")
print("== tok/s (measured): eval_count / eval_duration summed over a kind's prompts a round, median of rounds 1 to 3 [range]")
def rate(n, temp, kind, r):
    xs = [x for x in A[n] if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and x["round"] == r]
    s = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / s if s > 0 else 0.0
kinds = sorted({x["kind"] for x in A["plain"]}) if A["plain"] else []
ratio = {}
for temp in (1.0, 0.7):
    for kind in kinds:
        R = {n: [rate(n, temp, kind, r) for r in (1, 2, 3)] for n in ("plain",) + SPEC}
        line = f"   T {temp} {kind:9s}" + "".join(f" {n} {med(R[n]):7.2f}" for n in R)
        for a, b in (("h0", "plain"), ("h1", "h0"), ("h3", "h1"), ("h3", "h0")):
            qs = [x / y if y > 0 else 0.0 for x, y in zip(R[a], R[b])]
            ratio[(a, b, temp, kind)] = med(qs)
            line += f"  {a}/{b} x{med(qs):.3f} [{min(qs):.3f}, {max(qs):.3f}]"
        print(line)
print("== phases, ms a pass (measured, host timers), sampled timed answers, rounds 0 to 3")
for n in SPEC:
    for temp in (1.0, 0.7):
        for kind in kinds:
            g = [phases[(n, i)] for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and (n, i) in phases]
            ps = sum(int(x[0]) for x in g)
            if ps:
                v = [sum(float(x[j]) for x in g) / ps for j in range(1, 7)]
                print(f"   {n} T {temp} {kind:9s} {ps} passes: draft forward {v[0]:.2f}, draft q {v[1]:.2f}, rows read {v[2]:.2f}, accept {v[3]:.2f}, residual {v[4]:.2f}, rest {v[5]:.2f}")
print("== tokens a pass and how the passes were decided (measured, server log)")
for n in SPEC + ("h3c",):
    for temp in (1.0, 0.7):
        g = [(info[(n, i)], rows[(n, i)]) for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and (n, i) in info]
        passes = sum(int(a[2]) for a, _ in g)
        if passes:
            tokn = sum(int(a[1]) for a, _ in g) - len(g)
            r = [sum(int(b[j]) for _, b in g) for j in range(6)]
            print(f"   {n} T {temp}: {tokn / passes:.3f} tokens a pass; passes drawn on the card {r[4]}, on the host by name {r[5]}; tests on the host {r[3]}")
peaks = {}
for n in NAMES:
    pth = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(pth) if l.strip().isdigit()] if os.path.exists(pth) else []
    peaks[n] = max(v) / 1024 if v else 0.0
    print(f"   peak memory, {n}: {peaks[n]:.2f} GiB")
for lever, a, b in (("head q on the card", "h1", "h0"), ("draws on the card", "h3", "h1")):
    r1 = ratio.get((a, b, 1.0, "reasoning"), 0)
    low = [k for k in kinds if ratio.get((a, b, 1.0, k), 0) < 0.99]
    keep = gate and r1 >= 1.03 and not low
    print(f"== rule, {lever} ({a}/{b}): {'KEEP (proposed as served default)' if keep else 'OFF'}: reasoning x{r1:.3f} at T 1.0" + (f", under x0.99 on {low}" if low else "") + ("" if gate else ", a gate failed"))
PY
ls -la "$O"
exit $RC
JOB

N=$(card_job_size "$PRE" "$BODY")
JOBSCRIPT="set -euo pipefail
$PRE
$(card_job_lib)
$BODY"
if [ "$DRY" = 1 ]; then
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses, $N bytes; nothing launched" >&2
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  for b in inkrun llvq; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  exit 0
fi

uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-sampled2-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
