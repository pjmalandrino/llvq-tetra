#!/usr/bin/env bash
# Inkling 2 Mini on CUDA through `llvq serve`, on one L40S: speculative sampling with the head's q drawn on the card
# (`--sampled-head-q card`) and the acceptance tests decided from the card's sums of the rows (`--sampled-row-p card`)
# against the served head and the plain server (proofs/preregistration-inkling-headq-2026-12-13.md).
#   Servers, one after the other, int8 attention, every form option named: plain (--speculative off), h0 (the served
#   head, --sampled-phases on), h1 (h0 + --sampled-head-q card), h2 (h1 + --sampled-row-p card), hc (h0 + both levers
#   in check mode, a short set). plain to h2 answer the set of inkling-sampling.sh (greedy identity 30, sampled timed at
#   T 1.0 / top_p 1.0 and T 0.7 / top_p 0.9, a second turn and a stream, the 300-seed distribution set); plain and h2
#   also the 2,000-seed first-token set. Before them, one inkrun writes the prefill's logits of the first-token prompt:
#   its exact distribution.
# Built from ops/jobs/TEMPLATE-inkling-serve.sh; the checks come from ops/jobs/lib-card.sh.
#   Control (the fixed cost table of the sampled rule, commit 06627ed8): each server answers round 1's T 1.0 sampled
#   requests twice; h1, h2 and hc agree across their starts; plain gives the sampling job's 388 answers.
# FLAVOR=l40sx1. Duration, estimated: inputs 3 min, oracle 0.5, logits dump 1.5, plain 7 + 2.3, h0 6, h1 6,
# h2 6 + 2.3, hc 3: about 38 minutes, 32 to 44; $1.14 at 1.80 $/h. Timeout 50 min (at most $1.50).
#
#   DRY_RUN=1 bash ops/jobs/inkling-headq.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-headq.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-headq-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-perf-2026-12-13.json)
SPEC_PROMPTS_GZ=$(card_pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(card_sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
PLAIN_REF_GZ=$(card_pack ops/inkling/plain-reference-2026-12-13.json)
PLAIN_REF_SHA=$(card_sha ops/inkling/plain-reference-2026-12-13.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-headq-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L40S" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-50m}
# caps in minutes: the logits dump, one server's client (full set), the check arm's client
CAPS="4 11 5"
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
H2=("${H1[@]}" --sampled-row-p card)
HC=("${H0[@]}" --sampled-head-q check --sampled-row-p check)
card_served_want none "${PLAIN[@]}" > /dev/null
card_served_want head "${H0[@]}" > /dev/null
card_served_want head "${H1[@]}" > /dev/null
card_served_want head "${H2[@]}" > /dev/null
card_served_want head "${HC[@]}" > /dev/null

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  card_bucket_has "$BUCKET" "${IN#/out/}" config.json model.safetensors codes.sha256 tokenizer.json mtp/mtp.safetensors \
    tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of the card levers>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

q() { printf '%q ' "$@"; }
PRE=$(printf 'PLAIN_REF_GZ=%q\nPLAIN_REF_SHA=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nSPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nPLAIN=(%s)\nH0=(%s)\nH1=(%s)\nH2=(%s)\nHC=(%s)\nexport HF_HOME=/tmp/hf' \
  "$PLAIN_REF_GZ" "$PLAIN_REF_SHA" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$(q "${PLAIN[@]}")" "$(q "${H0[@]}")" "$(q "${H1[@]}")" "$(q "${H2[@]}")" "$(q "${HC[@]}")")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq inkrun oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
H=$(llvq serve --help 2>&1)
for o in --sampled-phases --sampled-head-q --sampled-row-p --spec-rows --device-pick --spec-rule; do
  echo "$H" | grep -q -- "$o" || { echo "STOP: this llvq has no $o (built before the card levers)" >&2; exit 1; }
done
grep -a -q 'sampled phases: ' "$(command -v llvq)" || { echo 'STOP: this llvq logs no sampled phases' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L40S' "$O/gpu-before.txt" || { echo 'STOP: not an L40S' >&2; exit 1; }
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
card_unpack "$PLAIN_REF_GZ" "$O/plain-reference.json" "$PLAIN_REF_SHA"
python3 - "$L" <<'PY'
import json, sys
d = sys.argv[1]
f = {"name": "inkling2-mini:headq", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json", "drafter": "head"}
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
# The first-token prompt's held-out ids (the template's), under the key inkrun reads.
p = next(x for x in json.load(open(f"{d}/spec-prompts.json"))["prompts"] if x["id"] == "mtbench-084")
json.dump({"first": p["ids"]}, open(f"{d}/first-tokens.json", "w"))
PY
cp "$L/inkling.json" "$O/inkling.json"
cp "$L/first-tokens.json" "$O/first-tokens.json"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_DUMP CAP_SERVE CAP_CHECK <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }

echo '== the exact distribution of the first sampled token: the prefill logits, inkrun in the server form =='
set +e
timeout "${CAP_DUMP}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
  --tokens "$L/first-tokens.json" --prompt-key first --n 1 --device cuda --require-layers "$LAYERS" --moe four \
  --glue fused --attn fused+scores --attn-q8 on --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" \
  --embed-tables "$L/tables" --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 \
  --attn-chunk 128 --logits-out "$O/first-logits.f32" --out "$O/inkrun-dump.json" > "$O/inkrun-dump.txt" 2>&1
r=$?
set -e
note "logits dump: inkrun exit $r, $(stat -c %s "$O/first-logits.f32" 2>/dev/null || echo 0) bytes"
[ "$r" = 0 ] || RC=$r

cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT SET: SET full (the set of inkling-sampling.sh), first (full and the
2,000-seed first-token set) or check (the sampled timed set's round 0 at both settings and the distribution set). A
request the server refuses is kept with its error. Every request at a temperature above zero is listed in order in
OUT's `sampled` field: the server logs its lines for each, in the same order."""
import json, sys, time, urllib.error, urllib.request
host, model, prompts, rounds, out, which = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5], sys.argv[6]
TEMPS = [(1.0, 1.0), (0.7, 0.9)]
SAMPLED_EDIT_MAX = 600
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
            x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy")
            print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
            if r == 0:
                two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                       {"role": "user", "content": "Say it again in fewer words."}]
                rec(chat(two, 200), 0, p, "greedy second turn")
for ti, (temp, top_p) in enumerate(TEMPS):
    for r in range(1 if which == "check" else rounds + 1):
        for pi, p in enumerate(prompts):
            n = SAMPLED_EDIT_MAX if p["kind"] == "edit" else p["max_new"]
            seed = 1000 * ti + 100 * r + pi
            x = rec(chat([{"role": "user", "content": p["text"]}], n, temp, top_p, seed), r, p, "sampled", temp, top_p, seed)
            print(f"T {temp} round {r} {p['id']}: {x['eval_count']} tokens in {(x['eval_duration'] or 0) / 1e9:.3f} s, {x['done_reason']} {x['error'] or ''}", flush=True)
if which != "check":
    p = held[0]
    first = next(x for x in res if x["what"] == "sampled" and x["temp"] == 1.0 and x["round"] == 0 and x["id"] == p["id"])
    two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
    rec(chat(two, 200, 1.0, 1.0, 7), 0, p, "sampled second turn", 1.0, 1.0, 7)
    q = next(x for x in prompts if x["kind"] == "reasoning")
    rec(chat([{"role": "user", "content": q["text"]}], q["max_new"], 1.0, 1.0, 8, stream=True), 0, q, "sampled stream", 1.0, 1.0, 8)
d = next(x for x in prompts if x["id"] == "mtbench-084")
for seed in range(300):
    rec(chat([{"role": "user", "content": d["text"]}], 5, 1.0, 1.0, seed), 0, d, "distribution", 1.0, 1.0, seed)
print("distribution set: 300 answers", flush=True)
if which != "check":
    # The repeat set: round 1's sampled requests at T 1.0 again, same seeds, at the end: a seed gives one answer.
    for pi, p in enumerate(prompts):
        n = SAMPLED_EDIT_MAX if p["kind"] == "edit" else p["max_new"]
        rec(chat([{"role": "user", "content": p["text"]}], n, 1.0, 1.0, 100 + pi), 1, p, "sampled repeat", 1.0, 1.0, 100 + pi)
if which == "first":
    for seed in range(2000):
        rec(chat([{"role": "user", "content": d["text"]}], 1, 1.0, 1.0, 10_000 + seed), 0, d, "first token", 1.0, 1.0, 10_000 + seed)
    print("first-token set: 2000 answers", flush=True)
json.dump({"answers": res, "sampled": sampled}, open(out, "w"), indent=1)
PY
# serve NAME SET CAP FLAG...: one server, its memory polled, its client run, its load line guarded, then stopped.
serve() {
  local name=$1 set=$2 cap=$3
  shift 3
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 90; then
    set +e
    timeout "${cap}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:headq "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" "$set" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    tail -2 "$O/client-$name.txt"
    note "server $name: client exit $r ($(date -u +%H:%M:%S))"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 90 s"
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
serve plain first "$CAP_SERVE" "${PLAIN[@]}"
serve h0 full "$CAP_SERVE" "${H0[@]}"
serve h1 full "$CAP_SERVE" "${H1[@]}"
serve h2 first "$CAP_SERVE" "${H2[@]}"
serve hc check "$CAP_CHECK" "${HC[@]}"
# Each lever's load line names it.
for x in 'h0 phases timed, head q on the host, rows p on the host' 'h1 phases timed, head q on the card, rows p on the host' \
  'h2 phases timed, head q on the card, rows p on the card' 'hc phases timed, head q on the check, rows p on the check'; do
  n=${x%% *}
  if grep -q -F "speculative sampling: ${x#* }" "$O/server-$n.log"; then note "server $n: its levers are named"; else
    note "server $n: NO line 'speculative sampling: ${x#* }'"; RC=1; fi
done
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
NAMES = ("plain", "h0", "h1", "h2", "hc")
SPEC = ("h0", "h1", "h2")
S = {n: load(f"serve-{n}.json") for n in NAMES}
A = {n: (S[n] or {}).get("answers", []) for n in NAMES}
def crit(df, z=3.090232):
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3
LINE = re.compile(r"llvq: (plain|speculative) sampling: (\d+) (?:picks|tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, (\d+) accepted, copies (\d+) of (\d+)),.*?mean ln p (-?[\d.]+|NaN|-?inf) over (\d+) tokens")
PH = re.compile(r"llvq: sampled phases: (\d+) passes, ms draft forward ([\d.-]+), draft q ([\d.-]+), rows read ([\d.-]+), accept ([\d.-]+), residual ([\d.-]+), rest ([\d.-]+)")
RW = re.compile(r"llvq: sampled rows: tests decided on the card (\d+) accepted (\d+) rejected, straddled (\d+), on the host (\d+)")
def read_log(n):
    p = os.path.join(o, f"server-{n}.log")
    return open(p, errors="replace").read().splitlines() if os.path.exists(p) else []
info, phases, rows = {}, {}, {}
gate = all(S[n] for n in NAMES)
for n in NAMES:
    if not S[n]:
        continue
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
print("== gate 1: greedy identity against plain (30 answers each)")
key = lambda x: (x["round"], x["id"], x["what"])
FIELDS = ("content", "thinking", "eval_count", "done_reason")
greedy = lambda n: {key(x): x for x in A[n] if x["what"].startswith("greedy")}
for n in SPEC:
    P, X = greedy("plain"), greedy(n)
    k = sum(1 for q in P if q in X and all(P[q][f] == X[q][f] for f in FIELDS))
    gate = gate and k == len(P) == 30
    print(f"   {n}: {k} of {len(P)} equal")
def two_sample(a, b):
    na, nb = sum(a.values()), sum(b.values())
    big = [k for k in set(a) | set(b) if a.get(k, 0) + b.get(k, 0) >= 10]
    rs = [(a.get(k, 0), b.get(k, 0)) for k in big]
    rest = (na - sum(r[0] for r in rs), nb - sum(r[1] for r in rs))
    if rest[0] + rest[1] > 0:
        rs.append(rest)
    if len(rs) < 2 or not na or not nb:
        return None
    x2 = sum((c - (ca + cb) * nn / (na + nb)) ** 2 / ((ca + cb) * nn / (na + nb)) for ca, cb in rs for c, nn in ((ca, na), (cb, nb)))
    return x2, len(rs) - 1
def cells(n, what):
    c = {}
    for x in A[n]:
        if x["what"] == what and not x["error"]:
            t = x["thinking"] + "\x00" + x["content"]
            c[t] = c.get(t, 0) + 1
    return c
print("== gate 2: the 5-token texts, two-sample chi-square at 1e-3, 300 against 300")
for n in SPEC + ("hc",):
    t = two_sample(cells("plain", "distribution"), cells(n, "distribution"))
    ok = t is not None and t[0] < crit(t[1])
    if n != "hc":
        gate = gate and ok
    print(f"   {n}: " + (f"chi2 {t[0]:.1f} on {t[1]} df against {crit(t[1]):.1f}: {'PASSES' if ok else 'FAILS'}" if t else "no test") + (" (reported)" if n == "hc" else ""))
print("== gate 3: mean ln p of the timed sampled answers, minus plain, within 3 SE (Welch)")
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
print("== gate 4: the first sampled token against the dump's exact distribution, 2,000 answers, chi-square at 1e-3")
def first_dist():
    raw = open(os.path.join(o, "first-logits.f32"), "rb").read()
    tok = json.load(open(tokpath))
    vocab = {i: t for t, i in tok["model"]["vocab"].items()}
    for a in tok.get("added_tokens", []):
        vocab[a["id"]] = a["content"]
    n = len(raw) // 4
    l = struct.unpack(f"<{n}f", raw[: 4 * n])
    l = l[: len(l)]
    m = max(x for x in l if x == x)
    w = [math.exp(x - m) if x > float("-inf") else 0.0 for x in l]
    s = sum(w)
    # The byte-level BPE decoding of one token (GPT-2's byte map), then the key the server's text gives.
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + k); k += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    def text(i):
        t = vocab.get(i, "")
        try:
            return bytes(dec[ch] for ch in t).decode("utf-8", "replace")
        except KeyError:
            return t
    p = {}
    for i, x in enumerate(w):
        if x > 0:
            kk = "".join(text(i).split())
            p[kk] = p.get(kk, 0.0) + x / s
    return p
try:
    exact = first_dist()
except Exception as e:
    print(f"   the dump is not read: {e}"); exact = None; gate = False
if exact:
    for n in ("plain", "h2"):
        got = {}
        for x in A[n]:
            if x["what"] == "first token" and not x["error"]:
                kk = "".join((x["thinking"] + x["content"]).split())
                got[kk] = got.get(kk, 0) + 1
        N = sum(got.values())
        big = sorted((k for k in exact if exact[k] * N >= 5), key=lambda k: -exact[k])
        e = [exact[k] * N for k in big] + [(1 - sum(exact[k] for k in big)) * N]
        c = [got.get(k, 0) for k in big] + [N - sum(got.get(k, 0) for k in big)]
        x2 = sum((a - b) ** 2 / b for a, b in zip(c, e) if b > 0)
        df = sum(1 for b in e if b > 0) - 1
        ok = N == 2000 and df >= 1 and x2 < crit(df)
        gate = gate and ok
        unknown = sum(v for k, v in got.items() if k not in exact)
        pe = sorted({x["prompt_eval_count"] for x in A[n] if x["what"] == "first token"} - {None})
        print(f"   {n}: chi2 {x2:.1f} on {df} df against {crit(df):.1f}, {N} answers, {unknown} with a text no token gives, prompt tokens {pe} against the dump's {len(json.load(open(os.path.join(o, 'first-tokens.json')))['first'])}: {'PASSES' if ok else 'FAILS'}")
    # The power on the dump's own distribution, by simulation: the top cell's mass moved to the second.
    big = sorted(exact, key=lambda k: -exact[k])
    rng = random.Random(11)
    for tv in (0.03, 0.05):
        p0 = [exact[k] for k in big]
        q = p0[:]
        if len(q) > 1:
            d = min(tv, q[0]); q[0] -= d; q[1] += d
        hits = 0
        for _ in range(200):
            cnt = [0] * len(q)
            for _ in range(2000):
                u, acc = rng.random(), 0.0
                for j, v in enumerate(q):
                    acc += v
                    if u < acc:
                        cnt[j] += 1; break
            cells_ = [j for j, v in enumerate(p0) if v * 2000 >= 5]
            e = [p0[j] * 2000 for j in cells_] + [(1 - sum(p0[j] for j in cells_)) * 2000]
            c = [cnt[j] for j in cells_] + [2000 - sum(cnt[j] for j in cells_)]
            x2 = sum((a - b) ** 2 / b for a, b in zip(c, e) if b > 0)
            hits += x2 > crit(sum(1 for b in e if b > 0) - 1)
        print(f"   power on the dump (computed, 200 trials): {hits / 200:.2f} against a total variation of {tv} on the top cell")
print("== gate 5: the check arm")
hc_err = [x for x in A["hc"] if x["error"]]
hc_rows = [rows[k] for k in rows if k[0] == "hc"]
dec = sum(int(r[0]) + int(r[1]) for r in hc_rows)
refusals = [l for l in read_log("hc") if "check" in l and ("refused" in l or "is not" in l or "decided" in l)]
ok = bool(S["hc"]) and not hc_err and not refusals and dec >= 100
gate = gate and ok
print(f"   {len(hc_err)} refused requests, {len(refusals)} check lines in the log, {dec} tests decided on the card: {'PASSES' if ok else 'FAILS'}")
for x in hc_err[:5]:
    print(f"   refused: {x['error'][:300]}")
print("== gate 6: a seed gives one answer (the fixed cost table of the sampled rule)")
import hashlib
def text_of(x):
    return x["thinking"] + "\x00" + x["content"]
def keyed(n, whats):
    return {(x["round"], x["id"], x["what"], x.get("temp"), x.get("top_p"), x.get("seed")): x for x in A[n] if x["what"] in whats and not x["error"]}
SAMP = ("sampled", "distribution", "sampled second turn", "sampled stream")
for n in ("plain",) + SPEC:
    first = keyed(n, ("sampled",))
    rep = [x for x in A[n] if x["what"] == "sampled repeat" and not x["error"]]
    same = sum(1 for x in rep if (k := (1, x["id"], "sampled", 1.0, 1.0, x["seed"])) in first and text_of(first[k]) == text_of(x) and first[k]["eval_count"] == x["eval_count"])
    ok = len(rep) == 7 and same == 7
    gate = gate and ok
    print(f"   {n}: the same request twice on one server, {same} of {len(rep)} equal: {'PASSES' if ok else 'FAILS'}")
# Across server starts: h1, h2 and hc draw the head's q on the card, and h2's and hc's rows decide as the host does,
# so every shared sampled request gives the same answer on the three starts.
for a, b in (("h1", "h2"), ("h1", "hc"), ("h2", "hc")):
    P, X = keyed(a, SAMP), keyed(b, SAMP)
    shared = [k for k in P if k in X]
    same = sum(1 for k in shared if text_of(P[k]) == text_of(X[k]) and P[k]["eval_count"] == X[k]["eval_count"])
    ok = bool(shared) and same == len(shared)
    gate = gate and ok
    print(f"   {a} and {b}, two server starts: {same} of {len(shared)} shared sampled answers equal: {'PASSES' if ok else 'FAILS'}")
# The plain server against the sampling job's (6b1e8e17), answer for answer: a stable reference across jobs.
ref = load("plain-reference.json")
if ref:
    R = {tuple(r[:6]): (r[6], r[7]) for r in ref["answers"]}
    mine = {(x["round"], x["id"], x["what"], x.get("temp"), x.get("top_p"), x.get("seed")): x for x in A["plain"] if not x["error"]}
    shared = [k for k in R if k in mine]
    same = sum(1 for k in shared if hashlib.sha256(text_of(mine[k]).encode()).hexdigest()[:16] == R[k][0] and mine[k]["eval_count"] == R[k][1])
    ok = len(shared) == len(R) == 388 and same == 388
    gate = gate and ok
    print(f"   plain against the sampling job's plain server: {same} of {len(shared)} shared answers equal ({len(R)} in the reference): {'PASSES' if ok else 'FAILS'}")
else:
    print("   the plain reference is not read"); gate = False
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
        for a, b in (("h0", "plain"), ("h1", "h0"), ("h2", "h1"), ("h2", "h0")):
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
print("== tokens a pass and the rows' tests (measured, server log)")
for n in SPEC + ("hc",):
    for temp in (1.0, 0.7):
        g = [(info[(n, i)], rows[(n, i)]) for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and (n, i) in info]
        passes = sum(int(a[2]) for a, _ in g)
        if passes:
            tok = sum(int(a[1]) for a, _ in g) - len(g)
            r = [sum(int(b[j]) for _, b in g) for j in range(4)]
            tests = sum(r)
            print(f"   {n} T {temp}: {tok / passes:.3f} tokens a pass; tests on the card {r[0]} accepted {r[1]} rejected, straddled {r[2]}, on the host {r[3]} (card share {(r[0] + r[1]) / tests if tests else 0:.3f})")
peaks = {}
for n in NAMES:
    pth = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(pth) if l.strip().isdigit()] if os.path.exists(pth) else []
    peaks[n] = max(v) / 1024 if v else 0.0
    print(f"   peak memory, {n}: {peaks[n]:.2f} GiB")
for lever, a, b in (("head q on the card", "h1", "h0"), ("rows p on the card", "h2", "h1")):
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
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-headq-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
