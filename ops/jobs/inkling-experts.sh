#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: each routed expert decoded once for the slots naming it (`--experts-lead on`,
# `Levers::experts_lead`, kernels/moe_lead.cu), against today's kernels, on one L4
# (proofs/preregistration-inkling-experts-2026-12-14.md, design in docs/plan-noyau-experts-2026-12-14.md). Built from
# ops/jobs/TEMPLATE-inkling-serve.sh and lib-card.sh, on the model of ops/jobs/inkling-attn-mma.sh.
#   Headline: four `llvq serve --local` runs, one after the other, every option named: p0 (plain, today's kernels),
#   p1 (plain, --experts-lead on), s0 (the served speculative form, today's kernels), s1 (the same, --experts-lead on).
#   Each asked the six held-out prompts (200 new tokens, round 0 then 2 timed rounds, a second turn after each round 0
#   answer: 24 answers) and the TypeScript edit capped at 600 new tokens (round 0 then 2 rounds), at temperature 0 on
#   /api/chat. Two timed rounds give a range, not a median. Identity: p1 against p0, s0 against p0, s1 against p1, 24
#   of 24 each and the edits equal; each load line against its flags (card_served_guard, and the lead line by name);
#   the card's memory polled every 250 ms.
#   Diagnostics: inkrun in the served form under each kernel form: 64 logits steps (their sha256 must be equal), then
#   `--rows-ab` (wide rows 1, 2, 4, 8 at context 500, `--kernel-times on`).
# FLAVOR=l4x1. Duration, estimated from the L4 plain step (24.64 ms, job 6b1f1d9483f78225c4a36194) and the clock
# of inkling-pass-2026-12-13: inputs 3 min, oracle 0.5, two plain servers 2 x 5.5, two speculative servers 2 x 3.5,
# logits 2 x 1.5, rows-ab 2 x 4: about 34 minutes, 28 to 45; $0.45 at 0.80 $/h. Timeout 60 min (at most $0.80).
#
#   DRY_RUN=1 bash ops/jobs/inkling-experts.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-experts.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-experts-2026-12-14.md)
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=2
EDIT_CAP=600              # new tokens of the edit prompt (2,400 uncapped)
NGREEDY=24                # greedy answers a server: 6 prompts x 3 rounds and 6 second turns
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-experts-$FLAVOR-2026-12-14
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names one L4" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-60m}
CAP_SERVE=9               # minutes of one server's client (a plain server on the L4: about 4)
CAP_ROWS=6                # minutes of one inkrun --rows-ab
CAP_LOGITS=4              # minutes of one inkrun logits run
NLOGITS=64
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named. The plain servers take no option of the loop: llvq serve refuses them with
# --speculative off. --experts-lead is named on every server; it serves the plain loop too.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full)
SERVED=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full)
P0=("${PLAIN[@]}" --experts-lead off)
P1=("${PLAIN[@]}" --experts-lead on)
S0=("${SERVED[@]}" --experts-lead off)
S1=("${SERVED[@]}" --experts-lead on)
for a in P0 P1; do eval "card_served_want none \"\${$a[@]}\"" > /dev/null; done
for a in S0 S1; do eval "card_served_want head \"\${$a[@]}\"" > /dev/null; done
# inkrun in the served form (card_inkrun_served refuses a timing line without it), the arm's kernels after it.
INK=(--device cuda --require-layers 24 --moe four --glue fused --attn fused+scores --attn-q8 on --head int4
  --embed-tables TABLES --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128)
ROWS=(--prompt-key ids --rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500 --reps 3 --kernel-times on)
card_inkrun_served "${INK[@]}" "${ROWS[@]}"
# The lead line each server prints when the lever is on, and only then (llvq-runtime/src/inkling.rs `load_model`);
# inkrun's options line ends `experts lead` or `experts per slot` (llvq-llm/src/inkling/options.rs `experts_label`).
LEAD_LINE='experts: lead (--experts-lead on)'
grep -q -F -- "$LEAD_LINE" llvq-runtime/src/inkling.rs || { echo "refused: the lead load line is not in llvq-runtime/src/inkling.rs" >&2; exit 1; }
grep -q -F -- '"per slot"' llvq-llm/src/inkling/options.rs || { echo "refused: the experts label is not in options.rs" >&2; exit 1; }

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  # Here-strings, not pipes into grep -q: under pipefail an early exit of grep fails the writer.
  for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors windows/w0.json; do
    grep -q "/$f\$" <<< "$LS" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  SIZES=$(awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' <<< "$LS")
  grep -qx "$TEXTONLY_BYTES" <<< "$SIZES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this branch>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'EDIT_CAP=%q\nNGREEDY=%q\nCAP_ROWS=%q\nCAP_LOGITS=%q\nNLOGITS=%q\nTOKENS_SHA=%q\nW0_SHA=%q\nINK=(%s)\nROWS=(%s)\nP0=(%s)\nP1=(%s)\nS0=(%s)\nS1=(%s)\nLEAD_LINE=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAP_SERVE=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$EDIT_CAP" "$NGREEDY" "$CAP_ROWS" "$CAP_LOGITS" "$NLOGITS" "$TOKENS_SHA" "$W0_SHA" "$(printf '%q ' "${INK[@]}")" "$(printf '%q ' "${ROWS[@]}")" "$(printf '%q ' "${P0[@]}")" "$(printf '%q ' "${P1[@]}")" "$(printf '%q ' "${S0[@]}")" "$(printf '%q ' "${S1[@]}")" "$LEAD_LINE" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAP_SERVE" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
# Every preflight reads a captured value: no pipe into grep -q under pipefail, no grep on a binary.
ENVV=$(env)
if grep -q '^LLVQ_' <<< "$ENVV"; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq oracle curl inkrun; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
H=$(llvq serve --help 2>&1 || true)
case $H in *--experts-lead*) ;; *) echo "STOP: this llvq has no --experts-lead" >&2; exit 1 ;; esac
# inkrun prints its usage on any bare word and exits non-zero: captured first, then read.
U=$(inkrun usage 2>&1 || true)
case $U in *--experts-lead*) ;; *) echo 'STOP: this inkrun has no --experts-lead' >&2; printf '%.400s\n' "$U" >&2; exit 1 ;; esac
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[ "$GPU" = 'NVIDIA L4' ] || { echo "STOP: the card is '$GPU', not exactly 'NVIDIA L4'" >&2; exit 1; }
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers" "$L/tables"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/tokens.json" "$IN/codes.sha256" "$IN/tokenizer.json" "$L/"
cp "$IN/windows/w0.json" "$L/w0.json"
test "$(card_sha "$L/tokens.json")" = "$TOKENS_SHA"
test "$(card_sha "$L/w0.json")" = "$W0_SHA"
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
card_unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
python3 - "$L" <<'PY'
import json, sys
d = sys.argv[1]
f = {"name": "inkling2-mini:job", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json", "drafter": "head"}
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
PY
cp "$L/inkling.json" "$O/inkling.json"
RC=0
note() { echo "$*" | tee -a "$O/summary.txt"; }
cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT SETS EDIT_CAP: the sets named in SETS (comma-separated) on /api/chat, in
this order. greedy: the six held-out prompts at temperature 0, round 0 then ROUNDS rounds, a second turn after each
round 0 answer (24 answers at 2 rounds); edit: the edit prompt at temperature 0, at most EDIT_CAP new tokens, round 0
then ROUNDS rounds; sampled:
the seven prompts at T 1.0 top_p 1.0, the edit capped at 600, a seed a request; distribution: one chat prompt, 5
tokens, T 1.0, seeds 0 to 299. Every request at a temperature above zero is listed in order in OUT's `sampled` field:
the server logs one line for each, in the same order."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out, sets = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5], sys.argv[6].split(",")
edit_cap = int(sys.argv[7])
def chat(messages, n, temp=0.0, top_p=None, seed=None):
    opts = {"temperature": temp, "num_predict": n}
    if top_p is not None:
        opts["top_p"] = top_p
    if seed is not None:
        opts["seed"] = seed
    body = {"model": model, "messages": messages, "think": True, "stream": False, "keep_alive": -1, "options": opts}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        a = json.load(r)
    a["wall_s"] = time.time() - t0
    return a
res, sampled = [], []
def rec(a, r, p, what, temp=0.0, seed=None):
    m = a.get("message") or {}
    res.append({"round": r, "id": p["id"], "kind": p["kind"], "what": what, "temp": temp, "seed": seed,
                "content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
                "eval_duration": a.get("eval_duration"), "done_reason": a.get("done_reason"), "wall_s": a["wall_s"]})
    if temp > 0:
        sampled.append(len(res) - 1)
    return res[-1]
held = [p for p in prompts if p["kind"] != "edit"]
edit = [p for p in prompts if p["kind"] == "edit"]
assert len(held) == 6 and len(edit) == 1, [(p["id"], p["kind"]) for p in prompts]
if "greedy" in sets:
    for r in range(rounds + 1):
        for p in held:
            x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy")
            print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
            if r == 0:
                two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                       {"role": "user", "content": "Say it again in fewer words."}]
                rec(chat(two, 200), 0, p, "greedy second turn")
if "edit" in sets:
    for r in range(rounds + 1):
        x = rec(chat([{"role": "user", "content": edit[0]["text"]}], min(edit[0]["max_new"], edit_cap)), r, edit[0], "timed edit")
        print(f"edit round {r}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
if "sampled" in sets:
    for r in range(rounds + 1):
        for pi, p in enumerate(prompts):
            n = 600 if p["kind"] == "edit" else p["max_new"]
            x = rec(chat([{"role": "user", "content": p["text"]}], n, 1.0, 1.0, 100 * r + pi), r, p, "sampled", 1.0, 100 * r + pi)
            print(f"T 1.0 round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
if "distribution" in sets:
    d = next(x for x in prompts if x["id"] == "mtbench-084")
    for seed in range(300):
        rec(chat([{"role": "user", "content": d["text"]}], 5, 1.0, 1.0, seed), 0, d, "distribution", 1.0, seed)
    print("distribution set: 300 answers", flush=True)
json.dump({"answers": res, "sampled": sampled}, open(out, "w"), indent=1)
PY
# serve NAME DRAFTER SETS LEAD FLAG...: one server, its memory polled, its client run on SETS, its load line guarded
# (LEAD: whether the lead line must be there), then stopped.
serve() {
  local name=$1 drafter=$2 sets=$3 lead=$4
  shift 4
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 90; then
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" "$sets" "$EDIT_CAP" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    note "server $name: client exit $r"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 90 s"
    RC=1
  fi
  card_server_stop
  card_served_guard "$O/server-$name.log" "$drafter" "$@" > "$O/guard-$name.txt" 2>&1 || RC=1
  if grep -q -F -- "$LEAD_LINE" "$O/server-$name.log"; then has=on; else has=off; fi
  if [ "$has" = "$lead" ]; then echo "lead line $has as asked" >> "$O/guard-$name.txt"
  else echo "lead guard FAILS: line $has, asked $lead" >> "$O/guard-$name.txt"; RC=1; fi
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve p0 none greedy,edit off "${P0[@]}"
serve p1 none greedy,edit on "${P1[@]}"
serve s0 head greedy,edit off "${S0[@]}"
serve s1 head greedy,edit on "${S1[@]}"
for pair in p0:p1 p0:s0 p1:s1; do
  a=${pair%:*} b=${pair#*:}
  card_identity_gate "$O/serve-$a.json" "$O/serve-$b.json" "$NGREEDY" > "$O/identity-$a-$b.txt" 2>&1 || { RC=1; echo "$a-$b" >> "$O/identity-failed.txt"; }
  note "$b against $a: $(cat "$O/identity-$a-$b.txt")"
done
date -u | tee -a "$O/clock.txt"
# ---------------------------------------------------------------- diagnostics: inkrun in the served form, a form a time
ink() {
  local name=$1 cap=$2; shift 2
  local args=("${INK[@]}")
  args=("${args[@]/TABLES/$L/tables}")
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --head-table "$L/tables/unembed.q4g64.llvqraw" "${args[@]}" "$@" --out "$O/inkrun-$name.json" > "$O/inkrun-$name.txt" 2>&1
  local r=$?
  set -e
  note "inkrun $name: exit $r ($(date -u +%H:%M:%S))"
  [ "$r" = 0 ] || RC=$r
}
for q in off on; do
  ink "logits-$q" "$CAP_LOGITS" --tokens "$L/tokens.json" --n "$NLOGITS" --experts-lead "$q" --logits-out "$L/logits-$q.f32"
  sha256sum "$L/logits-$q.f32" | cut -c1-64 > "$O/logits-$q.sha256" || true
  ink "rows-$q" "$CAP_ROWS" --tokens "$L/w0.json" "${ROWS[@]}" --experts-lead "$q"
done
if [ -s "$O/logits-off.sha256" ] && cmp -s "$O/logits-off.sha256" "$O/logits-on.sha256"; then
  note "inkrun logits: the two kernel forms give sha256 $(cut -c1-16 "$O/logits-off.sha256") over $NLOGITS steps"
else
  note "inkrun logits: the two kernel forms DIFFER or are missing"; RC=1
fi
for f in logits-on rows-on; do
  grep -q -F 'experts lead' "$O/inkrun-$f.txt" || { note "inkrun $f: the options line does not end experts lead"; RC=1; }
done
for f in logits-off rows-off; do
  grep -q -F 'experts per slot' "$O/inkrun-$f.txt" || { note "inkrun $f: the options line does not end experts per slot"; RC=1; }
done
grep -F 'NVRTC moe lead unit' "$O/inkrun-rows-on.txt" > "$O/lead-unit.txt" || { note "inkrun rows-on: the lead unit never compiled"; RC=1; }
note "$(cat "$O/lead-unit.txt")"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
# The readings, by the rules of the prereg.
python3 - "$O" <<'PY' > "$O/readings.txt" 2>&1 || true
import json, os, sys
o = sys.argv[1]
mean = lambda v: sum(v) / len(v)
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
ARMS = ("p0", "p1", "s0", "s1")
RNDS = (1, 2)
S = {n: (load(f"serve-{n}.json") or {}).get("answers", []) for n in ARMS}
bad = set()
p = os.path.join(o, "identity-failed.txt")
if os.path.exists(p):
    bad |= {x for pair in open(p).read().split() for x in pair.split("-")}
for n in ARMS:
    g = os.path.join(o, f"guard-{n}.txt")
    t = open(g).read() if os.path.exists(g) else ""
    if "passes" not in t or "FAILS" in t:
        bad.add(n)
def edits(n):
    return {x["round"]: (x["content"], x["thinking"], x["eval_count"], x["done_reason"]) for x in S[n] if x["what"] == "timed edit"}
edit_same = {f"{a}-{b}": (len(edits(a)) == len(RNDS) + 1 and edits(a) == edits(b)) for a, b in (("p0", "p1"), ("p0", "s0"), ("p1", "s1"))}
def peak(n):
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    return max(v) / 1024 if v else 0.0
kinds = ("reasoning", "code", "chat", "edit")
def rate(n, ks, r):
    xs = [x for x in S[n] if x["round"] == r and x["kind"] in ks and x["what"] == ("timed edit" if ks == ("edit",) else "greedy")]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
R = {(n, k): [rate(n, (k,), r) for r in RNDS] for n in ARMS for k in kinds if S[n]}
step = {n: [rate(n, ("reasoning", "code", "chat"), r) for r in RNDS] for n in ARMS if S[n]}
print("== headline (measured): eval_count / eval_duration summed over a kind's prompts, a round; rounds 1 and 2, then their mean")
for k in kinds:
    print(f"   {k:9s} " + "  ".join(f"{n} {v[0]:.2f} {v[1]:.2f} (mean {mean(v):.2f})" if (v := R.get((n, k))) else f"{n} -" for n in ARMS))
def ratio(x, y):
    if not x or not y or 0.0 in y:
        return None
    return [a / b for a, b in zip(x, y)]
fmt = lambda q: ("x" + " x".join(f"{v:.3f}" for v in q) + f" (mean x{mean(q):.3f})") if q else "-"
for n in ARMS:
    print(f"   memory used at the peak, server {n}: {peak(n):.2f} GiB (nvidia-smi, 250 ms)")
ps = ratio(step.get("p1"), step.get("p0"))
print(f"== plain step, p1 over p0 (the three greedy kinds pooled, round by round): {fmt(ps)}")
qs = {(new, k): ratio(R.get((new, k)), R.get((old, k))) for new, old in (("p1", "p0"), ("s1", "s0")) for k in kinds}
for new, old in (("p1", "p0"), ("s1", "s0")):
    print(f"   {new} over {old}: " + ", ".join(f"{k} {fmt(qs[(new, k)])}" for k in kinds))
L = os.path.join(o, "logits-off.sha256"), os.path.join(o, "logits-on.sha256")
logits_same = all(os.path.exists(x) for x in L) and open(L[0]).read() == open(L[1]).read() and open(L[0]).read().strip() != ""
# The rows passes: each round's median of the arm, the two processes paired round by round, off over on.
def arms(q):
    W = load(f"inkrun-rows-{q}.json") or {}
    c = (W.get("contexts") or [{}])[0]
    return {a["arm"]: a.get("round_medians_seconds") or [] for a in c.get("arms", [])}, c.get("census", {})
(off, coff), (on, con) = arms("off"), arms("on")
print("== rows passes, inkrun --rows-ab at context 500 (measured), a pass's round medians, off over on round by round")
rows_q = {}
for a in ("dseq", "w1", "w2", "w4", "w8"):
    x, y = off.get(a), on.get(a)
    q = [u / v for u, v in zip(x, y)] if x and y and len(x) == len(y) and 0.0 not in y else None
    rows_q[a] = q
    print(f"   {a}: off {[round(1e3 * v, 2) for v in x or []]} ms, on {[round(1e3 * v, 2) for v in y or []]} ms, {fmt(q)}")
print("== keep rule: plain step x1.03 or more in both rounds, OR w4 x1.08 or more in every round; no kind of p1/p0 nor")
print("   s1/s0 under x0.99 in the mean of its rounds; p1 = p0, s0 = p0, s1 = p1, 24 of 24 each and the edits equal,")
print("   every guard passed; the inkrun logits of the two forms equal")
gain = (ps is not None and min(ps) >= 1.03) or (rows_q.get("w4") is not None and min(rows_q["w4"]) >= 1.08)
floor = all(q is not None and mean(q) >= 0.99 for q in qs.values())
keep = gain and floor and not bad and all(edit_same.values()) and logits_same
print(f"   experts lead: {'KEEP' if keep else 'DROP'} (gain {gain}, kinds {floor}, failed arms: {sorted(bad) or 'none'}, edits equal: {edit_same}, logits equal: {logits_same})")
print("== census, inkrun --rows-ab --kernel-times on: the experts' launches, us a launch (measured, one drained pass)")
for a in ("dseq", "w1", "w2", "w4", "w8"):
    for q, c in (("off", coff), ("on", con)):
        ks = (c.get(a) or {}).get("kernels", [])
        ex = [k for k in ks if k["kernel"].startswith(("moe_tetra", "moe_slots", "moe_lead", "moe_union"))]
        print(f"   {a} {q}: " + ", ".join(f"{k['kernel']} {1e6 * k['seconds'] / max(k['launches'], 1):.1f} x{k['launches']}" for k in ex))
PY
note "$(cat "$O/readings.txt")"
date -u | tee -a "$O/clock.txt"
ls -la "$O"
exit $RC
JOB

N=$(card_job_size "$PRE" "$BODY")
JOBSCRIPT="set -euo pipefail
$PRE
$(card_job_lib)
$BODY"
printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses, $N bytes; nothing launched" >&2
if [ "$DRY" = 1 ]; then
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  for b in llvq inkrun; do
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
  --name "inkling-experts-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
