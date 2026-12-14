#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: the int8 attention four weight rows a warp (`--attn-quad on`, `Levers::attn_quad`,
# kernels/ink_attn_quad.cu), against today's kernels, on one L4 (proofs/preregistration-inkling-attn-mma-2026-12-13.md,
# design in docs/plan-noyau-attention-2026-12-13.md). Built from ops/jobs/TEMPLATE-inkling-serve.sh.
#   Headline: four `llvq serve --local` runs, one after the other, every option named: p0 (plain, today's kernels),
#   p1 (plain, --attn-quad on), s0 (the served speculative form, today's kernels), s1 (the same, --attn-quad on). Each
#   asked the six held-out prompts (200 new tokens, round 0 then 3 timed rounds, a second turn after each round 0
#   answer: 30 answers) and the TypeScript edit uncapped (2,400 new tokens, round 0 then 3 rounds), at temperature 0 on
#   /api/chat. Identity: p1 against p0, s0 against p0, s1 against p1, 30 of 30 each (card_identity_gate); each load
#   line against its flags (card_served_guard, and the quad line by name); the card's memory polled every 250 ms.
#   Diagnostics: inkrun in the served form under each kernel form: 64 logits steps (their sha256 must be equal), then
#   `--rows-ab` (wide rows 1, 2, 4, 8 at context 500, `--kernel-times on`).
# FLAVOR=l4x1. Duration, estimated from the L4 plain step (24.64 ms, job 6b1f1d9483f78225c4a36194) and the clock
# of inkling-pass-2026-12-13: inputs 3 min, oracle 0.5, two plain servers 2 x 8, two speculative servers 2 x 4.5,
# logits 2 x 1.5, rows-ab 2 x 3: about 38 minutes, 30 to 48; $0.51 at 0.80 $/h. Timeout 60 min (at most $0.80).
#
#   DRY_RUN=1 bash ops/jobs/inkling-attn-mma.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-attn-mma.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-attn-mma-2026-12-13.md)
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=3
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-attn-mma-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names one L4" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-60m}
CAP_SERVE=12              # minutes of one server's client (a plain server on the L4: about 7.5)
CAP_ROWS=5                # minutes of one inkrun --rows-ab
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
# --speculative off. --attn-quad is named on every server.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full)
SERVED=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full)
P0=("${PLAIN[@]}" --attn-quad off)
P1=("${PLAIN[@]}" --attn-quad on)
S0=("${SERVED[@]}" --attn-quad off)
S1=("${SERVED[@]}" --attn-quad on)
for a in P0 P1; do eval "card_served_want none \"\${$a[@]}\"" > /dev/null; done
for a in S0 S1; do eval "card_served_want head \"\${$a[@]}\"" > /dev/null; done
# inkrun in the served form (card_inkrun_served refuses a timing line without it), the arm's kernels after it.
INK=(--device cuda --require-layers 24 --moe four --glue fused --attn fused+scores --attn-q8 on --head int4
  --embed-tables TABLES --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128)
ROWS=(--prompt-key ids --rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500 --reps 3 --kernel-times on)
card_inkrun_served "${INK[@]}" "${ROWS[@]}"
# The quad line each server and inkrun print when the lever is on, and only then (llvq-runtime/src/inkling.rs
# `load_model`, llvq-llm/src/inkling/options.rs `quad_label`).
QUAD_LINE='attention kernels: four weight rows a warp (--attn-quad on)'
grep -q -F -- "$QUAD_LINE" llvq-runtime/src/inkling.rs || { echo "refused: the quad load line is not in llvq-runtime/src/inkling.rs" >&2; exit 1; }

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

PRE=$(printf 'CAP_ROWS=%q\nCAP_LOGITS=%q\nNLOGITS=%q\nTOKENS_SHA=%q\nW0_SHA=%q\nINK=(%s)\nROWS=(%s)\nP0=(%s)\nP1=(%s)\nS0=(%s)\nS1=(%s)\nQUAD_LINE=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAP_SERVE=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$CAP_ROWS" "$CAP_LOGITS" "$NLOGITS" "$TOKENS_SHA" "$W0_SHA" "$(printf '%q ' "${INK[@]}")" "$(printf '%q ' "${ROWS[@]}")" "$(printf '%q ' "${P0[@]}")" "$(printf '%q ' "${P1[@]}")" "$(printf '%q ' "${S0[@]}")" "$(printf '%q ' "${S1[@]}")" "$QUAD_LINE" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAP_SERVE" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq oracle curl inkrun; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
llvq serve --help 2>&1 | grep -q -- --attn-quad || { echo "STOP: this llvq has no --attn-quad" >&2; exit 1; }
# inkrun prints its usage on any bare word and exits non-zero: captured first, then read.
U=$(inkrun usage 2>&1 || true)
echo "$U" | grep -q -- '--attn-quad' || { echo 'STOP: this inkrun has no --attn-quad' >&2; echo "$U" | head -c 400 >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q '^NVIDIA L4,' "$O/gpu-before.txt" || { echo 'STOP: not an L4' >&2; exit 1; }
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
"""client.py HOST MODEL PROMPTS ROUNDS OUT SETS: the sets named in SETS (comma-separated) on /api/chat, in this order.
greedy: the six held-out prompts at temperature 0, round 0 then ROUNDS rounds, a second turn after each round 0
answer (30 answers); edit: the edit prompt at temperature 0, its 2,400 tokens, round 0 then ROUNDS rounds; sampled:
the seven prompts at T 1.0 top_p 1.0, the edit capped at 600, a seed a request; distribution: one chat prompt, 5
tokens, T 1.0, seeds 0 to 299. Every request at a temperature above zero is listed in order in OUT's `sampled` field:
the server logs one line for each, in the same order."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out, sets = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5], sys.argv[6].split(",")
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
        x = rec(chat([{"role": "user", "content": edit[0]["text"]}], edit[0]["max_new"]), r, edit[0], "timed edit")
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
# serve NAME DRAFTER SETS QUAD FLAG...: one server, its memory polled, its client run on SETS, its load line guarded
# (QUAD: whether the quad line must be there), then stopped.
serve() {
  local name=$1 drafter=$2 sets=$3 quad=$4
  shift 4
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 90; then
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" "$sets" > "$O/client-$name.txt" 2>&1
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
  if grep -q -F -- "$QUAD_LINE" "$O/server-$name.log"; then has=on; else has=off; fi
  if [ "$has" = "$quad" ]; then echo "quad line $has as asked" >> "$O/guard-$name.txt"
  else echo "quad guard FAILS: line $has, asked $quad" >> "$O/guard-$name.txt"; RC=1; fi
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve p0 none greedy,edit off "${P0[@]}"
serve p1 none greedy,edit on "${P1[@]}"
serve s0 head greedy,edit off "${S0[@]}"
serve s1 head greedy,edit on "${S1[@]}"
for pair in p0:p1 p0:s0 p1:s1; do
  a=${pair%:*} b=${pair#*:}
  card_identity_gate "$O/serve-$a.json" "$O/serve-$b.json" 30 > "$O/identity-$a-$b.txt" 2>&1 || { RC=1; echo "$a-$b" >> "$O/identity-failed.txt"; }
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
  ink "logits-$q" "$CAP_LOGITS" --tokens "$L/tokens.json" --n "$NLOGITS" --attn-quad "$q" --logits-out "$L/logits-$q.f32"
  sha256sum "$L/logits-$q.f32" | cut -c1-64 > "$O/logits-$q.sha256" || true
  ink "rows-$q" "$CAP_ROWS" --tokens "$L/w0.json" "${ROWS[@]}" --attn-quad "$q"
done
if [ -s "$O/logits-off.sha256" ] && cmp -s "$O/logits-off.sha256" "$O/logits-on.sha256"; then
  note "inkrun logits: the two kernel forms give sha256 $(cut -c1-16 "$O/logits-off.sha256") over $NLOGITS steps"
else
  note "inkrun logits: the two kernel forms DIFFER or are missing"; RC=1
fi
grep -q -F 'attention kernels four rows a warp' "$O/inkrun-rows-on.txt" || { note "inkrun rows-on: the quad line is missing"; RC=1; }
if grep -q -F 'attention kernels four rows a warp' "$O/inkrun-rows-off.txt"; then note "inkrun rows-off: the quad line is there"; RC=1; fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
# The readings, by the rules of the prereg.
python3 - "$O" <<'PY' > "$O/readings.txt" 2>&1 || true
import json, os, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
ARMS = ("p0", "p1", "s0", "s1")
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
def peak(n):
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    return max(v) / 1024 if v else 0.0
kinds = ("reasoning", "code", "chat", "edit")
def rate(n, ks, r):
    xs = [x for x in S[n] if x["round"] == r and x["kind"] in ks and x["what"] == ("timed edit" if ks == ("edit",) else "greedy")]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
R = {(n, k): [rate(n, (k,), r) for r in (1, 2, 3)] for n in ARMS for k in kinds if S[n]}
step = {n: [rate(n, ("reasoning", "code", "chat"), r) for r in (1, 2, 3)] for n in ARMS if S[n]}
print("== headline (measured): eval_count / eval_duration summed over a kind's prompts, a round; median of rounds 1 to 3 [range]")
for k in kinds:
    print(f"   {k:9s} " + "  ".join(f"{n} {med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]" if (v := R.get((n, k))) else f"{n} -" for n in ARMS))
def ratio(x, y):
    if not x or not y or 0.0 in y:
        return None
    q = [a / b for a, b in zip(x, y)]
    return med(q), min(q), max(q)
fmt = lambda q: f"x{q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]" if q else "-"
for n in ARMS:
    print(f"   memory used at the peak, server {n}: {peak(n):.2f} GiB (nvidia-smi, 250 ms)")
ps = ratio(step.get("p1"), step.get("p0"))
print(f"== plain step, p1 over p0 (the three greedy kinds pooled, round by round): {fmt(ps)}")
qs = {(new, k): ratio(R.get((new, k)), R.get((old, k))) for new, old in (("p1", "p0"), ("s1", "s0")) for k in kinds}
for new, old in (("p1", "p0"), ("s1", "s0")):
    print(f"   {new} over {old}: " + ", ".join(f"{k} {fmt(qs[(new, k)])}" for k in kinds))
L = os.path.join(o, "logits-off.sha256"), os.path.join(o, "logits-on.sha256")
logits_same = all(os.path.exists(x) for x in L) and open(L[0]).read() == open(L[1]).read() and open(L[0]).read().strip() != ""
print("== keep rule: plain step x1.03 or more; no kind of p1/p0 nor s1/s0 under x0.99; p1 = p0, s0 = p0, s1 = p1,")
print("   30 of 30 each, every guard passed; the inkrun logits of the two forms equal; s1's peak under 15.0 GiB")
keep = (ps is not None and ps[0] >= 1.03 and all(q is not None and q[0] >= 0.99 for q in qs.values())
        and not bad and logits_same and 0 < peak("s1") < 15.0)
print(f"   attn quad: {'KEEP' if keep else 'DROP'} (failed arms: {sorted(bad) or 'none'}, logits equal: {logits_same})")
print("== diagnostics, inkrun --rows-ab, kernel times (measured; median over reps)")
for q in ("off", "on"):
    W = load(f"inkrun-rows-{q}.json")
    for c in (W or {}).get("contexts", []):
        kt = c.get("kernel_times") or {}
        print(f"   {q} context {c.get('context')}: " + json.dumps(kt)[:1500])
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
  --name "inkling-attn-mma-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
