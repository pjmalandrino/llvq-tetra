#!/usr/bin/env bash
# Inkling 2 Mini on CUDA, stage 1 of the plain step: the glue's sums in the tree order (`--glue-sums tree`,
# kernels/ink_glue_tree.cu, class B) against the served chain order, on one L4
# (proofs/preregistration-inkling-liaison-2026-12-13.md, docs/plan-noyau-liaison-2026-12-13.md). Built from
# ops/jobs/TEMPLATE-inkling-serve.sh with ops/jobs/lib-card.sh.
#   Servers, every option named: plain-chain, plain-tree (`--speculative off`), spec-chain, spec-tree (the served
#   speculative form). Each asked the six held-out prompts (two a kind, 200 new tokens, round 0 then 3 timed rounds,
#   a second turn after each round 0 answer: 30 answers) and the TypeScript edit (2,400 new tokens, round 0 then 3
#   rounds), at temperature 0 on /api/chat. Identity within each order: the speculative server's 30 greedy answers
#   against the plain server's of the same order (card_identity_gate). Between the orders: how many answers differ,
#   and where. Each load line against its flags (card_served_guard); memory polled every 250 ms.
#   inkrun, served form: `--glue-ab 3` (the plain step, the two orders alternated round by round on one load) with
#   `--glue-kl w0.json` (teacher-forced KL of tree from chain on 300 positions, top-1 agreement, expert flips), then
#   `--kernel-times on` under each order (the per-kernel census the design note asks for).
# FLAVOR=l4x1. Duration, estimated from the L4 clock of inkling-headline-levers (41.7 tok/s plain, 41.9 to 56.8
# speculative): inputs 3 min, oracle 0.5, two plain servers 2 x 6.5, two speculative servers 2 x 3.7, four loads
# 4 x 1.2, glue-ab and KL 2.5, two census runs 2 x 2: about 36 minutes, 30 to 45; $0.48 at 0.80 $/h. Timeout 60 min
# (at most $0.80).
#
#   DRY_RUN=1 bash ops/jobs/inkling-liaison.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-liaison.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-liaison-2026-12-13.md)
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
OUT_NAME=inkling-liaison-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg's predictions are L4 figures" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-60m}
CAP_PLAIN=10              # minutes of one plain server's client
CAP_SPEC=8                # minutes of one speculative server's client
CAP_AB=8                  # minutes of inkrun --glue-ab with its KL pass
CAP_KT=5                  # minutes of one inkrun --kernel-times run
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named, the order of the glue's sums included. The plain servers take no option of the loop:
# llvq serve refuses them with --speculative off.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full --p1 none)
SERVED=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on
  --attn-window full --p1 none --fused-commit off --fold-packs off)
PC=("${PLAIN[@]}" --glue-sums chain)
PT=("${PLAIN[@]}" --glue-sums tree)
SC=("${SERVED[@]}" --glue-sums chain)
ST=("${SERVED[@]}" --glue-sums tree)
for a in PC PT; do eval "card_served_want none \"\${$a[@]}\"" > /dev/null; done
for a in SC ST; do eval "card_served_want head \"\${$a[@]}\"" > /dev/null; done
# inkrun in the served form (card_inkrun_served refuses a timing line without it).
INK=(--device cuda --require-layers 24 --moe four --glue fused --attn fused+scores --attn-q8 on --head int4
  --embed-tables TABLES --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128)
AB=(--n 128 --glue-ab 3 --glue-kl W0 --glue-kl-from 32 --glue-kl-n 300)
KT=(--n 32 --kernel-times on)
card_inkrun_served "${INK[@]}" "${AB[@]}"
card_inkrun_served "${INK[@]}" "${KT[@]}" --glue-sums tree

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

PRE=$(printf 'CAP_PLAIN=%q\nCAP_SPEC=%q\nCAP_AB=%q\nCAP_KT=%q\nTOKENS_SHA=%q\nW0_SHA=%q\nINK=(%s)\nAB=(%s)\nKT=(%s)\nPC=(%s)\nPT=(%s)\nSC=(%s)\nST=(%s)\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$CAP_PLAIN" "$CAP_SPEC" "$CAP_AB" "$CAP_KT" "$TOKENS_SHA" "$W0_SHA" "$(printf '%q ' "${INK[@]}")" "$(printf '%q ' "${AB[@]}")" "$(printf '%q ' "${KT[@]}")" "$(printf '%q ' "${PC[@]}")" "$(printf '%q ' "${PT[@]}")" "$(printf '%q ' "${SC[@]}")" "$(printf '%q ' "${ST[@]}")" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq oracle curl inkrun; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
H=$(llvq serve --help 2>&1)
echo "$H" | grep -q -- '--glue-sums' || { echo 'STOP: this llvq has no --glue-sums' >&2; exit 1; }
U=$(inkrun usage 2>&1 || true)
echo "$U" | grep -q -- '--glue-ab' || { echo 'STOP: this inkrun has no --glue-ab' >&2; echo "$U" | head -c 400 >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L4,' "$O/gpu-before.txt" || { echo 'STOP: not an L4' >&2; exit 1; }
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
# serve NAME DRAFTER CAP FLAG...: one server, its memory polled, its client run on the greedy and edit sets, its load
# line guarded, then stopped.
serve() {
  local name=$1 drafter=$2 cap=$3
  shift 3
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 90; then
    set +e
    timeout "${cap}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" greedy,edit > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    note "server $name: client exit $r ($(date -u +%H:%M:%S))"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 90 s"
    RC=1
  fi
  card_server_stop
  card_served_guard "$O/server-$name.log" "$drafter" "$@" > "$O/guard-$name.txt" 2>&1 || RC=1
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
date -u | tee -a "$O/clock.txt"
serve plain-chain none "$CAP_PLAIN" "${PC[@]}"
serve plain-tree none "$CAP_PLAIN" "${PT[@]}"
serve spec-chain head "$CAP_SPEC" "${SC[@]}"
serve spec-tree head "$CAP_SPEC" "${ST[@]}"
for g in chain tree; do
  card_identity_gate "$O/serve-plain-$g.json" "$O/serve-spec-$g.json" 30 > "$O/identity-$g.txt" 2>&1 || { RC=1; echo "$g" >> "$O/identity-failed.txt"; }
  note "$g: $(cat "$O/identity-$g.txt")"
done
date -u | tee -a "$O/clock.txt"
# ---------------------------------------------------------------- inkrun, served form: the plain step and the quality
ink() {
  local name=$1 cap=$2; shift 2
  local args=("${INK[@]}")
  args=("${args[@]/TABLES/$L/tables}")
  card_mem_poll "$O/smi-inkrun-$name.txt"
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --head-table "$L/tables/unembed.q4g64.llvqraw" --tokens "$L/tokens.json" "${args[@]}" "$@" \
    --out "$O/inkrun-$name.json" > "$O/inkrun-$name.txt" 2>&1
  local r=$?
  set -e
  card_server_stop
  note "inkrun $name: exit $r ($(date -u +%H:%M:%S)), peak $(card_mem_peak "$O/smi-inkrun-$name.txt") GiB"
  [ "$r" = 0 ] || RC=$r
}
ab=("${AB[@]/W0/$L/w0.json}")
ink glue-ab "$CAP_AB" "${ab[@]}"
note "$(grep -a 'inkrun: glue-kl\|inkrun: glue-ab ratio' "$O/inkrun-glue-ab.txt" || true)"
ink ktimes-chain "$CAP_KT" "${KT[@]}" --glue-sums chain
ink ktimes-tree "$CAP_KT" "${KT[@]}" --glue-sums tree
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
# The readings, by the rules of the prereg.
python3 - "$O" <<'PY' > "$O/readings.txt" 2>&1 || true
import json, os, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
NAMES = ("plain-chain", "plain-tree", "spec-chain", "spec-tree")
S = {n: (load(f"serve-{n}.json") or {}).get("answers", []) for n in NAMES}
bad = set(open(os.path.join(o, "identity-failed.txt")).read().split()) if os.path.exists(os.path.join(o, "identity-failed.txt")) else set()
guards = {n: "passes" in (open(os.path.join(o, f"guard-{n}.txt")).read() if os.path.exists(os.path.join(o, f"guard-{n}.txt")) else "") for n in NAMES}
def peak(n):
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    return max(v) / 1024 if v else 0.0
kinds = ("reasoning", "code", "chat", "edit")
def rate(n, kind, r):
    what = "timed edit" if kind == "edit" else "greedy"
    xs = [x for x in S[n] if x["what"] == what and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
R = {(n, k): [rate(n, k, r) for r in (1, 2, 3)] for n in NAMES for k in kinds if S[n]}
def ratio(a, b, k):
    x, y = R.get((a, k)), R.get((b, k))
    if not x or not y or 0.0 in y:
        return None
    q = [p / r for p, r in zip(x, y)]
    return med(q), min(q), max(q)
fmt = lambda q: f"x{q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]" if q else "-"
print("== servers (measured): eval_count / eval_duration summed over a kind's prompts, a round; median of rounds 1 to 3 [range]")
for k in kinds:
    print(f"   {k:9s} " + "  ".join(f"{n} {med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]" if (v := R.get((n, k))) else f"{n} -" for n in NAMES))
print("   tree over chain, plain:       " + ", ".join(f"{k} {fmt(ratio('plain-tree', 'plain-chain', k))}" for k in kinds))
print("   tree over chain, speculative: " + ", ".join(f"{k} {fmt(ratio('spec-tree', 'spec-chain', k))}" for k in kinds))
for n in NAMES:
    print(f"   server {n}: guard {'passes' if guards[n] else 'FAILS'}, peak {peak(n):.2f} GiB (nvidia-smi, 250 ms)")
print("== identity within an order: see identity-chain.txt and identity-tree.txt" + (f"; FAILED: {sorted(bad)}" if bad else ""))
print("== the two orders against each other (greedy and edit answers, every round)")
def key(x):
    return (x["round"], x["id"], x["what"])
for a, b in (("plain-chain", "plain-tree"), ("spec-chain", "spec-tree")):
    A, B = {key(x): x for x in S[a]}, {key(x): x for x in S[b]}
    common = sorted(set(A) & set(B))
    diff = []
    for k in common:
        x, y = A[k], B[k]
        tx, ty = x["thinking"] + "\x00" + x["content"], y["thinking"] + "\x00" + y["content"]
        if tx != ty or x["eval_count"] != y["eval_count"]:
            at = next((i for i, (c, d) in enumerate(zip(tx, ty)) if c != d), min(len(tx), len(ty)))
            diff.append(f"{k[1]} round {k[0]} {k[2]}: first different character {at} of {len(tx)}")
    print(f"   {b} against {a}: {len(diff)} of {len(common)} answers differ")
    for d in diff:
        print(f"     {d}")
I = load("inkrun-glue-ab.json") or {}
kl = I.get("kl") or {}
q = (I.get("ratio_tree_over_chain_tokens_per_second") or {})
print("== inkrun --glue-ab (measured, served form): the plain step")
if q:
    print(f"   tree over chain tok/s: median x{q['median']:.4f}, per round {', '.join(f'x{v:.4f}' for v in q['per_round'])}")
    for n in ("chain", "tree"):
        a = I[n]
        print(f"   {n}: step median of rounds {1e3 * a['step_median_of_rounds']:.3f} ms, tok/s {a['tokens_per_second_median']:.2f}, logits repeat own round 0: {a['logits_repeat_own_round0']}")
    print(f"   greedy tokens of round 0 equal: {I.get('tokens_equal_round0')} (first difference {I.get('first_token_difference')})")
if kl:
    print(f"   KL of tree from chain on w0, {kl['positions']} positions: mean {kl['kl_mean']:.6f}, median {kl['kl_median']:.6f}, p95 {kl['kl_p95']:.6f}, max {kl['kl_max']:.6f}")
    print(f"   top-1 agreement {kl['top1_agree']}/{kl['positions']}, max |dlogit| {kl['max_abs_dlogit']:.4f}")
    m = sorted(abs(f['chain_margin']) for f in kl['flips'])
    print(f"   expert flips {kl['expert_flips']} of {kl['visits_compared']} visits, {kl['positions_with_a_flip']} positions; chain margins at the flips: {', '.join(f'{v:.2e}' for v in m[:20])}")
print("== kernel census, plain step, drained us a launch (measured, --kernel-times on, 32 steps)")
def census(n):
    J = load(f"inkrun-ktimes-{n}.json") or {}
    out = {}
    for r in J.get("kernel_times") or []:
        nm = r.get("name") or r.get("kernel")
        if nm and nm.startswith("glue-"):
            out[nm.replace("-tree", "")] = r
    return out, J
C, CJ = census("chain")
T, TJ = census("tree")
for k in sorted(set(C) | set(T)):
    c, t = C.get(k), T.get(k)
    f = lambda r: f"{1e6 * r['seconds'] / max(r['launches'], 1):6.2f} us x {r['launches']}" if r and 'seconds' in r and 'launches' in r else json.dumps(r)[:60]
    print(f"   {k:22s} chain {f(c)}   tree {f(t)}")
print("== keep rule (written before the job): plain step x1.10 or more (glue-ab median), no speculative kind under x1.00,")
print("   identity 30 of 30 in each order and every guard passing, KL mean at most 0.005, top-1 at least 290 of 300")
ps = q.get("median") if q else None
sk = [ratio("spec-tree", "spec-chain", k) for k in kinds]
keep = (ps is not None and ps >= 1.10 and all(sk) and all(r[0] >= 1.00 for r in sk) and not bad and all(guards.values())
        and kl and kl["kl_mean"] <= 0.005 and kl["top1_agree"] >= 290)
print(f"   {'KEEP' if keep else 'DROP'} (serving it by default stays the operator's decision)")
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
  --name "inkling-liaison-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
