#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: refactor 2 of 2026-12-13 on a card (proofs/preregistration-inkling-refactor2-2026-12-13.md,
# docs/mesures/inkling-refactor2-2026-12-13.txt). The decode loops became one skeleton (audit C1) and the options one
# value (C2/B13); no kernel text changed. This job asks the preregistered questions of the served loop again on the
# new code, through `llvq serve` only, three servers one after the other, each naming every form option:
#   plain          --speculative off --speculative-sampling off: the greedy identity set (the six held-out prompts of
#                  serve-prompts-perf, 200 new tokens, round 0 then 3 rounds, and a second turn after each round 0
#                  answer: 30 answers), the sampled set at T 1.0 top_p 1.0 (the seven prompts, the edit capped at 600,
#                  round 0 then 3 rounds, a seed a request), the distribution set (one chat prompt, 5 tokens, seeds
#                  0 to 299);
#   served-greedy  the served form at temperature 0: the greedy identity set, and the edit (2,400 new tokens, round 0
#                  then 3 rounds) for its speed;
#   served-sampled the served form at T 1.0: the sampled set and the distribution set.
# The gates: identity 30 of 30 (card_identity_gate), each server's load line against its flags (card_served_guard),
# and the distribution gates of inkling-sampling.sh (the 5-token texts by chi-square at 1e-3, the mean ln p of the
# timed sampled answers within 3 standard errors). The speed: each kind's median of rounds 1 to 3 beside the
# published figure, "within" at 2 %: temperature 0 reasoning 144.20, code 102.61, chat 95.42, edit 193.93 tok/s
# (arm s2 of docs/mesures/inkling-rows-2026-12-13.txt); T 1.0 107.79 / 84.93 / 81.46 / 134.07
# (docs/mesures/inkling-sampling-2026-12-13.txt).
# FLAVOR=l40sx1. Duration, estimated from the sampling job's clock: inputs 3 min, oracle 0.5, plain 6.5, served-greedy
# 3.5, served-sampled 4.5: about 18 minutes, 15 to 25; $0.54 at 1.80 $/h, at most $0.90 at 30 minutes. Caps: 8 minutes
# of client a server; timeout 35 min (at most $1.05).
#
#   DRY_RUN=1 bash ops/jobs/inkling-refactor2-gate.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-refactor2-gate.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-refactor2-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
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
OUT_NAME=inkling-refactor2-gate-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the references are L40S figures" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-35m}
CAP_SERVE=8               # minutes of one server's client
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named. The plain server takes no option of the loop: llvq serve refuses them with
# --speculative off.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full)
SERVED=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full)
card_served_want none "${PLAIN[@]}" > /dev/null
card_served_want head "${SERVED[@]}" > /dev/null
# The published figures the speed is read beside (tok/s, measured; see the header).
REFS='{"greedy": {"reasoning": 144.20, "code": 102.61, "chat": 95.42, "edit": 193.93},
 "sampled": {"reasoning": 107.79, "code": 84.93, "chat": 81.46, "edit": 134.07}}'

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors codes.sha256 tokenizer.json mtp/mtp.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the refactor 2 commit>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAP_SERVE=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nREFS=%q\nPLAIN=(%s)\nSERVED=(%s)\nexport HF_HOME=/tmp/hf' \
  "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAP_SERVE" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$REFS" "$(printf '%q ' "${PLAIN[@]}")" "$(printf '%q ' "${SERVED[@]}")")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
grep -a -q 'options: attention window ' "$(command -v llvq)" || { echo 'STOP: this llvq predates refactor 2 (no options line)' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L40S' "$O/gpu-before.txt" || { echo 'STOP: not an L40S' >&2; exit 1; }
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers" "$L/tables"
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
# serve NAME DRAFTER SETS FLAG...: one server, its memory polled, its client run on SETS, its load line guarded, then
# stopped.
serve() {
  local name=$1 drafter=$2 sets=$3
  shift 3
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 60; then
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" "$sets" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    note "server $name: client exit $r"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 60 s"
    RC=1
  fi
  card_server_stop
  card_served_guard "$O/server-$name.log" "$drafter" "$@" > "$O/guard-$name.txt" 2>&1 || RC=1
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve plain none greedy,sampled,distribution "${PLAIN[@]}"
serve served-greedy head greedy,edit "${SERVED[@]}"
serve served-sampled head sampled,distribution "${SERVED[@]}"
card_identity_gate "$O/serve-plain.json" "$O/serve-served-greedy.json" 30 > "$O/identity.txt" 2>&1 || RC=1
note "$(cat "$O/identity.txt")"
printf '%s' "$REFS" > "$O/references.json"
# The distribution gates and the speed, by the rules of the prereg (the gates of inkling-sampling.sh, two servers).
python3 - "$O" <<'PY' > "$O/readings.txt" 2>&1 || RC=1
import json, math, os, re, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
S = {n: load(f"serve-{n}.json") for n in ("plain", "served-greedy", "served-sampled")}
A = {n: (S[n] or {}).get("answers", []) for n in S}
ref = json.load(open(os.path.join(o, "references.json")))
gate = all(S.values())
LINE = re.compile(r"llvq: (plain|speculative) sampling: (\d+) (?:picks|tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, (\d+) accepted, copies (\d+) of (\d+)),.*?mean ln p (-?[\d.]+|NaN|-?inf) over (\d+) tokens")
info = {}
for n, path in (("plain", "plain"), ("served-sampled", "speculative")):
    p = os.path.join(o, f"server-{n}.log")
    L = [m.groups() for m in (LINE.search(l) for l in (open(p, errors="replace") if os.path.exists(p) else [])) if m]
    idx = (S[n] or {}).get("sampled", [])
    if len(L) != len(idx) or any(g[0] != path for g in L):
        print(f"   server {n}: {len(L)} sampled log lines for {len(idx)} sampled requests, or a line of the wrong path")
        gate = False
        continue
    for i, g in zip(idx, L):
        info[(n, i)] = g
print("== distribution gate 1: the first 5 tokens' text, two-sample chi-square at 1e-3, 300 against 300")
def cells(n):
    c = {}
    for x in A[n]:
        if x["what"] == "distribution":
            t = x["thinking"] + "\x00" + x["content"]
            c[t] = c.get(t, 0) + 1
    return c
a, b = cells("plain"), cells("served-sampled")
na, nb = sum(a.values()), sum(b.values())
big = [k for k in set(a) | set(b) if a.get(k, 0) + b.get(k, 0) >= 10]
rows = [(a.get(k, 0), b.get(k, 0)) for k in big]
rest = (na - sum(r[0] for r in rows), nb - sum(r[1] for r in rows))
if rest[0] + rest[1] > 0:
    rows.append(rest)
if len(rows) < 2 or na != 300 or nb != 300:
    print(f"   {len(rows)} cell(s), {na} and {nb} answers: no test")
    gate = False
else:
    x2 = sum((c - (ca + cb) * nn / (na + nb)) ** 2 / ((ca + cb) * nn / (na + nb)) for ca, cb in rows for c, nn in ((ca, na), (cb, nb)))
    df = len(rows) - 1
    k = df * (1.0 - 2.0 / (9.0 * df) + 3.090232 * math.sqrt(2.0 / (9.0 * df))) ** 3
    gate = gate and x2 < k
    print(f"   chi2 {x2:.1f} on {df} df against {k:.1f}: {'PASSES' if x2 < k else 'FAILS'}")
print("== distribution gate 2: mean ln p of the timed sampled answers, served minus plain within 3 standard errors (Welch)")
def lps(n):
    return [float(info[(n, i)][-2]) for i, x in enumerate(A[n]) if x["what"] == "sampled" and (n, i) in info and int(info[(n, i)][-1]) > 0]
p, s = lps("plain"), lps("served-sampled")
if len(p) < 2 or len(s) < 2:
    print(f"   too few answers ({len(p)}, {len(s)})")
    gate = False
else:
    se = math.sqrt(statistics.variance(p) / len(p) + statistics.variance(s) / len(s))
    d = statistics.mean(s) - statistics.mean(p)
    gate = gate and abs(d) <= 3 * se
    print(f"   plain {statistics.mean(p):.4f}, served {statistics.mean(s):.4f}, difference {d:+.4f}, 3 SE {3 * se:.4f}: {'PASSES' if abs(d) <= 3 * se else 'FAILS'}")
print(f"== distribution gates: {'PASS' if gate else 'FAIL'}")
print("== speed (measured): eval_count / eval_duration summed over a kind's prompts, a round; median of rounds 1 to 3")
def rate(n, what, kind, r):
    xs = [x for x in A[n] if x["what"] == what and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
out = 0
for table, n in (("greedy", "served-greedy"), ("sampled", "served-sampled")):
    for kind, want in ref[table].items():
        what = "sampled" if table == "sampled" else ("timed edit" if kind == "edit" else "greedy")
        rs = [rate(n, what, kind, r) for r in (1, 2, 3)]
        m = med(rs)
        ok = want * 0.98 <= m <= want * 1.02
        out += not ok
        print(f"   {table:7s} {kind:9s} {m:7.2f} [{min(rs):.2f}, {max(rs):.2f}] against {want:.2f}: x{m / want:.3f} {'within' if ok else 'OUTSIDE'} 2 %")
print(f"   kinds outside 2 %: {out} of 8")
sys.exit(0 if gate else 1)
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
  printf '%s' "$REFS" | python3 -I -c 'import json, sys; json.load(sys.stdin)' || { echo "DRY_RUN: REFS is not JSON" >&2; exit 1; }
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  grep -q -- '--bin llvq\b' ops/Dockerfile.cuda && grep -q '/src/target/release/llvq\b' ops/Dockerfile.cuda \
    || { echo "DRY_RUN: llvq is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  python3 -I ops/check_image_lists.py
  exit 0
fi

# The servers are read against each other and beside L40S figures, on a pinned flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-refactor2-gate-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
