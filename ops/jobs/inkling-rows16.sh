#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: verify passes of up to 16 rows (`--rows-max 16`), on one L4
# (proofs/preregistration-inkling-rows16-2026-12-13.md, and its deviations in
# proofs/preregistration-inkling-rows16-2026-12-13-ECARTS.md: the card is an L4, not the L40S the prereg names, and
# the job is cut to fit 45 minutes; E5 to E7: the second run, after the first read DROP). Built from
# ops/jobs/TEMPLATE-inkling-serve.sh.
#   Headline: `llvq serve --local` runs, one after the other, every option named: plain (`--speculative off`), r16 (r8
#   with `--rows-max 16`), then r8 (the served form, `--rows-max 8`): r16 runs before r8 in this run, the other order
#   from the first (E6). No `+cd` arm. Each asked the six held-out prompts
#   (two a kind, 200 new tokens, round 0 then 2 timed rounds, a second turn after each round 0 answer: 24 answers) and
#   two edits uncapped (edit-ts-lru 2,400 and edit-py-ledger 3,200 new tokens, round 0 then 2 timed rounds; the plain
#   server round 0 only), at temperature 0 on /api/chat; each speculative server's 26 gated answers against the plain
#   server's (card_identity_gate); each load line against its flags (card_served_guard); the card's memory polled
#   every 250 ms. Two timed rounds give a range, not a median of three.
#   Diagnostics: inkrun in the served form: `--rows-ab` at wide rows 1, 2, 4, 8 (context 500, the commit check,
#   `--kernel-times on`) under `--rows-max 8` and under `--rows-max 16`, the 8-row pass's kernels read under both
#   bounds (12 and 16 rows were read by the first run); `--spec` on the held-out prompts (auto only: the
#   cross-check, and the pass log) and on the first edit, edit-py-ledger, 1,200 new tokens (auto copy-gate+head: rows
#   per pass), both under r16; inkrun's plain answers against the plain server's (card_cross_check).
# FLAVOR=l4x1 (0.80 $/h). Duration, *estimated* from the clock of the first run (36.5 minutes running): inputs and
# oracle 3 min, plain server 7, r16 8, r8 8, rows-ab 1.5 each, spec held-out 2.7, spec edit about 4 (the first run's
# 2,400 tokens ran out of its 6-minute cap): about 36 minutes, 32 to 42; $0.48 at 0.80 $/h, scheduling aside.
# Timeout 45 min (at most $0.60).
#
#   DRY_RUN=1 bash ops/jobs/inkling-rows16.sh                 parses the job script, launches nothing
#   RETRY=2 IMAGE_SHA=<space sha> bash ops/jobs/inkling-rows16.sh   launches the second run (a new output directory)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-rows16-2026-12-13.md)
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=2
SPEC_PROMPTS_GZ=$(card_pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(card_sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-rows16-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-rows16-2026-12-13.json)
EDIT_PROMPTS_GZ=$(card_pack ops/inkling/spec-prompts-copy-edit-2026-12-12.json)
EDIT_PROMPTS_SHA=$(card_sha ops/inkling/spec-prompts-copy-edit-2026-12-12.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-rows16-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
# The deviation names the L4 (ECARTS): its arms are read against each other, never against an L40S figure.
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; the deviation of this prereg names an l4x1" >&2; exit 1; }
[ -z "${CD:-}" ] || { echo "refused: CD=$CD; the job on the L4 runs no +cd arm" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-45m}
CAP_SERVE=10              # minutes of one server's client
CAP_ROWS=6                # minutes of one inkrun --rows-ab
CAP_SPEC=5                # minutes of one inkrun --spec
CAP_EDIT=8                # minutes of the inkrun --spec on the edit (1,200 tokens, three arms, two rounds)
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named. The plain server takes no option of the loop: llvq serve refuses them with
# --speculative off.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full)
SERVED=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full)
R8=("${SERVED[@]}" --fused-commit off --fold-packs off --rows-max 8)
R16=("${SERVED[@]}" --fused-commit off --fold-packs off --rows-max 16)
card_served_want none "${PLAIN[@]}" > /dev/null
for a in R8 R16; do eval "card_served_want head \"\${$a[@]}\"" > /dev/null; done
# inkrun in the served form (card_inkrun_served refuses a timing line without it), the arm's levers after it.
INK=(--device cuda --require-layers 24 --moe four --glue fused --attn fused+scores --attn-q8 on --head int4
  --embed-tables TABLES --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128)
# The levers of r16 on every inkrun run.
LV16=(--fused-commit off --fold-packs off --rows-max 16)
LV8=(--fused-commit off --fold-packs off --rows-max 8)
ROWS=(--prompt-key ids --rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500 --reps 3 --kernel-times on)
# `auto` in --spec-k sets the tuned rule (inkrun's parser), which --spec-draft and --draft-path need.
SPEC=(--spec 1 --spec-k auto --spec-moe wide --spec-draft copy-gate+head --draft-path fused --device-pick on
  --spec-per-kind 1 --spec-max-new 200)
EDITS=(--spec 1 --spec-k auto --spec-moe wide --spec-draft copy-gate+head --draft-path fused --device-pick on
  --spec-per-kind 1 --spec-max-new 1200)
card_inkrun_served "${INK[@]}" "${ROWS[@]}"
card_inkrun_served "${INK[@]}" "${SPEC[@]}"
card_inkrun_served "${INK[@]}" "${EDITS[@]}"
# No reference: every earlier figure of this form is an L40S figure, and no ratio is divided across cards.
REFS='{"greedy": {}}'

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  # Every listing is captured, then searched from a here-string: no command is piped into `grep -q` under pipefail.
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors windows/w0.json; do
    grep -q "/$f\$" <<< "$LS" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  SZ=$(awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' <<< "$LS")
  grep -qx "$TEXTONLY_BYTES" <<< "$SZ" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  LL=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null || true)
  NT=$(grep -c '/L[0-9][0-9]\.tar$' <<< "$LL" || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this branch>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nEDIT_PROMPTS_GZ=%q\nEDIT_PROMPTS_SHA=%q\nCAP_ROWS=%q\nCAP_SPEC=%q\nCAP_EDIT=%q\nTOKENS_SHA=%q\nW0_SHA=%q\nINK=(%s)\nROWS=(%s)\nSPEC=(%s)\nEDITS=(%s)\nLV16=(%s)\nLV8=(%s)\nR8=(%s)\nR16=(%s)\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAP_SERVE=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nREFS=%q\nPLAIN=(%s)\nSERVED=(%s)\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$EDIT_PROMPTS_GZ" "$EDIT_PROMPTS_SHA" "$CAP_ROWS" "$CAP_SPEC" "$CAP_EDIT" "$TOKENS_SHA" "$W0_SHA" "$(printf '%q ' "${INK[@]}")" "$(printf '%q ' "${ROWS[@]}")" "$(printf '%q ' "${SPEC[@]}")" "$(printf '%q ' "${EDITS[@]}")" "$(printf '%q ' "${LV16[@]}")" "$(printf '%q ' "${LV8[@]}")" "$(printf '%q ' "${R8[@]}")" "$(printf '%q ' "${R16[@]}")" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAP_SERVE" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$REFS" "$(printf '%q ' "${PLAIN[@]}")" "$(printf '%q ' "${SERVED[@]}")")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if grep -q '^LLVQ_' <<< "$(env)"; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
for b in inkrun; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
# Each binary's own help text, captured (clap's --help exits 0; inkrun prints its usage and exits 2 on a bare word),
# then searched from a here-string; never the binary's bytes.
H=$(llvq serve --help 2>&1 || true)
for o in --fused-commit --fold-packs --rows-max; do
  grep -q -- "$o" <<< "$H" || { echo "STOP: this llvq has no $o" >&2; exit 1; }
done
U=$(inkrun usage 2>&1 || true)
grep -q -F -- '--rows-max 8|16' <<< "$U" || { echo 'STOP: this inkrun has no --rows-max' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
# The name field exactly: 'L4' alone would also match an L40S.
[ "$(cut -d, -f1 "$O/gpu-before.txt" | head -1)" = 'NVIDIA L4' ] || { echo 'STOP: not an L4' >&2; exit 1; }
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
card_unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
card_unpack "$EDIT_PROMPTS_GZ" "$L/edit-prompts.json" "$EDIT_PROMPTS_SHA"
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
answer (30 answers); edit0: each edit prompt at temperature 0, uncapped, round 0 only ("greedy edit", gated); edit: the
same, round 0 ("greedy edit") then ROUNDS rounds ("timed edit"). Greedy answers only."""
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
edits = [p for p in prompts if p["kind"] == "edit"]
assert len(held) == 6 and [p["id"] for p in edits] == ["edit-ts-lru", "edit-py-ledger"], [(p["id"], p["kind"]) for p in prompts]
if "greedy" in sets:
    for r in range(rounds + 1):
        for p in held:
            x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy")
            print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
            if r == 0:
                two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                       {"role": "user", "content": "Say it again in fewer words."}]
                rec(chat(two, 200), 0, p, "greedy second turn")
if "edit0" in sets or "edit" in sets:
    for r in range(rounds + 1 if "edit" in sets else 1):
        for p in edits:
            x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy edit" if r == 0 else "timed edit")
            print(f"edit round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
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
ARMS="r8 r16"
serve plain none greedy,edit0 "${PLAIN[@]}"
# r16 before r8 (E6): the first run had r8 second and r16 third, and read r16 under r8 on every kind by about the
# same amount; the other order tells a cost of the 16-row bound from a cost of coming later on a power-capped card.
serve r16 head greedy,edit "${R16[@]}"
serve r8 head greedy,edit "${R8[@]}"
# 26 gated answers a server: (1 + 2 rounds) x 6 held-out, 6 second turns, 2 edits of round 0.
for a in $ARMS; do
  card_identity_gate "$O/serve-plain.json" "$O/serve-$a.json" 26 > "$O/identity-$a.txt" 2>&1 || { RC=1; echo "$a" >> "$O/identity-failed.txt"; }
  note "$a: $(cat "$O/identity-$a.txt")"
done
date -u | tee -a "$O/clock.txt"
# ---------------------------------------------------------------- diagnostics: inkrun in the served form, an arm a time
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
ink rows-r16 "$CAP_ROWS" --tokens "$L/w0.json" "${ROWS[@]}" "${LV16[@]}"
ink rows-r8 "$CAP_ROWS" --tokens "$L/w0.json" "${ROWS[@]}" "${LV8[@]}"
ink spec-r16 "$CAP_SPEC" --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
  --spec-tokenizer "$L/tokenizer.json" --spec-prompts "$L/spec-prompts.json" "${SPEC[@]}" "${LV16[@]}"
ink edits-r16 "$CAP_EDIT" --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
  --spec-tokenizer "$L/tokenizer.json" --spec-prompts "$L/edit-prompts.json" "${EDITS[@]}" "${LV16[@]}"
card_cross_check "$O/inkrun-spec-r16.json" "$O/serve-plain.json" > "$O/cross-check.txt" 2>&1 || true
note "$(tail -1 "$O/cross-check.txt")"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
printf '%s' "$REFS" > "$O/references.json"
# The readings, by the rules of the prereg.
python3 - "$O" <<'PY' > "$O/readings.txt" 2>&1 || true
import json, os, statistics, sys
o, cd = sys.argv[1], False
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
ARMS = ("r8", "r16") + (("r8cd", "r16cd") if cd else ())
S = {n: (load(f"serve-{n}.json") or {}).get("answers", []) for n in ("plain",) + ARMS}
ref = json.load(open(os.path.join(o, "references.json")))["greedy"]
bad = set()
p = os.path.join(o, "identity-failed.txt")
if os.path.exists(p):
    bad |= set(open(p).read().split())
for n in ARMS:
    g = open(os.path.join(o, f"guard-{n}.txt")).read() if os.path.exists(os.path.join(o, f"guard-{n}.txt")) else ""
    if "passes" not in g:
        bad.add(n)
def peak(n):
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    return max(v) / 1024 if v else 0.0
kinds = ("reasoning", "code", "chat", "edit-ts-lru", "edit-py-ledger")
def rate(n, kind, r):
    if kind.startswith("edit-"):
        xs = [x for x in S[n] if x["what"] == "timed edit" and x["id"] == kind and x["round"] == r]
    else:
        xs = [x for x in S[n] if x["what"] == "greedy" and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
R = {(n, k): [rate(n, k, r) for r in (1, 2)] for n in ARMS for k in kinds if S[n]}
print("== headline (measured, L4): eval_count / eval_duration summed over a kind's prompts, a round; midpoint of rounds 1 and 2 [range]")
print("   two rounds give a range, not a median of three")
for k in kinds:
    print(f"   {k:14s} " + "  ".join(f"{n} {med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]" if (v := R.get((n, k))) else f"{n} -" for n in ARMS)
          + (f"  (reference: {ref[k]:.2f})" if k in ref else ""))
def ratio(a, b, k):
    x, y = R.get((a, k)), R.get((b, k))
    if not x or not y or 0.0 in y:
        return None
    q = [p / r for p, r in zip(x, y)]
    return med(q), min(q), max(q)
fmt = lambda q: f"x{q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]" if q else "-"
for n in ("plain",) + ARMS:
    print(f"   memory used at the peak, server {n}: {peak(n):.2f} GiB (nvidia-smi, 250 ms)")
print("== keep rule: both edits x1.03 or more, no kind under x0.99, the 16-row server 26 of 26 and through the guard,")
print("   its peak under 14.9 GiB")
for name, new, old in (("rows 16", "r16", "r8"),) + ((("rows 16 with the pass levers", "r16cd", "r8cd"),) if cd else ()):
    qs = [ratio(new, old, k) for k in kinds]
    good = all(qs) and all(q[0] >= 0.99 for q in qs) and all(q[0] >= 1.03 for k, q in zip(kinds, qs) if k.startswith("edit-"))
    keep = good and new not in bad and 0 < peak(new) < 14.9
    print(f"   {name} ({new} over {old}): " + ", ".join(f"{k} {fmt(q)}" for k, q in zip(kinds, qs)) + f": {'KEEP' if keep else 'DROP'}")
if cd:
    print("   the pass levers, r8cd over r8: " + ", ".join(f"{k} {fmt(ratio('r8cd', 'r8', k))}" for k in kinds))
print("== diagnostics, inkrun (measured; quoted only if the cross-check passes)")
for tag in ("r16", "r8"):
    W = load(f"inkrun-rows-{tag}.json")
    for c in (W or {}).get("contexts", []):
        cc = c.get("ft_commit_check", [])
        rv = c.get("rows_vs_one_row_reference", [])
        bit = {r["arm"]: all(x.get("bit_identical") for x in r["rows"]) for r in rv}
        print(f"   rows-ab {tag} context {c['context']}: commit check {sum(1 for r in cc if r.get('bit_identical'))} of {len(cc)} bit identical; "
              + ", ".join(f"{a['arm']} {1e3 * a['median_seconds']:.2f} ms ({'bit identical' if bit.get(a['arm']) else 'NOT bit identical'})" for a in c.get("arms", [])))
# The 8-row pass under the two bounds: its median and its kernels, r16 over r8 (the same units are expected).
A, B = load("inkrun-rows-r16.json"), load("inkrun-rows-r8.json")
if A and B:
    for ca, cb in zip(A.get("contexts", []), B.get("contexts", [])):
        ma = {a["arm"]: a["median_seconds"] for a in ca.get("arms", [])}
        mb = {a["arm"]: a["median_seconds"] for a in cb.get("arms", [])}
        print(f"   rows-ab context {ca['context']}, r16 over r8: " + ", ".join(f"{k} x{ma[k] / mb[k]:.3f}" for k in mb if k in ma and mb[k] > 0))
        ka = {k["kernel"]: k for k in (ca.get("census") or {}).get("w8", {}).get("kernels", [])}
        kb = {k["kernel"]: k for k in (cb.get("census") or {}).get("w8", {}).get("kernels", [])}
        print(f"   w8 kernels: {len(ka)} under r16, {len(kb)} under r8, names {'the same' if set(ka) == set(kb) else 'DIFFERENT'}; launches "
              + ("the same" if all(ka[k]['launches'] == kb[k]['launches'] for k in ka if k in kb) else "DIFFERENT"))
        top = sorted(((ka[k]["seconds"] - kb[k]["seconds"], k) for k in ka if k in kb), reverse=True)[:5]
        print("   w8 kernels, largest r16 minus r8 seconds: " + ", ".join(f"{k} {1e3 * d:+.2f} ms" for d, k in top))
def passes(I, arm_ok):
    by = {}
    for x in (I or {}).get("runs", []):
        if x["round"] < 1 or not arm_ok(x["arm"]):
            continue
        for p in x.get("pass_log") or []:
            by.setdefault(p[0], []).append(p[2])
    return by
I = load("inkrun-spec-r16.json")
if I:
    by = passes(I, lambda a: a.startswith("auto"))
    print(f"   spec held-out: gate {'PASSES' if I['gate_identical'] else 'FAILS'}; V(rows) " + ", ".join(f"{t} rows {1e3 * med(v):.2f} ms ({len(v)})" for t, v in sorted(by.items()) if t >= 2))
E = load("inkrun-edits-r16.json")
if E:
    by = passes(E, lambda a: "copy" in a)
    n = sum(len(v) for v in by.values())
    print(f"   spec edits: gate {'PASSES' if E['gate_identical'] else 'FAILS'}; {n} passes of the copy arm, "
          f"{sum(len(v) for t, v in by.items() if t > 8)} of 9 to 16 rows")
    print("   rows per pass (passes, median verify ms): " + ", ".join(f"{t}: {len(v)}, {1e3 * med(v):.2f}" for t, v in sorted(by.items())))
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
  for b in llvq inkrun; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  exit 0
fi

# The servers are read against each other on one L4, never beside an L40S figure, hence --any-flavor (run.py's bench
# list holds the L40S only).
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-rows16-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
