"""N10: why the speculative server's code ratio (x1.202) sits under inkrun's (x1.383) on the same L40S.

Reads the raw files of job 6b1df4ff83f78225c4a1f0ab (docs/mesures/inkling-perf-2026-12-13-brut/) and the Inkling 2
tokenizer; loads no model. Prints, per held-out prompt: whether the two stacks fed the same prompt ids, where their
answers first differ, each stack's plain and speculative seconds and its own ratio, inkrun's per-pass record (tokens
a pass, rows a pass, the share of passes at each draft count K, milliseconds a pass), and the server's excess seconds
over inkrun on the same prompt. Then the kind-level decomposition of the code gap.

usage: python3 ops/inkling/n10_server_vs_inkrun.py <brut dir> <tokenizer.json>
"""
import json
import statistics as st
import sys
from pathlib import Path

from tokenizers import Tokenizer

brut, tok_path = Path(sys.argv[1]), sys.argv[2]
repo = Path(__file__).resolve().parents[2]
tok = Tokenizer.from_file(tok_path)
held = json.load(open(repo / "ops/inkling/spec-prompts-heldout-2026-12-12.json"))
serve_prompts = {p["id"]: p for p in json.load(open(repo / "ops/inkling/serve-prompts-perf-2026-12-13.json"))["prompts"]}
ink = json.load(open(brut / "inkrun-held-tuned.json"))
srv = {arm: json.load(open(brut / f"serve-{arm}.json")) for arm in ("plain", "spec")}

SYSTEM, USER, TEXT, END = 200002, 200000, 200004, 200010
MODEL, THINKING = 200001, 200008


def ids_of(p):
    return json.loads(p["ids"]) if isinstance(p["ids"], str) else p["ids"]


def server_prompt(text):
    # What llvq_llm::inkchat renders for one user message with think=true (effort None -> the template's 0.9):
    # each literal encoded alone between the control tokens.
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    return [SYSTEM, TEXT] + enc("Thinking effort level: 0.9") + [END, USER, TEXT] + enc(text) + [END]


def srv_rows(arm, pid):
    return [x for x in srv[arm] if x["id"] == pid and x["what"] == "first"]


def timed(rows):
    # The server's round 0 is the warm-up, as in the job's summary; rounds 1..3 are timed.
    return st.median(x["eval_duration"] / 1e9 for x in rows if x["round"] > 0)


def ink_runs(pid, arm):
    return [r for r in ink["runs"] if r["id"] == pid and r["arm"] == arm]


order = [p["id"] for p in held["prompts"]]
kind = {p["id"]: p["kind"] for p in held["prompts"]}
rec = {}
print("PER PROMPT (measured unless said; inkrun and server rounds 1..3, medians)")
for p in held["prompts"]:
    pid = p["id"]
    same_prompt = server_prompt(serve_prompts[pid]["text"]) == ids_of(p)
    s0 = srv_rows("spec", pid)[0]
    s_ids = [MODEL, THINKING] + tok.encode(s0["thinking"], add_special_tokens=False).ids
    if s0["content"]:
        s_ids = None  # an answer past the reasoning block: not re-tokenized here
    i_ids = ink_runs(pid, "plain")[0]["token_ids"]
    first_diff = next((k for k, (a, b) in enumerate(zip(i_ids, s_ids)) if a != b), min(len(i_ids), len(s_ids)))
    sp_s, sp_p = timed(srv_rows("spec", pid)), timed(srv_rows("plain", pid))
    ia = [r for r in ink_runs(pid, "auto") if r["round"] > 0]
    ip = [r for r in ink_runs(pid, "plain") if r["round"] > 0]
    ia_s, ip_s = st.median(r["decode_s"] for r in ia), st.median(r["decode_s"] for r in ip)
    log = [q for r in ia for q in r["pass_log"]]
    n_pass = len(log) / len(ia)
    emitted = sum(min(q[1] + 1, q[0]) for q in log) / len(ia)
    rows = sum(q[0] for q in log) / len(log)
    kshare = [sum(1 for q in log if q[0] - 1 == k) / len(log) for k in range(6)]
    ms_pass = 1e3 * sum(q[2] + q[3] for q in log) / len(log)
    ms_draft = 1e3 * sum(q[3] for q in log) / len(log)
    n_srv, n_ink = s0["eval_count"], ia[0]["tokens"]
    rec[pid] = dict(sp_s=sp_s, sp_p=sp_p, ia_s=ia_s, ip_s=ip_s, n_pass=n_pass, ms_pass=ms_pass, n_srv=n_srv,
                    n_ink=n_ink, same_text=first_diff >= min(len(i_ids), len(s_ids)) and len(i_ids) == len(s_ids))
    print(f"{pid:16s} {kind[pid]:9s} prompt ids equal: {same_prompt} ({len(ids_of(p))} ids, server prompt_eval_count "
          f"{s0['prompt_eval_count']}); tokens server {n_srv} ({s0['done_reason']}, all in the reasoning block: "
          f"{not s0['content']}), inkrun {n_ink}; first different answer token: "
          f"{'none' if rec[pid]['same_text'] else first_diff}")
    print(f"   server  plain {sp_p:.4f} s  spec {sp_s:.4f} s  ratio x{sp_p / sp_s:.3f}")
    print(f"   inkrun  plain {ip_s:.4f} s  auto {ia_s:.4f} s  ratio x{ip_s / ia_s:.3f}  passes {n_pass:.0f}  "
          f"tokens/pass {emitted / n_pass:.2f}  rows/pass {rows:.2f}  ms/pass {ms_pass:.2f} (draft {ms_draft:.2f})  "
          f"K share 0..5 " + " ".join(f"{100 * x:.0f}%" for x in kshare))
    print(f"   server minus inkrun: plain {1e3 * (sp_p - ip_s) / n_srv:+.3f} ms a token (tokens {n_srv} vs {n_ink}), "
          f"spec {sp_s - ia_s:+.4f} s = {1e3 * (sp_s - ia_s) / n_pass:+.2f} ms a pass of inkrun's")

# The reasoning prompts have the same 200 tokens in both stacks: their excess is the server's cost over inkrun on one
# text (per-pass overhead, or other drafts from other taps: the two are not separated by these files).
same = [pid for pid in order if rec[pid]["same_text"]]
c = st.mean((rec[pid]["sp_s"] - rec[pid]["ia_s"]) / rec[pid]["n_pass"] for pid in same)
plain_tok = st.mean((rec[pid]["sp_p"] - rec[pid]["ip_s"]) / rec[pid]["n_srv"] for pid in same)
print(f"\nSAME TEXT ({', '.join(same)}): server excess {1e3 * c:.2f} ms a pass on the speculative path (computed, an "
      f"upper bound on its per-pass overhead), {1e3 * plain_tok:.3f} ms a token on the plain path")

print("\nESTIMATED SERVER PASSES on the prompts whose text differs: P = server spec s / (inkrun ms a pass + that excess)")
for pid in order:
    if rec[pid]["same_text"]:
        continue
    r = rec[pid]
    p_est = r["sp_s"] / (r["ms_pass"] / 1e3 + c)
    print(f"   {pid:16s} inkrun {r['n_pass']:.0f} passes, {(r['n_ink'] - 1) / r['n_pass']:.2f} tokens/pass; server about "
          f"{p_est:.0f} passes, {(r['n_srv'] - 1) / p_est:.2f} tokens/pass (estimated)")

# inkrun's code prompt mtbench-123: where its tokens a pass come from (before and inside the code fence)
r0 = ink_runs("mtbench-123", "auto")[1]  # round 1, timed; its tokens are round 0's (the gate checks every round)
toks = ink_runs("mtbench-123", "plain")[0]["token_ids"]
fence = next(k for k in range(len(toks)) if "```" in tok.decode(toks[: k + 1]))
pos, seg = 1, {"before": [0, 0], "inside": [0, 0]}
for q in r0["pass_log"]:
    e = min(q[1] + 1, q[0])
    s = "before" if pos < fence else "inside"
    seg[s][0] += 1
    seg[s][1] += e
    pos += e
print(f"\ninkrun mtbench-123 (round 1): the code fence opens at token {fence}; "
      + ", ".join(f"{k} it {v[1]} tokens in {v[0]} passes ({v[1] / max(v[0], 1):.2f} a pass)" for k, v in seg.items())
      + " (computed from the pass log)")


def kind_ratio(k, plain, spec):
    ids = [pid for pid in order if kind[pid] == k]
    return sum(rec[i][plain] for i in ids) / sum(rec[i][spec] for i in ids), ids


print("\nKIND LEVEL, the code gap (seconds summed over a kind's two prompts; the journal's ratios are tok/s summed)")
for k in ("reasoning", "code", "chat"):
    rs, ids = kind_ratio(k, "sp_p", "sp_s")
    ri, _ = kind_ratio(k, "ip_s", "ia_s")
    # inkrun's own passes priced with the server's excess a pass: what the server would read on inkrun's text
    cf = sum(rec[i]["sp_p"] for i in ids) / sum(rec[i]["ia_s"] + c * rec[i]["n_pass"] for i in ids)
    print(f"   {k:9s} server x{rs:.3f}  inkrun x{ri:.3f}  inkrun's text at the server's excess a pass x{cf:.3f} "
          f"(computed)")
