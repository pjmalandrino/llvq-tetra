"""Gate 4 of job 6b1f0229cc12545d65671610, diagnosed from the raw files alone. Standard library only.

    python3 gate4_diagnosis.py RAW_DIR TOKENIZER_JSON > gate4_diagnosis.txt

TOKENIZER_JSON is Inkling 2 Mini's tokenizer.json, the job's (sha256 7f332727..., checked here).

What it does, in order:
1. Reproduces the gate's literal chi-square from first-logits.f32 and serve-plain.json / serve-h2.json, with the job's
   own mapping (each token's vocabulary string, whitespace removed, special tokens included as their literal text).
2. Prints the dump's top tokens: the position is the assistant's role marker, at probability 1 - 1.55e-9.
3. Re-scores the same 2,000 answers against the same dump with the server's mapping: a special token renders as
   nothing (the server writes no special token in `thinking` or `content`). Exact binomial, and the power of the
   repaired test at this position against two alternatives.
"""
import hashlib
import json
import math
import os
import random
import struct
import sys

TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
CRIT_1DF = 11.2  # the job's crit(1): its Wilson-Hilferty approximation of the 1e-3 point (the exact point is 10.83)

raw_dir, tok_path = sys.argv[1], sys.argv[2]
tok_bytes = open(tok_path, "rb").read()
sha = hashlib.sha256(tok_bytes).hexdigest()
print(f"tokenizer sha256 {sha}: {'the job s' if sha == TOKENIZER_SHA else 'NOT the job s'}")
assert sha == TOKENIZER_SHA
tok = json.loads(tok_bytes)
vocab = {i: t for t, i in tok["model"]["vocab"].items()}
special = set()
for a in tok.get("added_tokens", []):
    vocab[a["id"]] = a["content"]
    if a.get("special"):
        special.add(a["id"])

raw = open(os.path.join(raw_dir, "first-logits.f32"), "rb").read()
n = len(raw) // 4
logits = struct.unpack(f"<{n}f", raw[: 4 * n])
m = max(logits)
w = [math.exp(x - m) for x in logits]
s = sum(w)
prob = [x / s for x in w]
first = json.load(open(os.path.join(raw_dir, "first-tokens.json")))["first"]
print(f"dump: {n} logits, prompt of {len(first)} ids ending {first[-3:]} ({vocab[first[-1]]!r})")
order = sorted(range(n), key=lambda i: -prob[i])
print("dump's top tokens at T 1.0 (computed):")
for i in order[:6]:
    print(f"   {i:6d} {vocab.get(i)!r:28} special {i in special!s:5}  logit {logits[i]:9.4f}  p {prob[i]:.6e}")
rest_top = 1.0 - prob[order[0]]
print(f"   mass off the top token: {rest_top:.4e} (computed, f64 softmax of the f32 logits)")

# GPT-2's byte map, as the job decodes a token.
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs, k = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + k)
        k += 1
dec = {chr(c): b for b, c in zip(bs, cs)}


def text(i):
    t = vocab.get(i, "")
    try:
        return bytes(dec[ch] for ch in t).decode("utf-8", "replace")
    except KeyError:
        return t


def keyed(server_form):
    p = {}
    for i, x in enumerate(prob):
        if x > 0:
            kk = "" if (server_form and i in special) else "".join(text(i).split())
            p[kk] = p.get(kk, 0.0) + x
    return p


def observed(name):
    A = json.load(open(os.path.join(raw_dir, f"serve-{name}.json")))["answers"]
    got = {}
    for x in A:
        if x["what"] == "first token" and not x["error"]:
            kk = "".join((x["thinking"] + x["content"]).split())
            got[kk] = got.get(kk, 0) + 1
    return got


def gate(exact, got):
    """The job's chi-square, line for line."""
    N = sum(got.values())
    big = sorted((k for k in exact if exact[k] * N >= 5), key=lambda k: -exact[k])
    e = [exact[k] * N for k in big] + [(1 - sum(exact[k] for k in big)) * N]
    c = [got.get(k, 0) for k in big] + [N - sum(got.get(k, 0) for k in big)]
    x2 = sum((a - b) ** 2 / b for a, b in zip(c, e) if b > 0)
    df = sum(1 for b in e if b > 0) - 1
    return x2, df, list(zip(big + ["(rest)"], c, e))


print()
print("== 1. the gate as the job ran it (job mapping: a special token keyed by its literal text)")
job_map = keyed(False)
for name in ("plain", "h2"):
    got = observed(name)
    x2, df, cells = gate(job_map, got)
    print(f"   {name}: observed keys {got}")
    for key, c, e in cells:
        print(f"      cell {key!r}: observed {c}, expected {e:.6e}")
    print(f"      chi2 {x2:.1f} on {df} df (the job printed 1289654789195.8: equal to 6 digits, the rest is the f64 cancellation 1 - (1 - 1.55e-9), a few ulps of 1)")
top_key = "".join(text(order[0]).split())
print(f"   the top token's key under the job's mapping: {top_key!r}; the server's text for it: '' (special tokens are not written)")
print(f"   so all 2000 answers fall in the pooled rest cell of expected count {2000 * rest_top:.3e}: (2000 - e)^2 / e = {(2000 - 2000 * rest_top) ** 2 / (2000 * rest_top):.4e}")

print()
print("== 2. the same answers against the same dump, server mapping (a special token renders as nothing)")
srv = keyed(True)
p_empty = srv.get("", 0.0)
print(f"   P(empty text) = {p_empty:.12f}; P(non-empty) = {1 - p_empty:.4e} (computed)")
for name in ("plain", "h2"):
    got = observed(name)
    N = sum(got.values())
    k_nonempty = N - got.get("", 0)
    # Probability of k_nonempty or more non-empty answers under the reference (exact binomial tail; k is 0 here).
    tail = 1.0 if k_nonempty == 0 else 1.0 - sum(math.comb(N, j) * (1 - p_empty) ** j * p_empty ** (N - j) for j in range(k_nonempty))
    print(f"   {name}: {N} answers, {got.get('', 0)} empty, {k_nonempty} non-empty; P(at least that many non-empty) = {tail:.6f}; P(all {N} empty) = {p_empty ** N:.6f}: consistent")
print("   the job's own chi-square with the server mapping: the expected cell list holds the one key '' and the rest")
for name in ("plain", "h2"):
    x2, df, cells = gate(srv, observed(name))
    print(f"   {name}: chi2 {x2:.6f} on {df} df against {CRIT_1DF}: {'PASSES' if x2 < CRIT_1DF else 'FAILS'}")

print()
print("== 3. what the repaired test can see at this position (computed, 2,000 answers, 400 trials each, seed 11)")
rng = random.Random(11)


def power(alt_nonempty):
    """Rejection rate of the 1-df test (empty against non-empty) when a share `alt_nonempty` of answers is non-empty."""
    hits = 0
    e1, e0 = 2000 * (1 - p_empty), 2000 * p_empty
    for _ in range(400):
        k = sum(1 for _ in range(2000) if rng.random() < alt_nonempty)
        x2 = (k - e1) ** 2 / e1 + ((2000 - k) - e0) ** 2 / e0 if e1 > 0 else float("inf") if k else 0.0
        hits += x2 >= CRIT_1DF
    return hits / 400


second = order[1]
print(f"   a total variation of 0.03 moved from the top token to the second ({vocab[second]!r}, not special): power {power(0.03 + 1 - p_empty):.2f}")
print("   the same 0.03 moved to another special token (rendered empty): power 0.00, by construction: the test cannot see it")
print(f"   size under the reference: {power(1 - p_empty):.2f}")
print("   reading: the position is degenerate (one token at 1 - 1.55e-9). Any sampler that picks the top token passes;")
print("   the gate checks the role marker and nothing of the sampler's arithmetic. It carries no information on the")
print("   plain sampler nor on h2, in either direction.")
