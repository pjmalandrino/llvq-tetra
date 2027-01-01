"""estimated GPU seconds of old, new and step: group evaluations a node and batch of 4 windows, one rate fitted on the gate's timings (log/gate.log)"""
import json; P = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/"; N = 56; pp = {p["id"]: (p["q"], [g for g in p["alloc"]["ab"] if g not in p["q"].values()]) for p in json.load(open(P + "interact/panels.json"))["panels"]}; qs = json.load(open(P + "derive2/P/quads.json"))["quads"]; pp |= {p["id"]: (p["q"], p["T"]) for p in qs}
def w(q, full):
    """window-group units, 4 windows each: a real step runs 1 group in context, 2 at a gated one (counted 1.1); a predicted or map step 1.3 (one group and a product); a backward 3 times a forward"""
    prs = [tuple(sorted((q[x], q[y]))) for x, y in ("ab", "ac", "db", "dc")]; k0 = min(q.values()); lo = min(k for _, k in prs); S = {j: max(k for i, k in prs if i == j) for j, _ in prs}; fw = sum(b - j for j, b in S.items()); u = (N - 1) * 1.1 + (N - lo) * 3 * 1.1 + 2 * fw * 1.1 + 8
    if full: u += 2 * (N - k0) + (N - lo) * 3 * 1.3 + 2 * 2 * fw * 1.3 + (N - 1) * 1.3 + (N - lo) * 3 * 1.3 + 2 * fw * 1.3 + 8
    return u
import sys; a, b, c = map(float, sys.argv[1:4]); r = a / w(pp["q17s"][0], True); print(f"rate from q17s, 7 columns: {r:.4f} s a unit; predicted for E and RR alone: q15s {r * w(pp['q15s'][0], False):.1f} s (measured {b}), q11s {r * w(pp['q11s'][0], False):.1f} s (measured {c})")
O = ["q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]; S = ["q13s", "q14s", "n00", "n08", "n16", "n20"]
for n, L, nb in (("old", O, 4), ("new", [q["id"] for q in qs], 4), ("step", S, 2)): print(n, f"{r * sum(w(pp[i][0], True) for i in L) * 4 * nb:.0f} s", {i: round(r * w(pp[i][0], True), 1) for i in L})
