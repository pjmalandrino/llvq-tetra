"""analysis.py DIR SAMPLING_DIR: the computed readings of docs/mesures/inkling-headq-2026-12-13.txt.

DIR is this job's raw directory (job 6b1f0229cc12545d65671610), SAMPLING_DIR the sampling job's
(inkling-sampling-2026-12-13-brut, job 6b1e8e1783f78225c4a28c6d). Python standard library only. Every figure it
prints is *computed* from *measured* records: serve-*.json (the client's answers) and server-*.log (one sampled line,
one phase line and one rows line an answered sampled request, in order).
"""
import json
import os
import re
import statistics
import sys

o, so = sys.argv[1], sys.argv[2]
med = statistics.median
KINDS = ("reasoning", "code", "chat", "edit")
TEMPS = (1.0, 0.7)
LINE = re.compile(r"llvq: (plain|speculative) sampling: (\d+) (?:picks|tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, (\d+) accepted, copies (\d+) of (\d+)),.*?mean ln p (-?[\d.]+|NaN|-?inf) over (\d+) tokens")
PH = re.compile(r"llvq: sampled phases: (\d+) passes, ms draft forward ([\d.-]+), draft q ([\d.-]+), rows read ([\d.-]+), accept ([\d.-]+), residual ([\d.-]+), rest ([\d.-]+)")
RW = re.compile(r"llvq: sampled rows: tests decided on the card (\d+) accepted (\d+) rejected, straddled (\d+), on the host (\d+)")


def load(d, n, phases):
    s = json.load(open(os.path.join(d, f"serve-{n}.json")))
    A = s["answers"]
    lines = open(os.path.join(d, f"server-{n}.log"), errors="replace").read().splitlines()
    L = [m.groups() for m in (LINE.search(x) for x in lines) if m]
    idx = [i for i in s["sampled"] if not A[i].get("error")]
    assert len(L) == len(idx), (n, len(L), len(idx))
    info = dict(zip(idx, L))
    ph = {}
    if phases:
        P = [m.groups() for m in (PH.search(x) for x in lines) if m]
        R = [m.groups() for m in (RW.search(x) for x in lines) if m]
        assert len(P) == len(idx) and len(R) == len(idx), (n, len(P), len(R), len(idx))
        ph = {i: (p, r) for i, p, r in zip(idx, P, R)}
    return A, info, ph


ARMS = {n: load(o, n, n != "plain") for n in ("plain", "h0", "h1", "h2")}
SAMP = {n: load(so, n, False) for n in ("plain", "head")}


def rate(A, temp, kind, r):
    xs = [x for x in A if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and x["round"] == r]
    return sum(x["eval_count"] for x in xs) / (sum(x["eval_duration"] for x in xs) / 1e9)


def rounds(A, temp, kind):
    return [rate(A, temp, kind, r) for r in (1, 2, 3)]


def fmt(v):
    return f"{med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]"


def ratio(a, b):
    q = [x / y for x, y in zip(a, b)]
    return f"x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]"


print("== 1. tok/s, eval_count over eval_duration summed over a kind's prompts a round, median of rounds 1 to 3 [range]")
for temp in TEMPS:
    for kind in KINDS:
        r = {n: rounds(ARMS[n][0], temp, kind) for n in ARMS}
        print(f"   T {temp} {kind:9s} " + "  ".join(f"{n} {fmt(r[n])}" for n in ARMS))
        print(f"   {'':15s} h0/plain {ratio(r['h0'], r['plain'])}  h1/h0 {ratio(r['h1'], r['h0'])}  "
              f"h2/h1 {ratio(r['h2'], r['h1'])}  h2/h0 {ratio(r['h2'], r['h0'])}")

print("== 2. keep rule at T 1.0 (x1.03 on reasoning, x0.99 on every kind), read on the medians of section 1")
for lever, a, b in (("head q on the card", "h1", "h0"), ("rows p on the card", "h2", "h1")):
    q = {k: med([x / y for x, y in zip(rounds(ARMS[a][0], 1.0, k), rounds(ARMS[b][0], 1.0, k))]) for k in KINDS}
    ok = q["reasoning"] >= 1.03 and all(v >= 0.99 for v in q.values())
    print(f"   {lever} ({a}/{b}): " + ", ".join(f"{k} x{v:.3f}" for k, v in q.items()) + f": {'passes' if ok else 'does not pass'} the speed bar")


def passes(A, info, temp, kind, rr=(0, 1, 2, 3)):
    g = [(x, info[i]) for i, x in enumerate(A) if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and x["round"] in rr]
    tok = sum(int(y[1]) for _, y in g)
    p = sum(int(y[2]) for _, y in g)
    ver = sum(int(y[3]) for _, y in g)
    acc = sum(int(y[4]) for _, y in g)
    ck, cv = sum(int(y[5]) for _, y in g), sum(int(y[6]) for _, y in g)
    ms = sum(x["eval_duration"] for x, _ in g) / 1e6
    return dict(answers=len(g), passes=p, n=(tok - len(g)) / p, d=ver / p, acc=acc / p, keep=acc / ver if ver else 0.0,
                ck=ck, cv=cv, ms=ms / p, head_d=(ver - cv) / p, rows=(acc + p) / p)


print("== 3. the passes, every sampled timed answer, rounds 0 to 3 (server log; tokens a pass counts the first token")
print("   out, as the sampling job's analysis does; rows a pass = accepted + 1, the rows a pass reads when it drafts)")
for temp in TEMPS:
    for kind in KINDS:
        for n, (A, info) in (("head(samp)", SAMP["head"][:2]), ("h0", ARMS["h0"][:2]), ("h1", ARMS["h1"][:2]), ("h2", ARMS["h2"][:2])):
            s = passes(A, info, temp, kind)
            print(f"   T {temp} {kind:9s} {n:10s} {s['passes']:5d} passes, {s['n']:.3f} tokens a pass, {s['d']:.3f} drafts "
                  f"verified a pass ({s['head_d']:.3f} head, copies {s['ck']} kept of {s['cv']}), {s['keep']:.3f} kept, "
                  f"{s['rows']:.3f} rows a pass, {s['ms']:.2f} ms a pass")

print("== 4. the phases, ms a pass, rounds 0 to 3 (host timers, server log), and the rows read per row")
for n in ("h0", "h1", "h2"):
    A, info, ph = ARMS[n]
    for temp in TEMPS:
        for kind in KINDS:
            ids = [i for i, x in enumerate(A) if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind]
            P = sum(int(ph[i][0][0]) for i in ids)
            col = [sum(float(ph[i][0][k]) for i in ids) / P for k in range(1, 7)]
            acc = sum(int(info[i][4]) for i in ids)
            print(f"   {n} T {temp} {kind:9s} {P:4d} passes: draft forward {col[0]:.2f}, draft q {col[1]:.2f}, rows read "
                  f"{col[2]:.2f}, accept {col[3]:.2f}, residual {col[4]:.2f}, rest {col[5]:.2f}; rows read per row "
                  f"(accepted + passes) {col[2] * P / (acc + P):.3f} ms; share of the pass {col[2] / sum(col):.3f}")

print("== 5. h0 (fixed cost table) against the sampling job's head server (wall-clock prices), the same prompts and")
print("   seeds (plain identical in both jobs, gate 6), T 1.0; a cross-job reading, reported and not ruled")
for temp in TEMPS:
    for kind in KINDS:
        rh, r0 = rounds(SAMP["head"][0], temp, kind), rounds(ARMS["h0"][0], temp, kind)
        rp_s, rp_h = rounds(SAMP["plain"][0], temp, kind), rounds(ARMS["plain"][0], temp, kind)
        a, b = passes(*SAMP["head"][:2], temp, kind), passes(*ARMS["h0"][:2], temp, kind)
        print(f"   T {temp} {kind:9s} tok/s head {fmt(rh)} -> h0 {fmt(r0)} (x{med(r0) / med(rh):.3f}; plain "
              f"{med(rp_s):.2f} -> {med(rp_h):.2f}); passes {a['passes']} -> {b['passes']}, tokens a pass {a['n']:.3f} -> "
              f"{b['n']:.3f}, drafts a pass {a['d']:.3f} -> {b['d']:.3f} (head {a['head_d']:.3f} -> {b['head_d']:.3f}), "
              f"copies {a['ck']}/{a['cv']} -> {b['ck']}/{b['cv']}, kept {a['keep']:.3f} -> {b['keep']:.3f}, ms a pass "
              f"{a['ms']:.2f} -> {b['ms']:.2f}")

print("== 6. the edit at T 1.0 round by round (the kind whose median moved most): tok/s and the passes of each round")
for n, (A, info) in (("head(samp)", SAMP["head"][:2]), ("h0", ARMS["h0"][:2])):
    for r in (0, 1, 2, 3):
        s = passes(A, info, 1.0, "edit", (r,))
        print(f"   {n:10s} round {r}: {rate(A, 1.0, 'edit', r):7.2f} tok/s, {s['passes']} passes, {s['n']:.3f} tokens a pass, "
              f"{s['d']:.3f} drafts a pass, copies {s['ck']} kept of {s['cv']}, {s['ms']:.2f} ms a pass")

print("== 7. the drafts of h0 and h1, answer for answer: same text, same passes")
A0, I0, _ = ARMS["h0"]
A1, I1, _ = ARMS["h1"]
key = lambda x: (x["round"], x["id"], x["what"], x["temp"], x["top_p"], x["seed"])
K1 = {key(x): i for i, x in enumerate(A1)}
same_text = same_log = shared = 0
for i, x in enumerate(A0):
    if x["what"] == "first token" or key(x) not in K1:
        continue
    j = K1[key(x)]
    y = A1[j]
    shared += 1
    same_text += (x["content"], x["thinking"], x["eval_count"]) == (y["content"], y["thinking"], y["eval_count"])
    if i in I0 and j in I1:
        same_log += I0[i][1:8] == I1[j][1:8]
print(f"   {shared} shared answers, {same_text} with the same text and eval_count; of the sampled ones with a log line, "
      f"{same_log} with the same tokens, passes, drafts, accepted and copies")

print("== 8. what the 'rows read' timer holds: a row's transfer, or the wait for the rows pass on the device")
print("   (the phase timers are host clocks: device work queued before a read back lands in that read, decode/phases.rs)")


def phase_cols(n, temp, kind):
    A, info, ph = ARMS[n]
    ids = [i for i, x in enumerate(A) if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind]
    P = sum(int(ph[i][0][0]) for i in ids)
    col = [sum(float(ph[i][0][k]) for i in ids) / P for k in range(1, 7)]
    acc = sum(int(info[i][4]) for i in ids) / P
    ver = sum(int(info[i][3]) for i in ids) / P
    return col, acc, ver, sum(col)


print("   a. h2 against h1 at T 1.0: the same passes and drafts (section 3); h1 reads accepted + 1 rows a drafting pass,")
print("      h2 reads the statistics of every drafted row in one launch and one row (the rejection's or the final draw's)")
for kind in KINDS:
    c1, acc, _, t1 = phase_cols("h1", 1.0, kind)
    c2, _, _, t2 = phase_cols("h2", 1.0, kind)
    print(f"      {kind:9s} rows read h1 {c1[2]:.2f} ms, h2 {c2[2]:.2f} ms ({c2[2] - c1[2]:+.2f}) for about {acc:.2f} fewer rows "
          f"read a pass; accept {c1[3]:.2f} -> {c2[3]:.2f}; the pass {t1:.2f} -> {t2:.2f} ms ({t2 - t1:+.2f})")
print("   b. h0 at T 1.0: rows read a pass against rows read a pass (accepted + 1), across the four kinds")
pts = []
for kind in KINDS:
    c, acc, _, _ = phase_cols("h0", 1.0, kind)
    pts.append((acc + 1, c[2]))
    print(f"      {kind:9s} {acc + 1:.3f} rows, {c[2]:.2f} ms")
mx, my = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
sl = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
print(f"      least squares: {my - sl * mx:+.2f} ms + {sl:.2f} ms a row (a 0.8 MB row over PCIe 4 is about 0.03 to 0.16 ms)")
print("   c. the sampled pass over the greedy pass at the same drafts, the sampling journal's greedy line 15.22 ms + 2.99 ms a")
print("      draft (inkrun, 3 points, cross-job, *estimated*); edit left out as the line was fitted without it")
for n in ("h0", "h1", "h2"):
    for kind in ("reasoning", "code", "chat"):
        c, acc, ver, tot = phase_cols(n, 1.0, kind)
        s = passes(*ARMS[n][:2], 1.0, kind)
        g = 15.22 + 2.99 * ver
        print(f"      {n} {kind:9s} {ver:.3f} drafts a pass: sampled {s['ms']:.2f} ms, greedy line {g:.2f}, excess {s['ms'] - g:+.2f} ms "
              f"(x{s['ms'] / g:.3f}); host phases draft q + accept + residual {c[1] + c[3] + c[4]:.2f} ms")
