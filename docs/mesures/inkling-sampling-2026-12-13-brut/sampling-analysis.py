"""sampling-analysis.py DIR: the computed readings of docs/mesures/inkling-sampling-2026-12-13.txt.

Reads the job's raw files in DIR (serve-*.json, server-*.log, inkrun-held.json, summary.txt) with the Python standard
library only, and prints sampling-analysis.txt. Every figure it prints is *computed* from *measured* records."""
import json, math, os, random, re, statistics, sys

o = sys.argv[1]
med = statistics.median
NAMES = ("plain", "head", "dflash2")
KINDS = ("reasoning", "code", "chat", "edit")
TEMPS = (1.0, 0.7)
S = {n: json.load(open(os.path.join(o, f"serve-{n}.json"))) for n in NAMES}
A = {n: S[n]["answers"] for n in NAMES}
LINE = re.compile(r"llvq: (plain|speculative) sampling: (\d+) (?:picks|tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, (\d+) accepted, copies (\d+) of (\d+)),.*?mean ln p (-?[\d.]+|NaN|-?inf) over (\d+) tokens")
info = {}
for n in NAMES:
    L = [m.groups() for m in (LINE.search(l) for l in open(os.path.join(o, f"server-{n}.log"), errors="replace")) if m]
    idx = S[n]["sampled"]
    assert len(L) == len(idx), (n, len(L), len(idx))
    for i, g in zip(idx, L):
        info[(n, i)] = g


def rate(n, temp, kind, r):
    xs = [x for x in A[n] if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and x["round"] == r]
    return sum(x["eval_count"] for x in xs) / (sum(x["eval_duration"] for x in xs) / 1e9)


print("== 1. the servers, recomputed: tok/s a round (rounds 1 to 3), and DFlash2 over the head round by round")
for temp in TEMPS:
    for kind in KINDS:
        rp = [rate("plain", temp, kind, r) for r in (1, 2, 3)]
        rh = [rate("head", temp, kind, r) for r in (1, 2, 3)]
        rd = [rate("dflash2", temp, kind, r) for r in (1, 2, 3)]
        dh = [d / h for d, h in zip(rd, rh)]
        sep = "separated" if min(rd) > max(rh) or max(rd) < min(rh) else "overlap"
        print(f"   T {temp} {kind:9s} plain {med(rp):7.2f} [{min(rp):.2f}, {max(rp):.2f}]  head {med(rh):7.2f} "
              f"[{min(rh):.2f}, {max(rh):.2f}]  dflash2 {med(rd):7.2f} [{min(rd):.2f}, {max(rd):.2f}]  "
              f"tok/s ranges {sep}; dflash2/head x{med(dh):.3f} [{min(dh):.3f}, {max(dh):.3f}]")

print("== 2. answer lengths of the timed sampled set (rounds 0 to 3): eval_count, and answers that stopped before the cap")
for n in NAMES:
    for temp in TEMPS:
        for kind in KINDS:
            xs = [x for x in A[n] if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind]
            stop = sum(1 for x in xs if x["done_reason"] != "length")
            print(f"   {n:7s} T {temp} {kind:9s} {len(xs)} answers, tokens {min(x['eval_count'] for x in xs)} to "
                  f"{max(x['eval_count'] for x in xs)}, {stop} stopped before the cap")

print("== 3. the sampled passes from the server logs (rounds 0 to 3): drafts verified a pass, ms a pass")
SP = {}
for n in ("head", "dflash2"):
    for temp in TEMPS:
        for kind in KINDS:
            g = [(x, info[(n, i)]) for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind]
            tok = sum(int(y[1]) for _, y in g)
            passes = sum(int(y[2]) for _, y in g)
            ver = sum(int(y[3]) for _, y in g)
            acc = sum(int(y[4]) for _, y in g)
            cp = sum(int(y[5]) for _, y in g)
            ms = sum(x["eval_duration"] for x, _ in g) / 1e6
            SP[(n, temp, kind)] = dict(n=(tok - len(g)) / passes, d=ver / passes, a=acc / ver, ms=ms / passes, cp=cp / passes)
            print(f"   {n:7s} T {temp} {kind:9s} {passes:5d} passes, {(tok - len(g)) / passes:.3f} tokens a pass, "
                  f"{ver / passes:.3f} drafts verified a pass, {acc / ver:.3f} of drafts accepted, "
                  f"{ms / passes:.2f} ms a pass, {ms / (tok - len(g)):.3f} ms a token")
print("   same, on the one prompt a kind inkrun ran (gsm8k-test-0004, mtbench-123, mtbench-084), rounds 0 to 3")
SP1 = {}
ONE = {"reasoning": "gsm8k-test-0004", "code": "mtbench-123", "chat": "mtbench-084"}
for n in ("head", "dflash2"):
    for temp in TEMPS:
        for kind, pid in ONE.items():
            g = [(x, info[(n, i)]) for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and x["id"] == pid]
            tok = sum(int(y[1]) for _, y in g)
            passes = sum(int(y[2]) for _, y in g)
            ver = sum(int(y[3]) for _, y in g)
            ms = sum(x["eval_duration"] for x, _ in g) / 1e6
            SP1[(n, temp, kind)] = dict(n=(tok - len(g)) / passes, d=ver / passes, ms=ms / passes)
            print(f"   {n:7s} T {temp} {kind:9s} {pid:16s} {(tok - len(g)) / passes:.3f} tokens a pass, "
                  f"{ver / passes:.3f} drafts a pass, {ms / passes:.2f} ms a pass")

print("== 4. the greedy passes of inkrun in the server's form (this job, timed round 1, one prompt a kind)")
I = json.load(open(os.path.join(o, "inkrun-held.json")))
GP = {}
for arm, n in (("auto-copy-gate+head", "head"), ("df-auto-copy-gate+head", "dflash2"), ("plain", "plain")):
    for x in I["runs"]:
        if x["round"] == 1 and x["arm"] == arm:
            ms = x["decode_s"] * 1e3
            GP[(n, x["kind"])] = dict(n=(x["tokens"] - 1) / x["passes"], d=x["drafted"] / x["passes"], ms=ms / x["passes"],
                                      draft_ms=x["draft_s"] * 1e3 / x["passes"], tps=x["tok_per_s"], chosen=x["chosen"])
            print(f"   {n:7s} {x['kind']:9s} {x['id']:16s} {x['tok_per_s']:7.2f} tok/s, {x['passes']} passes, "
                  f"{(x['tokens'] - 1) / x['passes']:.3f} tokens a pass, {x['drafted'] / x['passes']:.3f} drafts a pass, "
                  f"{x['accepted'] / max(1, x['drafted']):.3f} accepted, {ms / x['passes']:.2f} ms a pass "
                  f"(drafting {x['draft_s'] * 1e3 / x['passes']:.2f}), drafts chosen {x['chosen']}")

print("== 5. sampled against greedy, the same prompt, the same drafter: tokens a pass and ms a pass")
print("   (greedy: inkrun round 1; sampled: the server, rounds 0 to 3; ratio sampled over greedy)")
for n in ("head", "dflash2"):
    for temp in TEMPS:
        for kind in ONE:
            s, g = SP1[(n, temp, kind)], GP[(n, kind)]
            print(f"   {n:7s} T {temp} {kind:9s} tokens a pass {g['n']:.3f} -> {s['n']:.3f} (x{s['n'] / g['n']:.3f}), "
                  f"drafts a pass {g['d']:.3f} -> {s['d']:.3f}, ms a pass {g['ms']:.2f} -> {s['ms']:.2f} "
                  f"({s['ms'] - g['ms']:+.2f} ms), tok/s x{(s['n'] / s['ms']) / (g['n'] / g['ms']):.3f}")

print("== 6. against the greedy servers of the rows job (s2, 144.20 / 102.61 / 95.42 / 193.93), head at T 1.0")
S2 = {"reasoning": 144.20, "code": 102.61, "chat": 95.42, "edit": 193.93}
S1 = {"reasoning": 139.45, "code": 100.68, "chat": 93.84, "edit": 183.12}
summary = open(os.path.join(o, "summary.txt")).read()
for n in ("head", "dflash2"):
    for temp in TEMPS:
        for kind in KINDS:
            rs = med([rate(n, temp, kind, r) for r in (1, 2, 3)])
            print(f"   {n:7s} T {temp} {kind:9s} sampled {rs:7.2f} over greedy s2 {S2[kind]:7.2f}: x{rs / S2[kind]:.3f}; "
                  f"over s1 (pick on the host) {S1[kind]:7.2f}: x{rs / S1[kind]:.3f}")
print("   the plain servers: sampled over the rows job's greedy plain (78.60 / 78.89 / 78.87 / 73.41)")
P0 = {"reasoning": 78.60, "code": 78.89, "chat": 78.87, "edit": 73.41}
for temp in TEMPS:
    print("   T", temp, "  ".join(f"{k} x{med([rate('plain', temp, k, r) for r in (1, 2, 3)]) / P0[k]:.3f}" for k in KINDS))

print("== 7. quality gate 2, the distribution set: its cells, and the bias it can see")
cells = {}
for n in NAMES:
    c = {}
    for x in A[n]:
        if x["what"] == "distribution":
            t = x["thinking"] + "|" + x["content"]
            c[t] = c.get(t, 0) + 1
    cells[n] = c
    print(f"   {n:7s} " + ", ".join(f"{t!r} {k}" for t, k in sorted(c.items(), key=lambda kv: -kv[1])))


def chi2(a, b):
    na, nb = sum(a), sum(b)
    x = 0.0
    for ca, cb in zip(a, b):
        tot = ca + cb
        if tot == 0:
            continue
        for c, nn in ((ca, na), (cb, nb)):
            e = tot * nn / (na + nb)
            x += (c - e) ** 2 / e
    return x


pl = cells["plain"]
top = sorted(pl.items(), key=lambda kv: -kv[1])
p0 = [top[0][1] / 300, top[1][1] / 300, 1 - (top[0][1] + top[1][1]) / 300]
print(f"   the plain server's shares: first text {p0[0]:.3f}, second {p0[1]:.3f}, the rest {p0[2]:.3f}")
rng = random.Random(0)
K = 14.1


def draw(p, n):
    c = [0] * len(p)
    for _ in range(n):
        u, s = rng.random(), 0.0
        for j, q in enumerate(p):
            s += q
            if u < s:
                c[j] += 1
                break
        else:
            c[-1] += 1
    return c


for f in (1.0, 1.5, 2.0, 2.5, 3.0):
    q = [p0[0] - (f - 1) * p0[1], f * p0[1], p0[2]]
    hit = sum(1 for _ in range(2000) if chi2(draw(p0, 300), draw(q, 300)) > K)
    print(f"   second text's share x{f:.1f} ({p0[1]:.3f} -> {q[1]:.3f}), taken from the first: the gate fails in "
          f"{hit / 2000:.3f} of 2,000 simulated jobs")

print("== 8. ms a pass against drafts verified a pass, a least-squares line per drafter (reasoning, code, chat)")
print("   (sampled: the server, both temperatures, 6 points; greedy: inkrun round 1, 3 points; edit left out: copies)")


def fit(pts):
    mx = statistics.mean(p[0] for p in pts)
    my = statistics.mean(p[1] for p in pts)
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return my - b * mx, b


for n in ("head", "dflash2"):
    gs = [(GP[(n, k)]["d"], GP[(n, k)]["ms"]) for k in ONE]
    ss = [(SP[(n, t, k)]["d"], SP[(n, t, k)]["ms"]) for t in TEMPS for k in ONE]
    ga, gb = fit(gs)
    sa, sb = fit(ss)
    print(f"   {n:7s} greedy {ga:.2f} ms + {gb:.2f} ms a draft; sampled {sa:.2f} ms + {sb:.2f} ms a draft; "
          f"the sampled pass costs {sa - ga:+.2f} ms more at no draft and {sb - gb:+.2f} ms more a draft")
    for x, y in ss:
        print(f"      sampled point {x:.3f} drafts, {y:.2f} ms, line {sa + sb * x:.2f}")

print("== 9. the gap to greedy on one prompt a kind, in two factors (inkrun greedy round 1 against the server sampled)")
print("   tokens: sampled over greedy tokens a pass; pass: greedy ms a pass over sampled ms a pass;")
print("   extra: sampled ms a pass less the greedy line of section 8 at the sampled drafts a pass")
for n in ("head", "dflash2"):
    gs = [(GP[(n, k)]["d"], GP[(n, k)]["ms"]) for k in ONE]
    ga, gb = fit(gs)
    for temp in TEMPS:
        for kind in ONE:
            s, g = SP1[(n, temp, kind)], GP[(n, kind)]
            line = ga + gb * s["d"]
            print(f"   {n:7s} T {temp} {kind:9s} tokens x{s['n'] / g['n']:.3f}  pass x{g['ms'] / s['ms']:.3f}  "
                  f"product x{(s['n'] / g['n']) * (g['ms'] / s['ms']):.3f}  extra {s['ms'] - line:+.2f} ms at "
                  f"{s['d']:.2f} drafts (greedy line {line:.2f} ms)")
