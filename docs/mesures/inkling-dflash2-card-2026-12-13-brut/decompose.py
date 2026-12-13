"""Decomposition of the inkrun diagnostics of job 6b1e5ef983f78225c4a24b01 (DFlash2 against the head, L40S).

python3 -I decompose.py <this directory> <replay raw directory>, reads inkrun-held.json.gz and the replay's
drafts.json, writes nothing, prints decompose.txt. Python standard library only. Every figure it prints is
*computed* from the per-pass records (pass_log = rows, accepted, verify seconds, drafting seconds) of the timed
rounds 1 to 3.

Cost model: a pass costs V(rows) + D, host time between passes is under 0.01 ms a pass and left out. V is the mean
verify seconds of a pass of that many rows over the HEAD's arms only (s7, auto, auto-copy-gate+head; the plain arm for
1 row; the first step of each generation is a separate constant), V(7) the mean of V(6) and V(8), since no pass of 7
rows ran. D is the drafter's seconds a chain: pooled over every DFlash2 chain for DFlash2. The model is validated by
rebuilding the measured tok/s of the DFlash2 arms from their own rows and the head-fitted V.
"""
import collections
import gzip
import json
import statistics as st
import sys

B, R = sys.argv[1], sys.argv[2]
d = json.load(gzip.open(B + "/inkrun-held.json.gz"))
runs = [r for r in d["runs"] if r["round"] in (1, 2, 3)]
KINDS = ["reasoning", "code", "chat"]


def recs(arm, kind):
    return [r for r in runs if r["arm"] == arm and r["kind"] == kind]


def meas(xs):
    """The bench's figure: per round, tokens over decode seconds summed over the kind's prompts; median of 3."""
    return st.median([sum(r["tokens"] for r in xs if r["round"] == k) / sum(r["decode_s"] for r in xs if r["round"] == k)
                      for k in (1, 2, 3)])


def drafted(xs):
    return [p for r in xs for p in r["pass_log"] if p[3] > 0]


print("== 1. per kind and arm: a pass decomposed (timed rounds, all passes)")
print("kind      arm                      tok/s  tok/pass  ms/pass  verify  drafter  host   rows/pass  drafter ms/chain  chains")
for kind in KINDS:
    for arm in ["plain", "s7", "auto", "df-s7", "df-auto", "df-auto-copy-gate+head"]:
        xs = recs(arm, kind)
        P = sum(len(r["pass_log"]) for r in xs)
        T = sum(r["tokens"] for r in xs)
        Dt = sum(r["decode_s"] for r in xs)
        Vt = sum(p[2] for r in xs for p in r["pass_log"])
        Dr = sum(p[3] for r in xs for p in r["pass_log"])
        nd = len(drafted(xs))
        rows = sum(p[0] for r in xs for p in r["pass_log"])
        print(f"{kind:9s} {arm:24s} {meas(xs):6.2f}  {T / P:6.3f}  {Dt / P * 1e3:7.2f}  {Vt / P * 1e3:6.2f}  {Dr / P * 1e3:6.2f}"
              f"  {(Dt - Vt - Dr) / P * 1e3:5.3f}  {rows / P:6.2f}  {(Dr / nd * 1e3 if nd else 0):8.2f}  {nd:6d}")
    print()

vb = collections.defaultdict(list)
for r in runs:
    if r["arm"] in ("s7", "auto", "auto-copy-gate+head"):
        for (n, a, s, ds) in r["pass_log"]:
            if n >= 2:
                vb[n].append(s)
    if r["arm"] == "plain":
        for (n, a, s, ds) in r["pass_log"]:
            vb[1].append(s)
V = {n: st.mean(v) for n, v in vb.items()}
V[7] = (V[6] + V[8]) / 2
FIRST = st.mean([r["pass_log"][0][2] for r in runs if r["arm"] in ("auto", "auto-copy-gate+head", "df-auto", "df-auto-copy-gate+head")])
DF = [p[3] for r in runs if r["drafter"] == "dflash2" for p in r["pass_log"] if p[3] > 0]
D = st.mean(DF)
print("== 2. verify cost of a pass by rows (head arms; rows 1 = the plain arm), ms")
print("rows " + "  ".join(f"{n}: {V[n] * 1e3:.2f} (n {len(vb.get(n, []))})" for n in sorted(V)))
print(f"first step of an auto generation {FIRST * 1e3:.2f} ms; DFlash2 drafter a chain: mean {D * 1e3:.3f} ms, "
      f"median {st.median(DF) * 1e3:.3f}, min {min(DF) * 1e3:.2f}, max {max(DF) * 1e3:.2f}, n {len(DF)}")
for arm in ("auto", "df-auto"):
    byk = collections.defaultdict(list)
    for r in runs:
        if r["arm"] == arm:
            for (n, a, s, ds) in r["pass_log"]:
                if ds > 0:
                    byk[n - 1].append(ds)
    print(f"{arm:8s} drafter ms a chain by chosen K: " + "  ".join(f"K{k}: {st.mean(v) * 1e3:.2f} (n {len(v)})" for k, v in sorted(byk.items())))
print()

print("== 3. chosen K and the chains accepted whole (a == K), drafted passes of the timed rounds")
for kind in KINDS:
    for arm in ["auto", "df-auto", "s7", "df-s7"]:
        P = drafted(recs(arm, kind))
        h, full = [0] * 8, [0] * 8
        for n, a, s, ds in P:
            h[n - 1] += 1
            full[n - 1] += a == n - 1
        print(f"{kind:9s} {arm:8s} K=1..7 {h[1:]}  whole {full[1:]}  share whole {sum(full) / len(P):.3f}  mean K {sum(n - 1 for n, *_ in P) / len(P):.2f}")
    P = drafted(recs("df-s7", kind))
    print(f"          df-s7 tokens a pass {sum(p[1] + 1 for p in P) / len(P):.3f}; cut at 5 drafts {sum(min(p[1], 5) + 1 for p in P) / len(P):.3f};"
          f" df-auto measured {sum(r['tokens'] for r in recs('df-auto', kind)) / sum(len(r['pass_log']) for r in recs('df-auto', kind)):.3f}")
print()


def model_time(r, Dc, rowsfn=None):
    t = 0.0
    for i, (n, a, s, ds) in enumerate(r["pass_log"]):
        if ds == 0 and n == 1:
            t += FIRST if (i == 0 and r["arm"] != "plain") else V[1]
            continue
        t += V[rowsfn(n, a) if rowsfn else n] + Dc
    return t


def model_rate(xs, Dc, rowsfn=None):
    return st.median([sum(r["tokens"] for r in xs if r["round"] == k) / sum(model_time(r, Dc, rowsfn) for r in xs if r["round"] == k)
                      for k in (1, 2, 3)])


print("== 4. validation of the cost model (V from the head's arms, D pooled over DFlash2)")
for kind in KINDS:
    for arm in ["df-s7", "df-auto", "df-auto-copy-gate+head", "auto", "s7"]:
        xs = recs(arm, kind)
        Dc = D if arm.startswith("df") else st.mean([p[3] for p in drafted(xs)])
        m, p = meas(xs), model_rate(xs, Dc)
        print(f"{kind:9s} {arm:24s} measured {m:7.2f}  model {p:7.2f}  error {100 * (p / m - 1):+.2f} %")
print()

print("== 5. counterfactuals (computed), ratio over the head's auto as measured in the same process")
for kind in KINDS:
    base = meas(recs("auto", kind))
    xs = recs("df-s7", kind)
    print(f"{kind}: head auto {base:.2f} tok/s; df-s7 {meas(xs):.2f}")
    for Dp in (3.0e-3, 2.0e-3):
        v = st.median([sum(r["tokens"] for r in xs if r["round"] == k)
                       / sum(sum(p[2] for p in r["pass_log"]) + Dp * len([p for p in r["pass_log"] if p[3] > 0]) for r in xs if r["round"] == k)
                       for k in (1, 2, 3)])
        print(f"  (i)   7 drafts, measured verify, drafter {Dp * 1e3:.1f} ms: {v:6.2f}  x{v / base:.3f}")
    for tag, fn in (("(ii)  oracle, a = 0 verified as 2 rows", lambda n, a: max(a + 1, 2)),
                    ("      oracle, a = 0 as a plain step", lambda n, a: a + 1)):
        for Dp in (D, 3.0e-3, 2.0e-3):
            v = model_rate(xs, Dp, fn)
            print(f"  {tag}, drafter {Dp * 1e3:.2f} ms: {v:6.2f}  x{v / base:.3f}")
    P = drafted(xs)
    for Dp in (D, 3.8e-3, 3.0e-3, 2.0e-3):
        sw = {K: sum(min(p[1], K) + 1 for p in P) / len(P) / (V[K + 1] + Dp) for K in range(1, 8)}
        best = max(sw, key=sw.get)
        print(f"  fixed K (df-s7 passes cut at K), drafter {Dp * 1e3:.2f} ms: " + " ".join(f"K{K} {sw[K]:.1f}" for K in sw)
              + f"  best K{best} x{sw[best] / base:.3f}")
print()
print("== 6. one K for every kind (cut df-s7 passes), ratio over the head's auto: reasoning / code / chat")
for Dp in (D, 3.8e-3, 3.0e-3, 2.0e-3):
    line = []
    for K in range(1, 8):
        rs = []
        for kind in KINDS:
            P = drafted(recs("df-s7", kind))
            rs.append(sum(min(p[1], K) + 1 for p in P) / len(P) / (V[K + 1] + Dp) / meas(recs("auto", kind)))
        line.append(f"K{K} " + "/".join(f"{x:.3f}" for x in rs))
    print(f"drafter {Dp * 1e3:.2f} ms: " + " | ".join(line))
print()
print("== 7. the same oracle given to the head (s7 passes; drafts needed min(a + 1, 7) at s7's drafter ms / 7)")
for kind in KINDS:
    base = meas(recs("auto", kind))
    P = drafted(recs("s7", kind))
    per = st.mean([p[3] for p in P]) / 7
    L = sum(p[1] + 1 for p in P) / len(P)
    T = sum(V[max(p[1] + 1, 2)] + per * min(p[1] + 1, 7) for p in P) / len(P)
    print(f"{kind:9s} per draft {per * 1e3:.3f} ms, {L:.3f} tokens a pass, {L / T:6.2f} tok/s  x{L / T / base:.3f}")
print()


def walk(dr, seq, p0, K):
    p, out = p0, []
    while p < len(seq) - 1:
        dd, a = dr[p - p0], 0
        while a < K and p + 1 + a < len(seq) and dd[a] == seq[p + 1 + a]:
            a += 1
        out.append(a)
        p += a + 1
    return out


print("== 8. check of the cut: on the replay's drafts, tokens a pass of an exact walk at K against K=7 passes cut at K")
rp = json.load(open(R + "/drafts.json"))
for name in ("dflash2", "head"):
    for kind in KINDS:
        rs = [r for r in rp["rows"] if r["kind"] == kind]
        P7 = [a for r in rs for a in walk(r[name], r["seq"], r["p0"], 7)]
        err = []
        for K in range(1, 8):
            P = [a for r in rs for a in walk(r[name], r["seq"], r["p0"], K)]
            ex = sum(a + 1 for a in P) / len(P)
            err.append(100 * (sum(min(a, K) + 1 for a in P7) / len(P7) / ex - 1))
        print(f"{name:7s} {kind:9s} cut minus exact, % at K=1..7: " + " ".join(f"{e:+.1f}" for e in err))
