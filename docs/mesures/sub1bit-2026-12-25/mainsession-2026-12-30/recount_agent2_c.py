import numpy as np, os, csv
T = os.path.expanduser("~/llvq-sub1bit-runs/theory10/frozen/")
a, b = np.load(T + "s1.npz"), np.load(T + "s2.npz")
ids = [str(x) for x in a["ids"]]
def parts(z):
    x = z["O"].mean(3).mean(1); GN, NL, ZT, ZF, ZFr = (x[..., j] for j in range(5))
    return dict(GN=GN, NL=NL, direct=NL - ZT, rest=ZT)
R, M = parts(a), parts(b)
z = np.load(os.path.expanduser("~/llvq-sub1bit-runs/theory10/curv/ra12-A.npz")); assert [str(x) for x in z["ids"]] == ids
C = np.tensordot(np.array([1, -1, -1, 1.]), z["K"][:, :, :16], (0, 1))[..., 0]; A0 = z["A"][:, :16]
r1 = lambda p, x: 1 - ((p - x) ** 2).sum() / (x ** 2).sum()
g = np.random.default_rng(20261230); BI = g.integers(0, 16, (4000, 16))
q07 = np.array([d.startswith("q07") for d in ids]); k10 = ~q07
quad = np.array([d[:3] for d in ids]); Q = sorted(set(quad)); print("quadruplets", Q, len(Q))
def ci(f, xs, kk):
    v = np.array([f(*[x[:, i].mean(1)[kk] for x in xs]) for i in BI]); return np.percentile(v, [2.5, 97.5]), v
def line(tag, f, *xs, kk=slice(None)):
    c, _ = ci(f, xs, kk); print(f"{tag:52s} {f(*[x.mean(1)[kk] for x in xs]):+.3f} [{c[0]:+.2f}, {c[1]:+.2f}]")
for kk, tg in ((slice(None), "12 panels"), (k10, "10 without q07")):
    print("--", tg, "against C of this morning's arrays, 16 windows")
    line("map whole (GN + NL of the map)", r1, M["GN"] + M["NL"], C, kk=kk)
    line("map GN + map direct (a prediction)", r1, M["GN"] + M["direct"], C, kk=kk)
    line("real GN + map direct (diagnostic)", r1, R["GN"] + M["direct"], C, kk=kk)
    line("map GN + real direct (diagnostic)", r1, M["GN"] + R["direct"], C, kk=kk)
    line("real GN + real direct (diagnostic)", r1, R["GN"] + R["direct"], C, kk=kk)
    line("map GN against real GN", r1, M["GN"], R["GN"], kk=kk)
    line("map rest against real rest", r1, M["rest"], R["rest"], kk=kk)
    f = lambda mg, md, mn, c: r1(mg + md, c) - r1(mg + mn, c)
    c, v = ci(f, (M["GN"], M["direct"], M["NL"], C), kk); print(f"{'paired: (map GN + map direct) minus map whole':52s} {f(*[x.mean(1)[kk] for x in (M['GN'], M['direct'], M['NL'], C)]):+.3f} [{c[0]:+.2f}, {c[1]:+.2f}] share > 0: {(v > 0).mean():.2f}")
# the scale 1.48, leave one quadruplet out
md, rd = M["direct"].mean(1), R["direct"].mean(1); sc = lambda p, x: (p * x).sum() / (p * p).sum()
print("-- scale of the map's direct part"); print("raw R1 %.3f | scale fit on all %.3f -> R1 %.3f" % (r1(md, rd), sc(md, rd), r1(sc(md, rd) * md, rd)))
pred = np.zeros(12); ss = {}
for q in Q:
    o = quad == q; s = sc(md[~o], rd[~o]); ss[q] = round(float(s), 2); pred[o] = s * md[o]
print("leave one quadruplet out: R1 %.3f | scales %s | range %.2f to %.2f" % (r1(pred, rd), ss, min(ss.values()), max(ss.values())))
# bracket by quadruplet (clusters keep their contexts together), crossed with windows
gq = np.random.default_rng(7); qi = [np.where(quad == q)[0] for q in Q]
def cl(f, *xs, n=4000):
    out = []
    for _ in range(n):
        pick = np.concatenate([qi[j] for j in gq.integers(0, len(Q), len(Q))]); w = gq.integers(0, 16, 16)
        out.append(f(*[x[pick][:, w].mean(1) for x in xs]))
    return np.percentile(out, [2.5, 97.5])
print("-- brackets resampling quadruplets AND windows (10 clusters)")
for tag, f, xs in (("x1 real direct against NL", r1, (R["direct"], R["NL"])), ("m7 map direct against real direct", r1, (M["direct"], R["direct"])),
                   ("m7 sign share", lambda p, x: (np.sign(p) == np.sign(x)).mean(), (M["direct"], R["direct"])),
                   ("map whole against C", r1, (M["GN"] + M["NL"], C)), ("map GN + map direct against C", r1, (M["GN"] + M["direct"], C)),
                   ("map GN + real direct against C", r1, (M["GN"] + R["direct"], C)), ("best scale", sc, (M["direct"], R["direct"]))):
    c = cl(f, *xs); print(f"{tag:52s} {f(*[x.mean(1) for x in xs]):+.3f} [{c[0]:+.2f}, {c[1]:+.2f}]")
# AutoQuant rows agent 2 quotes
rows = {r["name"]: r for r in csv.DictReader(open(os.path.expanduser("~/llvq-sub1bit-runs/autoquant/d/run0/table.csv")))}
print("-- AutoQuant table, names holding 'mid'"); 
for n, r in rows.items():
    if "mid" in n or n.startswith("ref/") or "hand" in n: print(f"{n:34s} MB {int(r['bytes'])/1e6:7.1f} kl {float(r['kl']):.4f} top1 {float(r['top1']):.2f} ppl {float(r['ppl']):.2f} sel {float(r['selection_s']):.0f}")
