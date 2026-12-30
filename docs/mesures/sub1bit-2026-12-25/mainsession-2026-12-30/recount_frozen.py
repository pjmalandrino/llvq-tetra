import numpy as np, os
T = os.path.expanduser("~/llvq-sub1bit-runs/theory10/frozen/")
a, b = np.load(T + "s1.npz"), np.load(T + "s2.npz"); print({k: a[k].shape for k in a.files}); print({k: b[k].shape for k in b.files})
key = [k for k in a.files if a[k].ndim == 5][0]; ids = [str(x) for k in a.files if a[k].ndim == 1 and a[k].dtype.kind == "U" for x in a[k]][:12]; print(key, ids)
def parts(z):
    x = z[key].mean(3).mean(1)                    # panels x windows x 5: nodes have equal weights, positions averaged
    GN, NL, ZT, ZF, ZFr = (x[..., j] for j in range(5))
    return dict(GN=GN, NL=NL, orig=ZF, transport=ZT - ZF, direct=NL - ZT, rest=ZT, resp=NL - ZF, origR=ZFr, respR=NL - ZFr)
R, M = parts(a), parts(b); m = lambda P, t: P[t].mean(1)
r1 = lambda p, x: 1 - ((p - x) ** 2).sum() / (x ** 2).sum(); rr = lambda p, x: np.corrcoef(p, x)[0, 1]; sgn = lambda p, x: int((np.sign(p) == np.sign(x)).sum())
g = np.random.default_rng(20261230); BI = g.integers(0, 16, (4000, 16))
def ci(f, *xs): v = np.array([f(*[x[:, i].mean(1) for x in xs]) for i in BI]); return "[%.2f, %.2f]" % tuple(np.percentile(v, [2.5, 97.5]))
q07 = np.array([d.startswith("q07") for d in ids]); k10 = ~q07
print("real panel means (1e-3): NL / orig / transport / direct")
for i, d in enumerate(ids): print(f"  {d} " + " ".join(f"{1e3*m(R,t)[i]:+7.2f}" for t in ("NL", "orig", "transport", "direct")) + "   map direct %+6.2f" % (1e3 * m(M, "direct")[i]))
def line(tag, f, *xs, k=None):
    kk = slice(None) if k is None else k
    print(f"{tag:46s} {f(*[x.mean(1)[kk] for x in xs]):+.2f} {ci(lambda *v: f(*[w[kk] for w in v]), *xs)}")
for k, tg in ((None, "12"), (k10, "10 without q07")):
    print("--", tg)
    line("x1 R1 direct vs NL, real", r1, R["direct"], R["NL"], k=k); line("   sign", sgn, R["direct"], R["NL"], k=k)
    line("b4 R1 orig vs NL, real", r1, R["orig"], R["NL"], k=k)
    line("   R1 undivided resp vs NL, real", r1, R["resp"], R["NL"], k=k); line("   r", rr, R["resp"], R["NL"], k=k)
    line("m7 R1 map direct vs real direct", r1, M["direct"], R["direct"], k=k); line("   sign", sgn, M["direct"], R["direct"], k=k); line("   r", rr, M["direct"], R["direct"], k=k)
    line("   best scale", lambda p, x: (p * x).sum() / (p * p).sum(), M["direct"], R["direct"], k=k)
    line("b2 R1 map resp vs real resp", r1, M["resp"], R["resp"], k=k); line("b3 sign", sgn, M["resp"], R["resp"], k=k)
    line("b1 count |resp| > |orig|, real", lambda p, x: int((np.abs(p) > np.abs(x)).sum()), R["resp"], R["orig"], k=k)
    line("m6 R1 map orig vs real orig", r1, M["orig"], R["orig"], k=k); line("m9 R1 map transport vs real", r1, M["transport"], R["transport"], k=k)
    line("x2 r orig vs transport, real", rr, R["orig"], R["transport"], k=k)
    line("post: count |direct| > |rest|, real", lambda p, x: int((np.abs(p) > np.abs(x)).sum()), R["direct"], R["rest"], k=k)
    line("post: R1 map direct vs real NL", r1, M["direct"], R["NL"], k=k); line("post: R1 map NL vs real NL", r1, M["NL"], R["NL"], k=k)
rms = lambda v: 1e3 * np.sqrt((v ** 2).mean()); print("rms real: NL %.2f orig %.2f transport %.2f direct %.2f rest %.2f | map direct %.2f rest %.2f" % (tuple(rms(m(R, t)) for t in ("NL", "orig", "transport", "direct", "rest")) + (rms(m(M, "direct")), rms(m(M, "rest")))))
print("Richardson: b2 %.2f m6 %.2f m9 %.2f b1 %d" % (r1(m(M, "respR"), m(R, "respR")), r1(m(M, "origR"), m(R, "origR")), r1(m(M, "NL") - m(M, "direct") - m(M, "origR"), m(R, "NL") - m(R, "direct") - m(R, "origR")), (np.abs(m(R, "respR")) > np.abs(m(R, "origR"))).sum()))
# mine: the contrast itself. C from this morning's array on the same 16 windows
z = np.load(os.path.expanduser("~/llvq-sub1bit-runs/theory10/curv/ra12-A.npz")); assert [str(x) for x in z["ids"]] == ids
C = np.tensordot(np.array([1, -1, -1, 1.]), z["K"][:, :, :16], (0, 1))[..., 0]; A0 = z["A"][:, :16]
print("gap of NL to this morning's on 16 windows: %.1e" % np.abs(np.tensordot(np.full(4, .25), z["O"][:, :, :16, 1], (0, 1)) - R["NL"]).max())
for k, tg in ((None, "12"), (k10, "10")):
    print("-- against the contrast C,", tg)
    line("R1 direct alone vs C", r1, R["direct"], C, k=k); line("R1 GN + direct vs C", r1, R["GN"] + R["direct"], C, k=k); line("R1 A0 + direct vs C", r1, A0 + R["direct"], C, k=k)
    line("R1 A0 + MAP direct vs C (a prediction)", r1, A0 + M["direct"], C, k=k); line("R1 A0 + 1.48 x MAP direct vs C", r1, A0 + 1.48 * M["direct"], C, k=k); line("R1 map C-type (GN+NL of map) vs C", r1, M["GN"] + M["NL"], C, k=k)
sd = R["direct"].std(1, ddof=1) / 4; print("real direct beyond 2 SE:", int((np.abs(m(R, "direct")) > 2 * sd).sum()), "| real rest beyond 2 SE:", int((np.abs(m(R, "rest")) > 2 * R["rest"].std(1, ddof=1) / 4).sum()))
