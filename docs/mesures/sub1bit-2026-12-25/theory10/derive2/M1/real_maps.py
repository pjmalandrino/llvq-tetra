"""POST HOC, CPU. Symmetric part of the fitted response maps A (E ~ F A, clean stream, train windows, ridge .01), theory panels (.5 b/w container, 55 groups) and AutoQuant pilot; then the 12 panels of frozen/s1.npz (terms already on disk, no text read)."""
import json, numpy as np, torch
torch.set_num_threads(3); T10 = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/"; Q = "/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/d/run0/maps.pt"
def desc(A):
    A = A.double(); S, K = (A + A.T) / 2, (A - A.T) / 2; l = torch.linalg.eigvalsh(S); t = A.pow(2).sum(); D = len(A); n = l.clamp(max=0).pow(2).sum(); p = l.clamp(min=0).pow(2).sum(); tr = l.sum()
    w = torch.linalg.eigvals(A)
    return [float(x) for x in (n / t, p / t, K.pow(2).sum() / t, tr / D, (t / D).sqrt(), tr ** 2 / D / t, (l < 0).double().mean(), l.min(), l.max(), w.real.min(), w.real.max(), (w.real < 0).double().mean())]
CO = ["neg", "pos", "skew", "trace/D", "|A|/rtD", "iso", "frac<0", "lmin", "lmax", "Re min", "Re max", "Re<0"]
m = torch.load(T10 + "interact/maps-A.pt", map_location="cpu"); TA = np.array([desc(a) for a in m["A"]]); g = np.arange(1, 56); md = lambda x: np.array2string(np.median(x, 0), precision=3, suppress_small=True)
print("random Gaussian matrix, D 1024:", np.round(desc(torch.randn(1024, 1024)), 3)); print(CO)
print("theory maps (.5 b/w), medians: MLP", md(TA[g % 2 == 1]), "\n  attention", md(TA[g % 2 == 0])); print("  groups with neg > pos:", int((TA[:, 0] > TA[:, 1]).sum()), "of 55; min and max neg share", TA[:, 0].min().round(3), TA[:, 0].max().round(3))
for k in g: print("  group", k, "MLP " if k % 2 else "attn", np.round(TA[k - 1], 3), "s", round(float(m["s"][k - 1]), 3))
P = torch.load(Q, map_location="cpu"); print("pilot maps:", type(P), len(P), P[0].shape); PA = np.array([desc(a) if a.abs().sum() > 0 else [np.nan] * 12 for a in P]); ok = ~np.isnan(PA[:, 0]); i = np.arange(len(P)); print("pilot, nonzero", ok.sum(), "\n  even index", md(PA[ok & (i % 2 == 0)]), "\n  odd index ", md(PA[ok & (i % 2 == 1)])); print("  neg > pos:", int((PA[ok, 0] > PA[ok, 1]).sum()), "of", int(ok.sum()))
np.savez("real_maps.npz", theory=TA, pilot=PA, cols=CO)
# 12 panels
z = np.load(T10 + "frozen/s1.npz"); PN = {p["id"]: p for p in json.load(open(T10 + "interact/panels.json"))["panels"]}; ids = [str(i) for i in z["ids"]]; O = z["O"].mean(1) * 1e3; Dt = O[..., 1] - O[..., 2]; Ft = O[..., 2]
rk = lambda v: np.argsort(np.argsort(v)).astype(float); sp = lambda x, y: np.corrcoef(rk(x), rk(y))[0, 1]
coh = lambda t, w=slice(None): np.array([x[w].mean() / np.sqrt((x[w] ** 2).mean()) for x in t]); cD, cF = coh(Dt), coh(Ft); a, b = coh(Dt, slice(0, None, 2)), coh(Dt, slice(1, None, 2))
print("\n12 panels: signed coherence of DIRECT", dict(zip(ids, cD.round(3)))); print("  FIXED", dict(zip(ids, cF.round(3)))); print("  floor 1/sqrt(4096) =", 1 / 64, "| split half of |coh D|: spearman", round(sp(abs(a), abs(b)), 2), "signed", round(sp(a, b), 2))
qz = np.array([d[:3] for d in ids])
for nm, f in (("mean neg share, downstream-weighted", 0), ("trace/D", 3), ("|A|/rtD", 4), ("skew", 2)):
    x = []
    for d in ids:
        q = PN[d]["q"]; dn = [max(q[u], q[v]) for u in "ad" for v in "bc"]; x.append(np.mean([TA[k - 1, f] for k in dn]))
    x = np.array(x); lo = [sp(x[qz != s], abs(cD)[qz != s]) for s in sorted(set(qz))]; print(f"  {nm:38} spearman with |coh D| {sp(x, abs(cD)):+.2f} leaving one quadruplet out [{min(lo):+.2f}, {max(lo):+.2f}]; range of x {x.min():.3f} to {x.max():.3f}")
