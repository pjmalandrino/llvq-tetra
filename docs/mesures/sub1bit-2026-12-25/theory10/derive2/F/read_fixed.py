"""Reader of fixed.npz (numpy only). usage: read_fixed.py          needs the seal, fixed.npz and ../L/solo.npz
                                         read_fixed.py synth    planted truths, no real array is opened
A window first, then means over the windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows. No fitted scale. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
FD = Path(__file__).resolve().parent; LD = FD.parent / "L"; ND_ = 4000; VAR = ["REAL", "FS", "FS_early", "FS_late", "FS_attn", "FS_mlp"]; TOL_REAL, TOL_ID = 1e-4, 1e-3
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (ND_, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x
def fm(b): return f"{b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]"
def side(b): return "HOLDS" if b[1] > 0 else "KILLED" if b[2] < 0 else "UNRESOLVED"
def read(z, so, out=print):
    V = {}; assert [str(v) for v in z["var"]] == VAR; kl = z["kl"]; L = kl.mean(-1); W = len(L); S = so["Ls"][:, 1:].sum(1); R, F = L[:, 0], L[:, 1]; gR, gF, d = R - S, F - S, F - R; chk = np.abs(z["chk"]).max(0); r2 = np.abs(R - so["L1"]).max()
    ok = r2 < TOL_REAL and chk[0] < TOL_REAL and (chk[1:] < TOL_ID).all() and np.isfinite(kl).all(); V["V0"] = "HOLDS" if ok else "FAILS"
    out(f"V0 windows {W}. REAL against L/solo.npz, worst window {r2:.1e} nat; " + "; ".join(f"{n}: {x:.1e}" for n, x in zip(z["chk_names"], chk)) + f": {V['V0']}")
    if not ok: out("nothing below is read"); return V
    out("window | " + " ".join(f"{v:>9s}" for v in VAR) + " | sum solo  gap REAL    gap FS  FS - REAL")
    for w in range(W): out(f"{w:6d} | " + " ".join(f"{x:9.4f}" for x in L[w]) + f" | {S[w]:8.4f} {gR[w]:+9.4f} {gF[w]:+9.4f} {d[w]:+10.4f}")
    out("means over windows, nat"); out(f"  sum of the solo losses {fm(bra(I_, S))}")
    for j, v in enumerate(VAR): out(f"  L_{v:9s}{fm(bra(I_, L[:, j]))}   gap to the solo sum {fm(bra(I_, L[:, j] - S))}   top-1 agreement {z['top1'][:, j].mean():.4f}   cross-entropy {z['ce'][:, j].mean():.4f}")
    b = bra(I_, d); V["F1"] = side(b); lo = [np.delete(d, w).mean() for w in range(W)]
    out(f"F1 L_FS - L_REAL {fm(b)} nat, positive on {(d > 0).sum()} of {W} windows, leaving one window out {min(lo):+.4f} to {max(lo):+.4f}; L_FS / L_REAL {fm(bra(lambda a, c: a / c, F, R))}: {V['F1']}")
    p = np.sort((kl[:, 1] - kl[:, 0]).ravel())[::-1]; n = max(1, len(p) // 100); out(f"   where it sits by position: positive at {(p > 0).mean():.3f} of {len(p)} positions; the {n} largest and {n} smallest differences carry {p[:n].sum() / len(p):+.4f} and {p[-n:].sum() / len(p):+.4f} nat of the mean")
    g, gr = bra(I_, gF), bra(I_, gR); V["F2"] = side(g); out(f"F2 gap of the fixed-source model {fm(g)} nat, of the real one {fm(gr)}: {V['F2']}")
    if gr[1] * gr[2] > 0: out(f"   gap FS / gap REAL {fm(bra(lambda a, c: a / c, gF, gR))}")
    else: out("   the ratio of the gaps is not read: the real gap is not separated from 0")
    V["role"] = {"HOLDS": "COUNTERBALANCES", "KILLED": "ADDS", "UNRESOLVED": "NOT SEPARATED"}[V["F1"]] if gr[1] > 0 else "NOT READ"
    out(f"   role of the response in the real gap: {V['role']}")
    e = {v: L[:, j] - R for j, v in enumerate(VAR)}; out("F3 where it sits (reported, no verdict): L of the variant minus L_REAL, nat")
    for v in VAR[2:]: out(f"   {v:9s}{fm(bra(I_, e[v]))}, positive on {(e[v] > 0).sum()} of {W}")
    for a, c in (("FS_early", "FS_late"), ("FS_attn", "FS_mlp")): out(f"   {a} minus {c} {fm(bra(I_, e[a] - e[c]))};  FS minus the sum of the two {fm(bra(I_, d - e[a] - e[c]))}")
    return V
def synth():
    good = True; rng = np.random.default_rng(5)
    def make(dF, gap=.43, off=0., one=False, W=16):
        base = 2.1 + .35 * rng.standard_normal(W); g = gap + .35 * (lambda x: x - x.mean())(rng.standard_normal(W)); R = base + g; eff = dict(REAL=0., FS=dF, FS_early=.3 * dF, FS_late=.5 * dF, FS_attn=.4 * dF, FS_mlp=.6 * dF); n = .2 * rng.standard_normal((W, 6)); n -= n.mean(0); n[:, 0] = 0
        L = np.stack([R + eff[v] for v in VAR], 1) + n
        if one: L[:, 1] = R + .02 * n[:, 1]; L[3, 1] += 16 * dF
        q = rng.gamma(.3, 1, (W, 6, 256)); q /= q.mean(-1, keepdims=True); Ls = np.concatenate([np.zeros((W, 1)), base[:, None] * rng.dirichlet(np.ones(55))[None]], 1)
        return dict(var=np.array(VAR), kl=L[..., None] * q, top1=np.full((W, 6, 256), .5), ce=np.full((W, 6, 256), 4.), chk=np.zeros((W, 4)), chk_names=list("abcd")), dict(L1=R + off, Ls=Ls)
    for nm, kw, want in (("fixed loses 1.5 nat more", dict(dF=1.5), dict(V0="HOLDS", F1="HOLDS", F2="HOLDS", role="COUNTERBALANCES")), ("fixed loses .25 less, gap stays positive", dict(dF=-.25), dict(F1="KILLED", role="ADDS")), ("fixed loses 1.0 less: its gap is negative", dict(dF=-1.), dict(F1="KILLED", F2="KILLED", role="ADDS")), ("no difference", dict(dF=0.), dict(F1="UNRESOLVED", F2="HOLDS", role="NOT SEPARATED")),
                         ("the mean rests on one window", dict(dF=.5, one=True), dict(F1="UNRESOLVED")), ("the real gap is null: ratio and role refused", dict(dF=1.5, gap=0.), dict(F1="HOLDS", role="NOT READ")), ("planted fault: REAL .01 nat off solo.npz", dict(dF=1.5, off=.01), dict(V0="FAILS"))):
        lines = []; V = read(*make(**kw), lines.append); miss = {k: (V.get(k), v) for k, v in want.items() if V.get(k) != v}; good &= not miss and (V["V0"] == "HOLDS" or len(V) == 1); print("ok  " if not miss else "FAIL", nm, "|", V, miss or "")
        if nm.startswith("fixed loses 1.5"): print("  full print of this case:"); [print("   ", x) for x in lines]
    J = draws(16); r = {}
    for m in (0., .1, .2, .3):                                             # spread of the difference a window .35 nat, the spread of the real gap
        x = m + .35 * rng.standard_normal((2000, 16)); q = np.percentile(x[:, J[:1000]].mean(-1), [2.5, 97.5], axis=1); r[m] = float(((q[0] > 0) | (q[1] < 0)).mean())
    print("rate at which a bracket of 16 windows excludes 0, Gaussian differences of spread .35 nat a window, true mean -> rate: " + ", ".join(f"{k} -> {v:.2f}" for k, v in r.items()))
    print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    import fixed; fixed.check_seal(); z = dict(np.load(FD / "fixed.npz")); assert str(z["solo_sha"]) == hashlib.sha256((LD / "solo.npz").read_bytes()).hexdigest(); read(z, dict(np.load(LD / "solo.npz")))
