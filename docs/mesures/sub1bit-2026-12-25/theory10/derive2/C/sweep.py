import sys, random, json, numpy as np, torch
from toy import *
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
KEYS = ("GN", "F", "D", "nF", "nD", "num", "den", "KL")
def run(seeds=12, nq=8, D=64, N=16, kind="sign", eps=1., ctx=0., pair=None, seed0=0, **kw):
    """per seed: rms over nq quadruplets of the sample mean of each term"""
    out = []
    for sd in range(seed0, seed0 + seeds):
        net = Net(D, N, sd, **kw); net.errors(kind, eps); rng = random.Random(sd); rows = []
        for _ in range(nq):
            if pair: G = gates(N, *pair, ctx=ctx); net.h0 = net.h0[torch.randperm(len(net.h0))]
            else:
                q = rng.sample(range(1, N), 4); G = gates(N, *q, ctx=ctx)
            o = split(net, *G); rows.append([float(o[k].mean()) if k in ("GN", "F", "D", "KL") else float(o[k].square().mean().sqrt()) if k[0] == "n" and k != "num" else float(o[k].mean()) for k in KEYS])
            if pair: break
        out.append(np.array(rows))
    return np.stack(out)                       # seeds x nq x keys
def summ(a):
    F, Dd = np.sqrt((a[:, :, 1] ** 2).mean(1)), np.sqrt((a[:, :, 2] ** 2).mean(1)); lr = np.log10(Dd / F)
    return dict(GN=rms(a[..., 0]), F=rms(a[..., 1]), D=rms(a[..., 2]), R=rms(a[..., 2]) / rms(a[..., 1]), Rn=float(np.sqrt((a[..., 4] ** 2).mean() / (a[..., 3] ** 2).mean())), X=float(np.sqrt(a[..., 5].mean() / a[..., 6].mean())), KL=float(a[..., 7].mean()), lr=lr, big=float((np.abs(a[..., 2]) > np.abs(a[..., 1])).mean()))
def sweep(name, xs, f):
    print(f"\n## {name}\n{'x':>9} {'GN':>9} {'fixed':>9} {'direct':>9} {'R=D/F':>7} {'med seed':>8} {'iqr(log10)':>10} {'R norm':>7} {'X crit':>7} {'KL':>8} {'D>F':>5}"); L = []; M = []
    for x in xs:
        a = f(x); s = summ(a); L.append(s["lr"]); M.append(s); q = np.percentile(s["lr"], [25, 75])
        print(f"{str(x):>9} {s['GN']:9.2e} {s['F']:9.2e} {s['D']:9.2e} {s['R']:7.2f} {10 ** np.median(s['lr']):8.2f} {q[1] - q[0]:10.2f} {s['Rn']:7.2f} {s['X']:7.2f} {s['KL']:8.4f} {s['big']:5.2f}", flush=True)
    if all(isinstance(x, (int, float)) and x > 0 for x in xs):
        lx = np.log10(xs); fit = lambda y: np.polyfit(lx, y, 1)[0]; sl = np.array([fit([l[i] for l in L]) for i in range(len(L[0]))])
        print(f"slope of log R in log x: {sl.mean():+.2f} (sd over seeds {sl.std(ddof=1):.2f}, se {sl.std(ddof=1) / len(sl) ** .5:.2f}); of R norm {fit(np.log10([m['Rn'] for m in M])):+.2f}; of X {fit(np.log10([m['X'] for m in M])):+.2f}; of |GN| {fit(np.log10([m['GN'] for m in M])):+.2f}, fixed {fit(np.log10([m['F'] for m in M])):+.2f}, direct {fit(np.log10([m['D'] for m in M])):+.2f}")
    for x, m in zip(xs, M): REC.append(dict(sweep=name, x=str(x), **{k: v for k, v in m.items() if k != "lr"}))
REC = []
if __name__ == "__main__":
    KINDS = ["noise", "sign", "mask", "lowrank", "shrink"]
    for ctx in (0., 1.): sweep(f"error type, context {'coded' if ctx else 'clean'} (D 64, N 16)", KINDS, lambda k: run(kind=k, ctx=ctx))
    for k in ("noise", "sign"):
        sweep(f"eps, {k}, clean context", [.01, .03, .1, .3, 1.], lambda e: run(kind=k, eps=e)); sweep(f"eps, {k}, coded context", [.01, .03, .1, .3, 1.], lambda e: run(kind=k, eps=e, ctx=1.))
        sweep(f"width, {k}, clean context", [16, 32, 64, 128, 256], lambda D: run(kind=k, D=D)); sweep(f"width, {k}, coded context", [16, 32, 64, 128, 256], lambda D: run(kind=k, D=D, ctx=1.))
        sweep(f"stream size h0/F, {k}, clean context", [.5, 1., 2., 4., 8., 16.], lambda h: run(kind=k, h0=h))
        sweep(f"number of groups N, {k}, clean context", [8, 16, 32, 64], lambda N: run(kind=k, N=N, nq=6))
        sweep(f"gap, {k}, pair (2, 2+gap), N 16", [1, 2, 4, 8, 12], lambda x: run(kind=k, seeds=40, pair=(2, 2 + x)))
        sweep(f"position of the earliest group p, {k}, pair (p, p+3), N 20, h0 1", [1, 2, 4, 8, 16], lambda p: run(kind=k, seeds=40, N=20, pair=(p, p + 3)))
        sweep(f"position, {k}, pair (p, p+3), N 20, embedding small h0 .25", [1, 2, 4, 8, 16], lambda p: run(kind=k, seeds=40, N=20, h0=.25, pair=(p - 1, p + 2)))
    json.dump(REC, open("sweep.json", "w"))
    lx, ly = np.log([r["X"] for r in REC]), np.log([r["R"] for r in REC]); rk = lambda v: np.argsort(np.argsort(v)); print("\nX against R over all rows: spearman", round(float(np.corrcoef(rk(lx), rk(ly))[0, 1]), 2), "slope", round(float(np.polyfit(lx, ly, 1)[0]), 2), "n", len(lx), "agree on side of 1:", float(((lx > 0) == (ly > 0)).mean()))
