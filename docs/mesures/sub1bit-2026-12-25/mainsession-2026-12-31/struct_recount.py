# Independent recount of the structure experiment (theory10/derive2/S), main session, 2026-12-31. Reads struct.npz only.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
d = np.load(B + 'S/struct.npz', allow_pickle=True)
conf = [str(c) for c in d['conf']]; nets = [str(n) for n in d['nets']]; kl, klR = d['kl'], d['klR']; W = kl.shape[0]
print('kl', kl.shape, 'finite', bool(np.isfinite(kl).all()), '| checks worst', float(np.nanmax(np.abs(d['chk']))))
rng = np.random.default_rng(311226); idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), np.quantile(m, .025), np.quantile(m, .975)
f = lambda t: '%+.3f [%+.3f, %+.3f]' % t
def verdict(lo, hi): return 'PREDICTS' if lo >= -.15 and hi <= .15 else 'FAILS' if lo > .30 or hi < -.30 else 'PARTIAL'
count = {n: 0 for n in nets[2:]}
for ci, c in enumerate(conf):
    L = {n: kl[:, ci, i].mean(1) for i, n in enumerate(nets)}; D = {n: klR[:, ci, i].mean(1) for i, n in enumerate(nets)}
    print('\n%s: L_REAL %.3f  L_FS %.3f' % (c, L['REAL'].mean(), L['FS'].mean()))
    for n in nets[2:]:
        r = brr(L[n] - L['REAL'], L['REAL']); v = verdict(r[1], r[2]); count[n] += v == 'PREDICTS'; q = brr(D[n], D['FS'])
        print('  %-6s L %.3f  rel %s %-8s  phi %+.3f  D/D_FS %s' % (n, L[n].mean(), f(r), v, (L['FS'] - L[n]).mean() / (L['FS'] - L['REAL']).mean(), f(q)))
    print('  FS - CUT %.3f, FS - RECON %.3f, sum %.3f, FS - REAL %.3f' % ((L['FS'] - L['CUT']).mean(), (L['FS'] - L['RECON']).mean(), (2 * L['FS'] - L['CUT'] - L['RECON']).mean(), (L['FS'] - L['REAL']).mean()))
print('\nsets predicted, of 5:', count)
print('road', d['road'].shape, 'size', d['size'].shape)
