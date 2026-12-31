# Independent recount of the confirmation experiment (theory10/derive2/V), main session, 2026-12-31. Reads confirm.npz only.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
d = np.load(B + 'V/confirm.npz', allow_pickle=True)
conf = [str(c) for c in d['conf']]; nets = [str(n) for n in d['nets']]; kl, klR = d['kl'], d['klR']; W = kl.shape[0]
print('kl', kl.shape, 'finite', bool(np.isfinite(kl).all()), '| checks worst', float(np.nanmax(np.abs(d['chk']))), '| keys', [k for k in d.files if k not in ('kl', 'klR', 'top1', 'top1R', 'ce')][:20])
rng = np.random.default_rng(3112261); idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), np.quantile(m, .025), np.quantile(m, .975)
f = lambda t: '%+.3f [%+.3f, %+.3f]' % t
for ci, c in enumerate(conf):
    L = {n: kl[:, ci, i].mean(1) for i, n in enumerate(nets)}; D = {n: klR[:, ci, i].mean(1) for i, n in enumerate(nets)}
    J = (L['CUT'] - L['REAL']) - (L['FS'] - L['RECON'])
    print('\n%s: REAL %.3f FS %.3f  FS/REAL %s  J %s, positive on %d of %d' % (c, L['REAL'].mean(), L['FS'].mean(), f(brr(L['FS'], L['REAL'])), f(br(J)), (J > 0).sum(), W))
    for n in nets[2:]: print('  %-11s L %.3f  rel %s  D/D_FS %s' % (n, L[n].mean(), f(brr(L[n] - L['REAL'], L['REAL'])), f(brr(D[n], D['FS']))))
    if c == 'full':
        for n in nets[4:]:
            a = np.abs((L[n] - L['REAL'])[idx].mean(1) / L['REAL'][idx].mean(1)) - np.abs((L['CUT'] - L['REAL'])[idx].mean(1) / L['REAL'][idx].mean(1)); q = D[n][idx].mean(1) / D['CUT'][idx].mean(1)
            print('  %-11s |rel| - |rel CUT| [%+.3f, %+.3f]   D / D_CUT %.3f [%.3f, %.3f]' % (n, np.quantile(a, .025), np.quantile(a, .975), D[n].mean() / D['CUT'].mean(), np.quantile(q, .025), np.quantile(q, .975)))
