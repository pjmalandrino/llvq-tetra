# Independent recount of the second container (theory10/derive2/W), main session, 2026-12-31. Reads second.npz and V/confirm.npz.
import numpy as np, glob
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
f = [x for x in glob.glob(B + 'W/*.npz')]; print([x.split('/')[-1] for x in f])
d = np.load([x for x in f if 'second' in x][0], allow_pickle=True); v = np.load(B + 'V/confirm.npz', allow_pickle=True)
print({k: d[k].shape for k in d.files if d[k].ndim > 0 and d[k].size > 4})
conf = [str(c) for c in d['conf']]; nets = [str(n) for n in d['nets']]; kl = d['kl']; W = kl.shape[0]
vn = [str(n) for n in v['nets']]; vkl = v['kl']
rng = np.random.default_rng(7); idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return '%+.3f [%+.3f, %+.3f]' % (x.mean(), np.quantile(m, .025), np.quantile(m, .975))
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), m
for ci, c in enumerate(conf):
    L = {n: kl[:, ci, i].mean(1) for i, n in enumerate(nets)}; V = {n: vkl[:, ci, vn.index(n)].mean(1) for n in ('REAL', 'FS')}
    r, m = brr(L['FS'], L['REAL']); r5, m5 = brr(V['FS'], V['REAL']); dd = m - m5; rc, mc = brr(L['CUT'] - L['REAL'], L['REAL'])
    J = (L['CUT'] - L['REAL']) - (L['FS'] - L['RECON'])
    print('%-5s REAL %.3f FS %.3f ratio %.3f [%.3f, %.3f] | minus the .5 b/w ratio %+.3f [%+.3f, %+.3f] | CUT rel %+.3f [%+.3f, %+.3f] | J %s' % (c, L['REAL'].mean(), L['FS'].mean(), r, np.quantile(m, .025), np.quantile(m, .975), r - r5, np.quantile(dd, .025), np.quantile(dd, .975), rc, np.quantile(mc, .025), np.quantile(mc, .975), br(J)))
for k in d.files:
    if 'solo' in k.lower(): s = d[k]; print(k, s.shape, 'sum of solo losses %.3f' % (s.reshape(W, -1, s.shape[-1]).mean(-1).sum(1).mean() if s.ndim == 3 else s.sum(-1).mean()))
