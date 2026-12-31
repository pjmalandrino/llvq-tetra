# Independent recount of the gain networks (theory10/derive2/G), main session, 2026-12-31. Reads gain.npz and fit.npz only.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/G/'
d = np.load(B + 'gain.npz', allow_pickle=True); ft = np.load(B + 'fit.npz', allow_pickle=True)
nets = [str(n) for n in d['nets']]; kl, klR, t1, t1R = d['kl'], d['klR'], d['top1'], d['top1R']; W = kl.shape[0]
print('windows', W, 'finite by network:', {n: bool(np.isfinite(kl[:, i]).all() and np.isfinite(klR[:, i]).all()) for i, n in enumerate(nets)})
print('checks, worst window:', dict(zip([str(c) for c in d['chk_names']], np.abs(d['chk']).max(0))))
L = {n: kl[:, i].mean(1) for i, n in enumerate(nets)}; D = {n: klR[:, i].mean(1) for i, n in enumerate(nets)}
rng = np.random.default_rng(31122026); idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), np.quantile(m, .025), np.quantile(m, .975)
f = lambda t: '%+.3f [%+.3f, %+.3f]' % t
den = L['FS'] - L['REAL']
print('%-14s %-26s %-26s %-26s %-26s top1 orig / REAL, near' % ('network', 'L', 'phi', 'KL(REAL||X)', 'over that of FS'))
for i, n in enumerate(nets):
    if not np.isfinite(kl[:, i]).all(): print(n, 'NOT FINITE'); continue
    near = int((np.abs(L[n] - L['REAL']) < np.abs(den) / 4).sum())
    print('%-14s %-26s %-26s %-26s %-26s %.3f / %.3f, %d' % (n, f(br(L[n])), f(brr(L['FS'] - L[n], den)), f(br(D[n])), f(brr(D[n], D['FS'])), t1[:, i].mean(), t1R[:, i].mean(), near))
print('shuffle minus fitted placement, loss', f(br(L['G_scalar_shuf'] - L['G_scalar'])))
print('G_one recovers of what G_scalar recovers:', f(brr(L['FS'] - L['G_one'], L['FS'] - L['G_scalar'])))
print('fit.npz keys', {k: ft[k].shape for k in ft.files}); print('gain.npz r2', d['r2'].shape, 'cos', d['cos'].shape)
a = ft['G_scalar']; print('a_k', np.round(a, 2))
