# Independent recount of the derived gains (theory10/derive2/H), main session, 2026-12-31. Reads derived.npz and fit.npz only.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
d = np.load(B + 'H/derived.npz', allow_pickle=True); ft = np.load(B + 'H/fit.npz', allow_pickle=True)
conf = [str(c) for c in d['conf']]; nets = [str(n) for n in d['nets']]; kl, klR = d['kl'], d['klR']; W = kl.shape[0]
print('kl', kl.shape, 'finite', bool(np.isfinite(kl).all()), '| checks worst', float(np.abs(d['chk']).max()))
rng = np.random.default_rng(1231); idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), np.quantile(m, .025), np.quantile(m, .975)
f = lambda t: '%+.3f [%+.3f, %+.3f]' % t
def verdict(lo, hi): return 'PREDICTS' if lo >= -.15 and hi <= .15 else 'FAILS' if lo > .30 or hi < -.30 else 'PARTIAL'
count = {n: 0 for n in nets[2:]}
for ci, c in enumerate(conf):
    L = {n: kl[:, ci, i].mean(1) for i, n in enumerate(nets)}; D = {n: klR[:, ci, i].mean(1) for i, n in enumerate(nets)}
    print('\n%s: L_REAL %s  L_FS %s  FS/REAL %s' % (c, f(br(L['REAL'])), f(br(L['FS'])), f(brr(L['FS'], L['REAL']))))
    for n in nets[1:]:
        r = brr(L[n] - L['REAL'], L['REAL']); v = verdict(r[1], r[2])
        if n != 'FS': count[n] += v == 'PREDICTS'
        print('  %-9s L %.3f  rel %s %-8s  phi %+.3f  D/D_FS %.3f' % (n, L[n].mean(), f(r), v, (L['FS'] - L[n]).mean() / (L['FS'] - L['REAL']).mean(), D[n].mean() / D['FS'].mean()))
print('\nsets predicted, of 5:', count)
a = ft['a']; sets = [str(s) for s in ft['sets']]; T = d['traj']; print('fit a', a.shape, 'traj', T.shape, 'damage', ft['damage'].shape)
live = np.arange(2, 56); att = live[live % 2 == 0]; mlp = live[live % 2 == 1]
print('TRAJ      mean att %.3f mlp %.3f' % (T[att].mean(), T[mlp].mean()))
for i, s in enumerate(sets):
    x = a[i]; print('%-9s mean att %.3f mlp %.3f | against TRAJ: Pearson %.2f, mean difference %+.3f, rms difference %.3f' % (s, x[att].mean(), x[mlp].mean(), np.corrcoef(x[live], T[live])[0, 1], (x[live] - T[live]).mean(), np.sqrt(((x[live] - T[live]) ** 2).mean())))
dm = ft['damage']; print('real damage |h - h*| / |h*|, median over positions: att %.2f mlp %.2f; by quarter of depth' % (dm[att].mean(), dm[mlp].mean()), np.round([dm[live][i:i + 14].mean() for i in range(0, 54, 14)], 2))
