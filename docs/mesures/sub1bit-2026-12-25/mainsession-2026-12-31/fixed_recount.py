# Independent recount of the fixed-source check (theory10/derive2/F), main session, 2026-12-31.
# Reads fixed.npz and L/solo.npz only. Own bootstrap seed, so brackets move in the third digit.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
d = np.load(B + 'F/fixed.npz'); so = np.load(B + 'L/solo.npz')
var = [str(v) for v in d['var']]; kl = d['kl']; W = kl.shape[0]
L = {v: kl[:, i, :].mean(1) for i, v in enumerate(var)}
S = so['Ls'][:, 1:].sum(1)
rng = np.random.default_rng(20261231)
idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), np.quantile(m, .025), np.quantile(m, .975)
def f(t): return '%+.4f [%+.4f, %+.4f]' % t
print('windows', W, 'positions a window', kl.shape[2], 'finite', bool(np.isfinite(kl).all()))
print('REAL vs solo L1, worst window', float(np.abs(L['REAL'] - so['L1']).max()))
print('sum solo', f(br(S)))
for v in var: print('L_%-9s' % v, f(br(L[v])), ' gap', f(br(L[v] - S)), ' top1 %.4f ce %.4f' % (d['top1'][:, var.index(v)].mean(), d['ce'][:, var.index(v)].mean()))
D = L['FS'] - L['REAL']
print('F1 FS-REAL', f(br(D)), 'positive windows', int((D > 0).sum()), 'min/max window %.3f %.3f' % (D.min(), D.max()))
print('ratio FS/REAL', f(brr(L['FS'], L['REAL'])))
print('gap FS / gap REAL', f(brr(L['FS'] - S, L['REAL'] - S)))
print('FS / sum solo', f(brr(L['FS'], S)), ' REAL / sum solo', f(brr(L['REAL'], S)))
for v in var[2:]: print('%-9s - REAL' % v, f(br(L[v] - L['REAL'])))
print('early - late', f(br(L['FS_early'] - L['FS_late'])))
print('attn - mlp', f(br(L['FS_attn'] - L['FS_mlp'])))
print('FS - REAL - (early-REAL) - (late-REAL)', f(br(D - (L['FS_early'] - L['REAL']) - (L['FS_late'] - L['REAL']))))
print('FS - REAL - (attn-REAL) - (mlp-REAL)', f(br(D - (L['FS_attn'] - L['REAL']) - (L['FS_mlp'] - L['REAL']))))
pp = (kl[:, 1, :] - kl[:, 0, :]).ravel()
print('positions', pp.size, 'share positive %.4f' % (pp > 0).mean(), 'median %.3f' % np.median(pp), 'q05 %.3f q95 %.3f' % (np.quantile(pp, .05), np.quantile(pp, .95)))
# first position is restored: is it zero in both?
print('position 0 mean KL REAL %.2e FS %.2e' % (kl[:, 0, 0].mean(), kl[:, 1, 0].mean()))
# does the excess follow the real loss window by window?
print('corr over windows (FS-REAL, REAL) %.3f ; (FS-REAL, sum solo) %.3f' % (np.corrcoef(D, L['REAL'])[0, 1], np.corrcoef(D, S)[0, 1]))
r = kl[:, 0, :].ravel(); print('corr over positions (KL_FS, KL_REAL) %.3f ; slope through origin %.3f' % (np.corrcoef(kl[:, 1, :].ravel(), r)[0, 1], (kl[:, 1, :].ravel() * r).sum() / (r * r).sum()))
