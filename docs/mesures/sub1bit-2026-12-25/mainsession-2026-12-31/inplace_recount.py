# Independent recount of the in-place test for S3.x (theory10/derive2/X), main session, 2026-12-31. Reads inplace.npz only.
import numpy as np
from scipy.stats import spearmanr
d = np.load('/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/X/inplace.npz', allow_pickle=True)
B, K, G = d['base'].astype(float), d['kl'].astype(float), d['grad'].astype(float); W = B.shape[0]
print('base', B.shape, 'kl', K.shape, 'grad', G.shape, 'finite', bool(np.isfinite(K).all() and np.isfinite(G).all()))
b = B.mean(-1); k = K.mean(-1)                                  # windows x nets ; windows x 5 x 84
print('full-model losses REAL %.4f CUT %.4f FS %.4f' % tuple(b[:, :3].mean(0)))
P = {'TRUE': b[:, 0, None] - k[:, 0], 'CUTW': b[:, 1, None] - k[:, 1], 'FSW': b[:, 2, None] - k[:, 2], 'SOLO': k[:, 4], 'GRAD': G, 'GRAD-SOLO': G - k[:, 4]}
m = {n: v.mean(0) for n, v in P.items()}
print('sums over 84 groups, nat:', {n: round(float(v.sum()), 4) for n, v in m.items()})
def r1(p, x): return 1 - ((x - p) ** 2).sum() / (x ** 2).sum()
rng = np.random.default_rng(84); gi = rng.integers(0, 84, size=(4000, 84)); wi = rng.integers(0, W, size=(4000, W))
def sp(a, c): return spearmanr(a, c)[0]
def brg(f):
    v = np.array([f(i) for i in gi]); return np.quantile(v, .025), np.quantile(v, .975)
T = m['TRUE']
for n in ('SOLO', 'GRAD', 'GRAD-SOLO', 'CUTW', 'FSW'):
    lo, hi = brg(lambda i: sp(m[n][i], T[i])); w = np.array([sp(P[n][j].mean(0), P['TRUE'][j].mean(0)) for j in wi])
    print('%-10s Spearman with TRUE %.3f [%.3f, %.3f] groups drawn, [%.3f, %.3f] windows drawn | R1 %.3f' % (n, sp(m[n], T), lo, hi, np.quantile(w, .025), np.quantile(w, .975), r1(m[n], T)))
for a, c in (('CUTW', 'SOLO'), ('CUTW', 'GRAD'), ('CUTW', 'FSW'), ('GRAD-SOLO', 'GRAD')):
    lo, hi = brg(lambda i: sp(m[a][i], T[i]) - sp(m[c][i], T[i])); print('Spearman(%s) - Spearman(%s): %+.3f [%+.3f, %+.3f]' % (a, c, sp(m[a], T) - sp(m[c], T), lo, hi))
kind = np.tile(np.arange(3), 28)
for j, kn in enumerate(('q+k', 'v+o', 'MLP')):
    s = kind == j; print('%-4s TRUE sum %.4f SOLO sum %.4f | rho = TRUE/SOLO median %.2f [%.2f, %.2f] | Spearman with TRUE: SOLO %.2f GRAD %.2f CUTW %.2f FSW %.2f' % (kn, T[s].sum(), m['SOLO'][s].sum(), np.median(T[s] / m['SOLO'][s]), (T[s] / m['SOLO'][s]).min(), (T[s] / m['SOLO'][s]).max(), sp(m['SOLO'][s], T[s]), sp(m['GRAD'][s], T[s]), sp(m['CUTW'][s], T[s]), sp(m['FSW'][s], T[s])))
