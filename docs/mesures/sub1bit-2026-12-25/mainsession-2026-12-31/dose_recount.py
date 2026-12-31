# Independent recount of the dose-by-response family (theory10/derive2/T), main session, 2026-12-31. Reads dose.npz only.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
d = np.load(B + 'T/dose.npz', allow_pickle=True)
nets = [str(n) for n in d['nets']]; kl = d['kl']; he = d['herr']; W = kl.shape[0]; doses = list(d['doses']); gains = list(d['gains'])
print('kl', kl.shape, 'herr', he.shape, 'taps', list(d['taps']), 'finite', bool(np.isfinite(kl).all()), '| checks worst', float(np.abs(d['chk']).max()), 'identity worst', float(np.abs(d['ident']).max()))
rng = np.random.default_rng(3112); idx = rng.integers(0, W, size=(10000, W))
def br(x): m = x[idx].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)
f = lambda t: '%+.4f [%+.4f, %+.4f]' % t
L = {n: kl[:, i].mean(1) for i, n in enumerate(nets)}
print('REAL %.3f' % L['REAL'].mean()); print('loss, rows = dose, columns = gain', gains)
for t in doses: print('  t %-4g' % t, ' '.join('%9.4f' % L['t%g_a%g' % (t, a)].mean() for a in gains), '| L/t^2 at a=0: %.3f, at a=-1: %.3f' % (L['t%g_a0' % t].mean() / t ** 2, L['t%g_a-1' % t].mean() / t ** 2))
for t in doses: print('  R(%g) = L(a=0) - L(a=-1): %s ; relative to L(a=-1): %+.3f' % (t, f(br(L['t%g_a0' % t] - L['t%g_a-1' % t])), (L['t%g_a0' % t] - L['t%g_a-1' % t]).mean() / L['t%g_a-1' % t].mean()))
print('steps in a at full dose:', ' '.join(f(br(L['t1_a%g' % gains[i + 1]] - L['t1_a%g' % gains[i]])) for i in range(5)))
# hidden error: find the layout
print('herr dims', he.shape)
