# Independent recount of the error-shape family (theory10/derive2/U), main session, 2026-12-31. Reads shape.npz only.
import numpy as np
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
d = np.load(B + 'U/shape.npz', allow_pickle=True)
src = [str(s) for s in d['src']]; doses = list(d['doses']); kl, he = d['kl'], d['herr']
print('kl', kl.shape, 'herr', he.shape, 'resp', d['resp'].shape, 'looks', d['looks'].shape, 'finite', bool(np.isfinite(kl).all()))
print('checks worst', np.abs(d['chk']).max(0) if d['chk'].ndim > 1 else np.abs(d['chk']).max(), 'identity worst', float(np.abs(d['ident']).max()), 'replaced positions', d['replaced'])
W = kl.shape[0]; rng = np.random.default_rng(31122); idx = rng.integers(0, W, size=(10000, W))
def brr(a, b): m = a[idx].mean(1) / b[idx].mean(1); return a.mean() / b.mean(), np.quantile(m, .025), np.quantile(m, .975)
f = lambda t: '%.3f [%.3f, %.3f]' % t
# layout assumed: kl[window, source, dose, gain, position]; herr[window, source, dose, gain, tap, position]
L = kl.mean(-1); H = np.median(he[..., -1, :], -1)
for ti, t in enumerate(doses):
    print('dose', t)
    for si, s in enumerate(src):
        print('  %-5s L(a=-1) %.5f L(a=0) %.5f  A %s | hidden error %.4f -> %.4f  A_h %s' % (s, L[:, si, ti, 0].mean(), L[:, si, ti, 1].mean(), f(brr(L[:, si, ti, 1], L[:, si, ti, 0])), H[:, si, ti, 0].mean(), H[:, si, ti, 1].mean(), f(brr(H[:, si, ti, 1], H[:, si, ti, 0]))))
    A = L[:, :, ti, 1] / 1.0; a_cod = L[:, 0, ti, 1][idx].mean(1) / L[:, 0, ti, 0][idx].mean(1); a_iso = L[:, 1, ti, 1][idx].mean(1) / L[:, 1, ti, 0][idx].mean(1); r = a_cod / a_iso
    h_cod = H[:, 0, ti, 1][idx].mean(1) / H[:, 0, ti, 0][idx].mean(1); h_iso = H[:, 1, ti, 1][idx].mean(1) / H[:, 1, ti, 0][idx].mean(1); rh = h_cod / h_iso
    print('  A(COD)/A(ISO) loss [%.3f, %.3f]  hidden [%.3f, %.3f]' % (np.quantile(r, .025), np.quantile(r, .975), np.quantile(rh, .025), np.quantile(rh, .975)))
