# Per-window means of the result arrays of 2026-12-31 that are too large for the repository (F, G, H, S, T, U of theory10/derive2).
# One row a window and network: mean over the 256 positions of KL to the original, of KL(REAL || X) where stored, top-1 with the
# original. Enough to redo every bracket of the journal points 387 to 404 (brackets resample the 16 windows). Main session.
import numpy as np, csv
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
rows = []
def add(exp, conf, net, w, kl, klr, t1, he=''):
    rows.append([exp, conf, net, w, '%.8f' % kl, '' if klr is None else '%.8f' % klr, '%.6f' % t1, he])
d = np.load(B + 'F/fixed.npz', allow_pickle=True)
for j, v in enumerate(d['var']):
    for w in range(16): add('F', 'full', str(v), w, d['kl'][w, j].mean(), None, d['top1'][w, j].mean())
d = np.load(B + 'G/gain.npz', allow_pickle=True)
for j, v in enumerate(d['nets']):
    for w in range(16): add('G', 'full', str(v), w, d['kl'][w, j].mean(), d['klR'][w, j].mean(), d['top1'][w, j].mean())
for exp, f in (('H', 'H/derived.npz'), ('S', 'S/struct.npz')):
    d = np.load(B + f, allow_pickle=True)
    for c, cn in enumerate(d['conf']):
        for j, v in enumerate(d['nets']):
            for w in range(16): add(exp, str(cn), str(v), w, d['kl'][w, c, j].mean(), d['klR'][w, c, j].mean(), d['top1'][w, c, j].mean())
d = np.load(B + 'T/dose.npz', allow_pickle=True)
for j, v in enumerate(d['nets']):
    for w in range(16): add('T', 'full', str(v), w, d['kl'][w, j].mean(), None, d['top1'][w, j].mean(), '%.6f' % np.median(d['herr'][w, j, -1]))
d = np.load(B + 'U/shape.npz', allow_pickle=True)
for s, sn in enumerate(d['src']):
    for t, tv in enumerate(d['doses']):
        for a, av in enumerate(d['gains']):
            for w in range(16): add('U', 'full', '%s_t%g_a%g' % (sn, tv, av), w, d['kl'][w, s, t, a].mean(), None, d['top1'][w, s, t, a].mean(), '%.6f' % np.median(d['herr'][w, s, t, a, -1]))
with open('window_means.csv', 'w', newline='') as fh:
    wr = csv.writer(fh); wr.writerow(['experiment', 'set', 'network', 'window', 'kl_to_original_nat', 'kl_real_to_network_nat', 'top1_with_original', 'relative_hidden_error_last_state_median']); wr.writerows(rows)
print(len(rows), 'rows')
import collections
chk = collections.defaultdict(list)
for r in rows: chk[(r[0], r[1], r[2])].append(float(r[4]))
for k in (('F', 'full', 'REAL'), ('F', 'full', 'FS'), ('G', 'full', 'G_scalar'), ('H', 'late', 'FS'), ('S', 'full', 'CUT'), ('S', 'early', 'CUT'), ('T', 'full', 't1_a-1'), ('U', 'full', 'ISO_t0.03_a0')): print(k, '%.4f' % np.mean(chk[k]))
