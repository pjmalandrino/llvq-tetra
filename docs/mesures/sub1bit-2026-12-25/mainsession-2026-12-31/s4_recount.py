# Independent recount of swap 2 in four combinations (theory10/derive2/S4), main session, 2026-12-31.
import numpy as np, json, sys
B = '/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/'
z = np.load(B + 'S4/new.npz', allow_pickle=True); o = np.load(B + 'S4/old.npz', allow_pickle=True)
cols = [str(c) for c in z['cols']]
def T(d): return np.einsum('p,anpwc->awc', d['sign'], d['Y']) / d['Y'].shape[1]   # panels x windows x 7
Tn, To = T(z), T(o); ids = [str(i) for i in z['ids']]
quads = json.load(open(sys.argv[1])); quads = quads['quads'] if isinstance(quads, dict) and 'quads' in quads else quads
first = np.array([q['first'] for q in quads]); assert [q['id'] for q in quads] == ids
keep = first > 1
def R1(p, x): return 1 - ((x - p) ** 2).sum() / (x ** 2).sum()
def line(Tm, lab):
    m = Tm.mean(1); x = m[:, 0]
    print(lab, len(m), 'panels, rms E %.2fe-3' % (1e3 * np.sqrt((x ** 2).mean())), ' '.join('%s %.2f' % (c, R1(m[:, i], x)) for i, c in enumerate(cols) if i), '| signs RR %d' % (np.sign(m[:, 1]) == np.sign(x)).sum())
    return m
line(To, 'old 7     '); m = line(Tn[keep], 'new 18    '); line(Tn[~keep], 'new with 1'); line(Tn, 'all 24    ')
# unsealed, exploratory: where RR loses on the 18
x, r = m[:, 0], m[:, 1]; e2 = (x - r) ** 2; order = np.argsort(-e2); idk = np.array(ids)[keep]
print('share of the RR residual by panel:', ' '.join('%s %.2f' % (idk[i], e2[i] / e2.sum()) for i in order[:5]))
for drop in (1, 2, 3):
    k = np.ones(len(x), bool); k[order[:drop]] = False
    print('R1(RR) without the %d worst panels: %.2f (rms E %.2fe-3)' % (drop, R1(r[k], x[k]), 1e3 * np.sqrt((x[k] ** 2).mean())))
# noise ceiling: SE of E by panel against its size
se = Tn[keep][:, :, 0].std(1, ddof=1) / 4
print('mean SE^2 of E over mean E^2: %.2f ; panels with |E| under 2 SE: %d of %d' % ((se ** 2).mean() / (x ** 2).mean(), (np.abs(x) < 2 * se).sum(), len(x)))
se_d = (Tn[keep][:, :, 0] - Tn[keep][:, :, 1]).std(1, ddof=1) / 4
print('paired: panels where |E - RR| exceeds 2 SE of the difference: %d of %d ;' % ((np.abs(x - r) > 2 * se_d).sum(), len(x)), 'rms of E - RR %.2fe-3, rms SE of the difference %.2fe-3' % (1e3 * np.sqrt(e2.mean()), 1e3 * np.sqrt((se_d ** 2).mean())))
print('ratio |RR| / |E| on the panels with |E| above 2 SE:', np.round((r / x)[np.abs(x) > 2 * se], 2))
