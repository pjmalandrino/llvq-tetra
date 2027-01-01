# Quick look for S3.x, no new run: AutoQuant's stored prices (autoquant/sub1/prices, seed 0, .970 b/w hand recipe, train windows).
# S1 = isolated KL of a group at its hand level; R = in-place gradient in the assembled hand model (S2 = S1 curve x R / S1);
# L = the Lost Response prediction of that gradient (S3). Question: where does the in-place price leave the isolated one, and
# does it follow depth the way point 402 says (errors of early groups are amplified by what follows)? Exploratory, main session.
import numpy as np
from scipy.stats import spearmanr
P = '/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/prices/'
s = np.load(P + 's1.npz', allow_pickle=True); R = np.load(P + 'R.npz')['R']; Lp = np.load(P + 'L.npz')['L']
kl, hand = s['kl'], s['hand']; print('s1 kl', kl.shape, 'hand index', hand[:6], 'levels', s['levels'][:6])
S1 = np.array([kl[g, int(hand[g])] for g in range(84)]).reshape(28, 3, 16)      # isolated cost at the hand level
print('order check: R', R.shape, 'S1', S1.shape)
names = ['q+k', 'v+o', 'MLP']
rho = R.mean(2) / S1.mean(2); rl = Lp.mean(2) / S1.mean(2)
print('means over 16 windows, nat: isolated %.4f, in place %.4f, Lost Response prediction %.4f' % (S1.mean(2).sum(), R.mean(2).sum(), Lp.mean(2).sum()))
for j, n in enumerate(names):
    r = rho[:, j]; print('%-4s rho = in place / isolated: min %.2f median %.2f max %.2f | by quarter of depth %s | Spearman with depth %+.2f' % (n, r.min(), np.median(r), r.max(), np.round([r[i:i + 7].mean() for i in range(0, 28, 7)], 2), spearmanr(np.arange(28), r)[0]))
b = np.arange(28)
print('all 84 groups: Spearman(in place, isolated) %.2f ; Spearman(in place, Lost Response prediction) %.2f ; Spearman(rho, depth) %+.2f' % (spearmanr(R.mean(2).ravel(), S1.mean(2).ravel())[0], spearmanr(R.mean(2).ravel(), Lp.mean(2).ravel())[0], spearmanr(np.repeat(b, 3), rho.ravel())[0]))
# a one-number-per-depth correction: rho modelled as a smooth function of depth only, left one block out
from numpy.polynomial import polynomial as Pn
def loo_fit(y, deg):
    out = np.zeros_like(y)
    for i in range(28):
        m = np.ones(28, bool); m[i] = False; out[i] = Pn.polyval(i, Pn.polyfit(b[m], y[m], deg))
    return out
for j, n in enumerate(names):
    y = np.log(rho[:, j]); p1 = loo_fit(y, 1); p2 = loo_fit(y, 2)
    print('%-4s log rho from depth alone, one block left out: R2 line %.2f, parabola %.2f' % (n, 1 - ((y - p1) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 1 - ((y - p2) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
print('rho by block, q+k / v+o / MLP'); print(np.round(rho.T, 2))

# How far do three numbers go (one factor a kind), left one block out?
Rm, Sm = R.mean(2), S1.mean(2); pred = np.zeros_like(Rm)
for i in range(28):
    m = np.ones(28, bool); m[i] = False
    for j in range(3): pred[i, j] = Sm[i, j] * (Rm[m, j].sum() / Sm[m, j].sum())
def r1(p, x): return 1 - ((x - p) ** 2).sum() / (x ** 2).sum()
print('\nin-place price from the isolated one: as is, R1 %.2f Spearman %.2f ; times one factor a kind (left one block out), R1 %.2f Spearman %.2f ; Lost Response prediction, R1 %.2f Spearman %.2f' % (r1(Sm, Rm), spearmanr(Sm.ravel(), Rm.ravel())[0], r1(pred, Rm), spearmanr(pred.ravel(), Rm.ravel())[0], r1(Lp.mean(2), Rm), spearmanr(Lp.mean(2).ravel(), Rm.ravel())[0]))
print('factors by kind (sum in place / sum isolated):', {n: round(float(Rm[:, j].sum() / Sm[:, j].sum()), 2) for j, n in enumerate(names)})
lr = np.log(np.clip(rho, 1e-3, None)); tot = ((lr - lr.mean()) ** 2).sum(); within = sum(((lr[:, j] - lr[:, j].mean()) ** 2).sum() for j in range(3))
print('share of the variance of log rho carried by the kind alone: %.2f' % (1 - within / tot))
# window noise of rho: split the 16 windows in two halves
h1, h2 = R[..., :8].mean(2) / S1[..., :8].mean(2), R[..., 8:].mean(2) / S1[..., 8:].mean(2)
print('rho, first 8 windows against last 8: Spearman %.2f' % spearmanr(h1.ravel(), h2.ravel())[0])
