"""Task 3. Output gate against weight interpolation, NL_fixed and NL_direct integrated over the square, 24 nets (24 depth orders), eps from .01 to 1."""
from itertools import permutations
import warnings; warnings.filterwarnings("ignore")
from toy_a import *
ORD = ["".join(p) for p in permutations("abcd")]; EPSS = [.01, .02, .05, .1, .2, .5, 1.]; rms_ = lambda x: x.pow(2).mean(0).sqrt(); med = lambda x: x.abs().median(0).values
def sweep(title, EPSS=EPSS, NQ=10, **kw):
    print(f"== {title}; {NQ} x {NQ} Gauss, 24 nets. Medians of absolute values over nets; gap = (w - o); pooled = rms over nets of the gap / rms over nets of the part on path o")
    print("   eps  |E|/|F|  KL(1,1)    |GN|     |NLfix|   |NLdir|  dir/fix(o) dir/fix(w) | pooled gap: GN    NLfix   NLdir   NL   | median rel gap: NLfix NLdir | sign kept fix dir NL | closure o, w (max / rms C)")
    rows = []
    for e in EPSS:
        I = {}; cl = {}
        for p in "ow":
            nets = [Net(i, e, o, p, **kw) for i, o in enumerate(ORD)]; I[p] = torch.stack([integral(n, NQ) for n in nets]); C = torch.stack([n.C4() for n in nets]); cl[p] = float((I[p].sum(1) - C).abs().max() / rms_(C))
        kl = float(torch.stack([n.kl(ONE, ONE) for n in nets]).median()); no = [Net(i, e, o, "o", **kw) for i, o in enumerate(ORD)]; sz = float(torch.tensor([float(n.E(k, n.H[k]).norm() / n.F(k, n.H[k]).norm()) for n in no for k in n.G.values()]).median())
        a, b = I["o"], I["w"]; full = lambda x: torch.cat([x, x[:, 1:].sum(1, keepdim=True)], 1); a, b = full(a), full(b); g = b - a; m = med(a); pg = rms_(g) / rms_(a); mg = (g / a).abs().median(0).values; sg = ((a * b) > 0).sum(0); rt = lambda x: float((x[:, 2] / x[:, 1]).abs().median())
        rows.append((e, m, med(g))); print(f"  {e:4}  {sz:7.3f}  {kl:8.2e}  {m[0]:.2e}  {m[1]:.2e}  {m[2]:.2e}   {rt(a):6.2f}    {rt(b):6.2f}    |      {pg[0]:7.4f} {pg[1]:7.4f} {pg[2]:7.4f} {pg[3]:7.4f} |       {mg[1]:7.4f} {mg[2]:7.4f}       |   {int(sg[1]):2d}  {int(sg[2]):2d}  {int(sg[3]):2d}     | {cl['o']:.0e} {cl['w']:.0e}", flush=True)
    print("   local order in eps between successive rows (GN, NLfix, NLdir, NL) and of the gaps (same four)")
    for (e0, m0, g0), (e1, m1, g1) in zip(rows, rows[1:]): s = lambda x, y: " ".join(f"{float(z):5.2f}" for z in torch.log(y / x) / math.log(e1 / e0)); print(f"    {e0:4} to {e1:4}:  {s(m0, m1)}   |  {s(g0, g1)}")
sweep("all coded groups scaled together")
sweep("gated groups scaled, context held at eps .5", ctx_eps=.5)
sweep("same functions as the first sweep, coded factors regauged by 3 (E unchanged)", gauge=3.)
print("== closure of the hardest nets of check_exact.py at eps .5, finer rules: |int(GN + NL) - C|")
for p in "ow":
    g = [(abs(float(integral(n, 10).sum() - n.C4())), i) for i, n in ((i, Net(i, .5, o, p)) for i, o in enumerate(ORD))]; g.sort(reverse=True)
    for _, i in g[:2]: n = Net(i, .5, ORD[i], p); print(f"  path {p} net {i}: C {float(n.C4()):+.3e};", ", ".join(f"{q}: {abs(float(integral(n, q).sum() - n.C4())):.1e}" for q in (10, 20, 40)))
