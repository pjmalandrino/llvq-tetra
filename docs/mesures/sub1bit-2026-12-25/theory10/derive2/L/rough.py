"""CPU, 4 threads, FIT train windows only: how rough is L(t) on the diagonal? Prints totals (L, L', G + D + K) and their concentration over positions, never D or a K type alone.
usage: rough.py nodes a b n   (n midpoints of [a, b], total second derivative, window 0) | rough.py line a b n (plain L at n + 1 points)"""
import os, sys; os.environ["DEV"] = "cpu"; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); sys.argv, A_ = ["level.py", "x"], sys.argv[1:]
import level; from level import *
torch.set_num_threads(4); load_anchor("A"); level.empty = lambda: None; X = windows("FIT", 4)[:1]; c, net = batch(X); h1 = c["H"][1]; a, b, n = float(A_[1]), float(A_[2]), int(A_[3]); say("ready")
if A_[0] == "line":
    for i in range(n + 1): t = a + (b - a) * i / n; say(f"t {t:.4f} L {Lt(net, c, t)[0]:.6f}")
else:
    for i in range(n):
        t = a + (b - a) * (i + .5) / n; tot, si, ex = node(net, h1, [t * y for y in ONE], ONE, k0=1); f, fd = net.pick(net.head(ex["h"])), net.pick(net.head_j(ex["h"], ex["x"])); lq = (f[0] @ E.T).log_softmax(-1); q, p = lq.exp(), c["lp"][0].exp(); zd = fd[0] @ E.T
        L1_ = ((q - p) * zd).sum(-1); g = jets.cov2(q, zd); s = g.sort(descending=True).values; say(f"t {t:.4f} L {float(tot[0, -1]):.5f} L' {float(L1_.mean()):+.4f} L'' {float(tot[0, :7].sum()):+.4f} | share of G in its top 1, 5, 25 positions of 256: {float(s[0] / s.sum()):.2f} {float(s[:5].sum() / s.sum()):.2f} {float(s[:25].sum() / s.sum()):.2f} | |x| over |h|, median and max over scored tokens {float((ex['x'].norm(dim=-1) / ex['h'].norm(dim=-1))[0, ix].median()):.2f} {float((ex['x'].norm(dim=-1) / ex['h'].norm(dim=-1))[0, ix].max()):.2f}")
