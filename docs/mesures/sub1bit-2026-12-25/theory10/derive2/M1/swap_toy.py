"""Toy counterpart of P/swap.py swap 1: at the downstream group only, J_E is replaced by A J_F, by the scalar cut s J_F, by a 90 degree rotation of A J_F. Everything else real. Pair level and quadruplet level."""
import warnings; warnings.filterwarnings("ignore")
from pairs_toy import *
r1 = lambda y, x: 1 - ((y - x) ** 2).sum() / (y ** 2).sum()
for kind in ("sign", "lowrank", "mask", "noise"):
    Y, Qd = [], []
    for sd, net in enumerate(nets(10)):
        cx = setup(sd, net, kind); h = cx.h0; mp = maps(cx); gg = torch.Generator().manual_seed(77 + sd)
        for k in range(cx.N): G, E = cx.F(k, h), cx.E(k, h); s = float((G * E).sum() / G.pow(2).sum()); A = mp[k]["ops"][0]; mp[k]["ops"] = (A, s * torch.eye(48), A @ skew(48, gg)); h = h + G
        for q in quads(cx, sd):
            a, b, c, d = q; g, gu, gv = gates(q, .5, .5, cx.N); prs = [tuple(sorted(x)) for x in ((a, b), (a, c), (d, b), (d, c))]; P = pairs(cx, g, q, mp, prs); v = [P[x][:, 0].mean(-1).numpy() for x in prs]; Y += v; Qd.append(sum((gu[i] + gv[i]) * (gu[j] + gv[j]) * w for (i, j), w in zip(prs, v)))
    Y, Qd = np.array(Y), np.array(Qd); print("%-8s" % kind, " | ".join("%s: pairs R1 %+.2f same sign %.2f neg share %.2f, quadruplets R1 %+.2f" % (n, r1(Y[:, 0], Y[:, i]), (np.sign(Y[:, 0]) == np.sign(Y[:, i])).mean(), (Y[:, i] < 0).mean(), r1(Qd[:, 0], Qd[:, i])) for i, n in ((1, "A"), (2, "scalar cut"), (3, "A rotated 90"))), "| real neg share %.2f, signed mean/rms %+.2f" % ((Y[:, 0] < 0).mean(), Y[:, 0].mean() / np.sqrt((Y[:, 0] ** 2).mean())), flush=True)
