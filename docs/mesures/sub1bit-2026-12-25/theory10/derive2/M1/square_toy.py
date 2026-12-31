"""Where the sign of the upstream part comes from. At the centre node, coded context, pair (j up, k down), x = transported error of j at k's input, R = output map after k:
 square  = g_j < R J_F_k x , G R J_E_k x >      align = g_j < R x , G R J_E_k x >      (G at the node's q). square + align = the upstream error's own damage, read on the direct response, with k's error out of the transport.
Coders applied to TRAINED nets and to UNTRAINED (one step) nets."""
import warnings; warnings.filterwarnings("ignore")
from gain_toy import *
rows = []
for st, NT in (("init", nets_at(1)), ("trained", nets(10))):
    for kind in ("sign", "lowrank", "mask", "proj", "noise", "skew", "xsign", "xlowrank"):
        for sd, net in enumerate(NT):
            cx = setup(sd, net[:4], kind)
            for q in quads(cx, sd):
                a, b, c, d = q; g = gates(q, .5, .5, cx.N)[0]; prs = [tuple(sorted(t)) for t in ((a, b), (a, c), (d, b), (d, c))]; P = pairs(cx, g, q, None, prs); H = states(cx, g); N = cx.N; pr = prob(cx, H[N])
                for j, k in prs:
                    x = cx.E(j, H[j])[None]
                    for i in range(j + 1, k): x = x + lin(cx, i, H[i], g[i], x)
                    y = torch.cat([x, lin(cx, k, H[k], 0., x), lin(cx, k, H[k], 0., x, cx.B[k])])
                    for i in range(k + 1, N): y = y + lin(cx, i, H[i], g[i], y)
                    z = jvp(nrm, (H[N].repeat(3, 1, 1),), (y.reshape(-1, *H[N].shape[1:]),))[1].view(y.shape) @ cx.U.T; z = z - (z * pr).sum(-1, keepdim=True); s, al = [(g[j] * z[t] * z[2] * pr).sum(-1)[:, 1:] for t in (1, 0)]; p = P[j, k][0]
                    rows.append(dict(st=st, kind=kind, net=sd, pair=(j, k), sq=S2(s), al=S2(al), al2=[float((z[1]**2*pr).sum(-1).mean()), float((z[2]**2*pr).sum(-1).mean())], tot=S2(p[0]), own=S2(p[1]), up=S2(p[2]), rest=S2(p[3])))
        print(st, kind, flush=True)
np.save("square.npy", rows, allow_pickle=True)
r_ = lambda v: float(np.sqrt(np.mean(np.square(v)))) + 1e-300
print("320 pairs a row. neg = share of pairs with a negative mean; coh = rms of means / rms of token sizes. 1e-3 nat")
for st in ("init", "trained"):
    for kd in dict.fromkeys(r["kind"] for r in rows):
        Z = [r for r in rows if r["st"] == st and r["kind"] == kd]; print("%-8s %-9s" % (st, kd), " | ".join("%s mean %+7.2f neg %.2f coh %.2f" % (c, 1e3 * np.mean([r[c][0] for r in Z]), np.mean([r[c][0] < 0 for r in Z]), r_([r[c][0] for r in Z]) / r_([r[c][1] for r in Z])) for c in ("tot", "up", "sq", "al", "own", "rest")), "| R1 of sq + al for up %.2f" % (1 - sum((r["up"][0] - r["sq"][0] - r["al"][0]) ** 2 for r in Z) / sum(r["up"][0] ** 2 for r in Z)))
