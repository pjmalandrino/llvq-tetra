"""Pair-level test of the contraction conjecture on agent N's trained toy nets (net_*.pt, copies). CPU, float64, exact jvp, centre node of the square, coded context, eps 1.
usage: pairs_toy.py main | flip | check
pair term (j up, k down, opposite axes): y = w' J_norm T_{k+1->N} J_E_k(h_k) T_{j+1->k} E_j(h_j), w = (q - p) U, per token.  bare = before the gate signs gu gv.
Cotangent split (exact): w = own + up + rest, own = q - q(without error k), up = q(without k) - q(without k and j), rest = q(without k and j) - p.
Operator split: J_E replaced by X J_F with X the ridge map A (the lab's fit, clean stream), its symmetric part's negative (contracting) and positive (expanding) halves, its skew part. The three sum to A."""
import warnings; warnings.filterwarnings("ignore")
from dose_toy import *
torch.set_num_threads(4)
R0 = .363
def errs(p, kind, g):
    f = lambda k: err(p, k, g, R0)
    if kind in ("noise", "sign", "mask", "lowrank"): return f(kind)
    if kind in ("xsign", "xmask", "xlowrank"): return [-b for b in f(kind[1:])]
    out = []
    for q in p:
        O = q[-1]; D = O.shape[0]
        if kind in ("shrink", "expand"): B = O * R0 ** .5 * (-1 if kind == "shrink" else 1)
        elif kind == "skew": B = R0 ** .5 * skew(D, g) @ O
        elif kind in ("proj", "xproj"):                                                      # random output-side projector of rank .363 D
            V = torch.linalg.qr(torch.randn(D, D, generator=g))[0][:, :round(R0 * D)]; B = V @ (V.T @ O) * (-1 if kind == "proj" else 1)
        elif kind == "reflect": V = torch.linalg.qr(torch.randn(D, D, generator=g))[0][:, :D // 2]; B = R0 ** .5 * (O - 2 * V @ (V.T @ O))      # symmetric, indefinite, trace 0
        out.append(B)
    return out
def maps(cx, lam=.01):
    """lab fit on the clean stream; returns A (rows convention, E ~ F A), halves, and descriptors"""
    h = cx.h0; out = []
    for k in range(cx.N):
        G, E = cx.F(k, h), cx.E(k, h); g, e, n = [t[:, 1:].reshape(-1, 48) for t in (G, E, h + G)]
        C = g.T @ g; X = g.T @ e; A = torch.linalg.solve(C + lam * C.trace() / 48 * torch.eye(48), X); S, K = (A + A.T) / 2, (A - A.T) / 2; l, V = torch.linalg.eigh(S); neg, pos = V @ torch.diag(l.clamp(max=0)) @ V.T, V @ torch.diag(l.clamp(min=0)) @ V.T; t = A.pow(2).sum()
        sx = torch.linalg.eigvalsh((X + X.T) / 2); ev = torch.linalg.eigvals(torch.linalg.solve(C + 1e-9 * C.trace() * torch.eye(48), X)); hx = n.T @ e; sh = torch.linalg.eigvalsh((hx + hx.T) / 2)
        d = dict(neg=float(neg.pow(2).sum() / t), pos=float(pos.pow(2).sum() / t), skew=float(K.pow(2).sum() / t), normA=float(t.sqrt() / 48 ** .5), cosF=float((g * e).sum() / g.norm() / e.norm()), cosH=float((n * e).sum() / n.norm() / e.norm()),
                 xneg=float(sx.clamp(max=0).pow(2).sum() / X.pow(2).sum()), hneg=float(sh.clamp(max=0).pow(2).sum() / hx.pow(2).sum()), hpos=float(sh.clamp(min=0).pow(2).sum() / hx.pow(2).sum()), R2=float(1 - (e - g @ A).pow(2).sum() / e.pow(2).sum()), evmin=float(ev.real.min()), evmax=float(ev.real.max()), evim=float(ev.imag.abs().max()))
        out.append(dict(ops=(A, neg, pos, K), d=d)); h = h + G
    return out
def states(cx, g):
    h = cx.h0; H = [h]
    for k in range(cx.N): h = h + grp(cx.p, k, h, cx.p[k][-1] + g[k] * cx.B[k]); H.append(h)
    return H
def lin(cx, k, h, g, Y, B=None):
    """J of group k at h with its error at gate g (B None) or of the matrix B, on a stack Y (m, S, L, D)"""
    M = cx.p[k][-1] + g * cx.B[k] if B is None else B; m = len(Y); hh = h.repeat(m, 1, 1); return jvp(lambda s: grp(cx.p, k, s, M), (hh,), (Y.reshape(hh.shape),))[1].view(Y.shape)
def prob(cx, h): return (nrm(h) @ cx.U.T).softmax(-1)
def pairs(cx, g, G4, mp, prs):
    """G4 gated groups; prs list of (j, k). returns {(j,k): array 6 operators x 4 cotangents (all, own, up, rest) x tokens}, first operator = real J_E"""
    H = states(cx, g); N = cx.N; q = prob(cx, H[N]); pr = cx.lp.exp(); Y = {j: cx.E(j, H[j])[None] for j in G4}; out = {}; off = {}
    def qoff(s):
        if s not in off: off[s] = prob(cx, states(cx, [0. if i in s else x for i, x in enumerate(g)])[N])
        return off[s]
    for j, k in prs:
        d = Y[j]
        for i in range(j + 1, k): d = d + lin(cx, i, H[i], g[i], d)
        JF = lin(cx, k, H[k], 0., d); y = [lin(cx, k, H[k], 0., d, cx.B[k])] + ([JF @ X for X in mp[k]["ops"]] if mp else []); y = torch.cat(y)
        for i in range(k + 1, N): y = y + lin(cx, i, H[i], g[i], y)
        z = jvp(nrm, (H[N].repeat(len(y), 1, 1),), (y.reshape(-1, *H[N].shape[1:]),))[1].view(y.shape); a, b = qoff((k,)), qoff(tuple(sorted((j, k)))); W = [(t @ cx.U) for t in (q - pr, q - a, a - b, b - pr)]
        out[j, k] = torch.stack([(z * w).sum(-1)[:, :, 1:].reshape(len(y), -1) for w in W], 1)
    return out
def quads(cx, sd): rng = random.Random(sd); return [rng.sample(range(cx.N), 4) for _ in range(8)]
KINDS = ["sign", "lowrank", "mask", "shrink", "proj", "noise", "skew", "reflect", "xsign", "xlowrank", "xmask", "expand", "xproj"]
def setup(sd, net, kind): g = torch.Generator().manual_seed(100 + sd); cx = Ctx(net, errs(net[0], kind, g)); return cx
def main():
    rows = []; t0 = time.time(); NT = nets(10)
    for kind in KINDS:
        for sd, net in enumerate(NT):
            cx = setup(sd, net, kind); mp = maps(cx)
            for q in quads(cx, sd):
                a, b, c, d = q; g, gu, gv = gates(q, .5, .5, cx.N); prs = [tuple(sorted(x)) for x in ((a, b), (a, c), (d, b), (d, c))]; P = pairs(cx, g, q, mp, prs); sg = {x: (gu[x[0]] + gv[x[0]]) * (gu[x[1]] + gv[x[1]]) for x in prs}
                tot = sum(sg[x] * P[x] for x in prs); gn, fx, dr, _ = node_exact(cx, q, .5, .5, finite_E(cx, q)); assert abs(float((tot[0, 0] - dr[0]).abs().max())) < 1e-9 * max(1, float(dr[0].abs().max()))
                s = lambda t: (t.mean(-1).tolist(), t.pow(2).mean(-1).sqrt().tolist())
                rows.append(dict(kind=kind, net=sd, q=tuple(q), GN=S2(gn), F=S2(fx), D=S2(dr[0]), quad=s(tot), pairs={x: s(P[x]) for x in prs}, sg=sg, desc=[m["d"] for m in mp]))
        print(kind, round(time.time() - t0), "s", flush=True); np.save("pairs_main.npy", rows, allow_pickle=True)
def flip():
    """flip the error of ONE group of a pair, everything else unchanged. unlike a global flip, not fixed by parity"""
    rows = []; t0 = time.time()
    for kind in ("sign", "lowrank", "mask", "noise"):
        for sd, net in enumerate(nets(10)):
            cx = setup(sd, net, kind); B = list(cx.B)
            for q in quads(cx, sd):
                g = gates(q, .5, .5, cx.N)[0]; a, b, c, d = q
                for j, k in sorted({tuple(sorted(x)) for x in ((a, b), (a, c), (d, b), (d, c))}):
                    r = {}
                    for sj in (1, -1):
                        for sk in (1, -1): cx.B = list(B); cx.B[j] = sj * B[j]; cx.B[k] = sk * B[k]; P = pairs(cx, g, (j,), None, [(j, k)])[j, k][0]; r[sj, sk] = P.mean(-1).tolist()
                    rows.append(dict(kind=kind, net=sd, pair=(j, k), r=r))
        cx.B = B; print(kind, round(time.time() - t0), "s", flush=True); np.save("pairs_flip.npy", rows, allow_pickle=True)
def check():
    cx = setup(0, nets(1)[0], "sign"); mp = maps(cx); q = quads(cx, 0)[0]; print("ops sum to A", max(float((m["ops"][0] - sum(m["ops"][1:])).abs().max()) for m in mp)); g = gates(q, .5, .5, cx.N)[0]; x = tuple(sorted(q[:2])); P = pairs(cx, g, q, mp, [x])[x]
    print("cotangents sum", float((P[:, 0] - P[:, 1:].sum(1)).abs().max()), "operators sum", float((P[1] - P[2:].sum(0)).abs().max()), "scale", float(P.abs().max()))
    for kd in KINDS: print(kd, "relative error size", np.round([float(b.norm() / o[-1].norm()) for b, o in zip(setup(0, nets(1)[0], kd).B, cx.p)], 2)[:4])
if __name__ == "__main__": {"main": main, "flip": flip, "check": check}[sys.argv[1]]()
