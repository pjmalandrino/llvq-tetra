"""R-B: D''(s) = GN(s) + NL(s) along original -> anchor. Path 'o': every coded group outputs orig(h) + s (coded(h) - orig(h)); path 'w': every coded weight = orig + s (coded - orig).
Grid s_j = j/16, j = -2..18; fourth-order central differences of the final normed state; second-order version beside; direct D'' = fourth-order difference of the KL itself."""
from curv import *
J = list(range(-2, 19)); HS = 1 / 16; D1 = np.array([1, -8, 0, 8, -1]) / (12 * HS); D2 = np.array([-1, 16, -30, 16, -1]) / (12 * HS * HS)
def states(c, path, only=None):
    """21 x B x NPOS x D. only: groups that move (the others stay at the original)"""
    B = c["B"]; out = []; mv = set(range(1, N)) if only is None else set(only)
    if path == "w":
        for j in J:
            set_scale(j * HS); h = c["H"][1]
            for k in range(1, N): h = fix0(h + raw(cod if k in mv else org, k, h), c["c0"][k + 1])
            out.append(org.norm(h)[:, ix])
        set_scale(1.); return torch.stack(out)
    for i in range(0, len(J), 7):
        jj = J[i:i + 7]; r = len(jj); t = torch.tensor([j * HS for j in jj], device=DEV).repeat_interleave(B)[:, None, None]; h = c["H"][1].repeat(r, 1, 1)
        for k in range(1, N):
            o = raw(org, k, h); h = fix0(h + (o + t * (raw(cod, k, h) - o) if k in mv else o), c["c0"][k + 1].repeat(r, 1))
        out.append(org.norm(h)[:, ix].view(r, B, NPOS, D))
    return torch.cat(out)
def second(c, S):
    """window x 17 x (KL, GN, NL, NL second order, direct D'' of the KL); s = 0, 1/16, ..., 1"""
    B = c["B"]; kl = np.stack([kl3(c, S[i])[:, 0] for i in range(len(J))], 1); out = np.zeros((B, 17, 5))
    for j in range(17):
        W5 = S[j:j + 5]; fs = sum(float(a) * x for a, x in zip(D1, W5)); fss = sum(float(a) * x for a, x in zip(D2, W5)); f2 = (W5[1] - 2 * W5[2] + W5[3]) / HS ** 2
        for w in range(B):
            r = split(c, w, W5[2][w], fs[w], fs[w], fss[w]); lp = c["lp"][w]; lq = (W5[2][w] @ E.T).log_softmax(-1); out[w, j] = [r[4], r[0], r[1], float((((lq.exp() - lp.exp()) @ E) * f2[w]).sum(-1).mean()), kl[w, j:j + 5] @ D2]
    return out
