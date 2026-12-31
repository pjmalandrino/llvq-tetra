"""CPU, float64. The functions of the real stage (gain.forward, collect, fit, r2, shuffle, lin_rule) on small residual networks written as jets.Net. usage: toy_check.py > toy_check.txt. Every number below is computed on a toy."""
import sys; from pathlib import Path
sys.dont_write_bytecode = True; HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD))
import numpy as np, torch, gain; from jets import Net
torch.set_num_threads(2); torch.set_default_dtype(torch.float64); good = True; N, D, T = 12, 16, 9; nr = lambda a, b: float((a - b).norm() / b.norm())
def ok(nm, v, tol=1e-12, below=True): global good; r = v < tol if below else v > tol; good &= r; print("ok  " if r else "FAIL", f"{nm}: {v:.1e} ({'under' if below else 'above'} {tol:.0e} wanted)")
class Toy(Net):
    """original group F_k: linear, or tanh of a normed read with a mixing over positions. coded: 'gain' = (1 + a_k) F_k + fixed noise, 'chan' = the same with a gain a channel, 'other' = other weights"""
    def __init__(s, linear, coded, seed=3):
        g = torch.Generator().manual_seed(seed); r = lambda *x: torch.randn(*x, generator=g); s.N, s.linear, s.coded, s.C = N, linear, coded, None
        s.U, s.W, s.V, s.W2 = ([r(D, D) * .5 / D ** .5 for _ in range(N)] for _ in range(4)); s.n = [.3 * r(1, T, D) for _ in range(N)]; s.a = r(N) * .3 - .4; s.a[:2] = 0; s.ac = r(N, D) * .3 - .4; s.ac[:2] = 0
    def F(s, k, h, W): return h @ W[k] if s.linear else torch.tanh(h / ((h * h).mean(-1, keepdim=True) + 1e-6).sqrt() @ s.U[k]) @ W[k] + .1 * h.mean(1, keepdim=True)
    def raw(s, which, k, h):
        f = s.F(k, h, s.W)
        if not which: return f
        return f * (1 + s.a[k]) + s.n[k] if s.coded == "gain" else f * (1 + s.ac[k]) + s.n[k] if s.coded == "chan" else s.F(k, h, s.V if not s.linear else s.W2) + s.n[k]
    def fix(s, h, k): return h if s.C is None else torch.cat([s.C[k + 1][:, :1], h[:, 1:]], 1)
    def zero(s, x): return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:]], 1)
def play(linear, coded):
    net = Toy(linear, coded); h = torch.randn(1, T, D, generator=torch.Generator().manual_seed(1)); H = [h]
    for k in range(N): h = h + net.raw(0, k, h); H.append(h)
    net.C = H; oH = {k: net.raw(0, k, H[k]) for k in range(1, N)}; src = {k: gain.source(net, k, H[k]) for k in range(1, N)}; real, S = gain.collect(net, H, src, oH); A = gain.fit(S); A["G_scalar_shuf"], p = gain.shuffle(A["G_scalar"]); f = lambda r: gain.forward(net, H, src, r); fs = f(gain.no_term)
    ok("REAL and FS against fixed.forward", max(nr(real, gain.fixed.forward(net, H, gain.modes("REAL", N), src)), nr(fs, gain.fixed.forward(net, H, gain.modes("FS", N), src)))); ok("gains 0 = FS", nr(f(gain.gain_rule(H, oH, np.zeros(N))), fs)); ok("exact dE = REAL", nr(f(gain.exact_rule(net, src)), real))
    d = {m: nr(f(r), real) for m, r in [(m, gain.gain_rule(H, oH, A[m])) for m in gain.GAINS + ("G_scalar_shuf",)] + [("LIN", gain.lin_rule(net, H))]}; d["FS"] = nr(fs, real); print("     distance to REAL, relative: " + ", ".join(f"{k} {v:.1e}" for k, v in d.items())); return net, S, A, d, p
print("A. linear original groups, coded = (1 + a_k) F_k + noise: G_scalar and LIN must both be REAL"); net, S, A, d, p = play(True, "gain")
ok("fitted gains = planted gains", float(np.abs(A["G_scalar"] - net.a.numpy()).max())); ok("G_scalar = REAL", d["G_scalar"]); ok("LIN = REAL", d["LIN"]); ok("R2 of G_scalar = 1", float(np.nanmax(np.abs(1 - gain.r2(S, A["G_scalar"]))))); ok("|cosine| = 1", float(np.nanmax(np.abs(1 - np.abs(gain.cosine(S)))))); ok("one gain is not REAL", d["G_one"], 1e-3, False); ok("shuffled gains are not REAL", d["G_scalar_shuf"], 1e-3, False)
ok("the permutation keeps the kind and group 1, and changes something", float(not ((p % 2 == np.arange(N) % 2).all() and p[1] == 1 and (p != np.arange(N)).any())), .5)
print("B. nonlinear original groups, coded = (1 + a_k) F_k + noise: G_scalar must be REAL. LIN must not: J_E dh = a_k J_F dh is not a_k dF_k when F bends"); net, S, A, d, p = play(False, "gain")
ok("fitted gains = planted gains", float(np.abs(A["G_scalar"] - net.a.numpy()).max())); ok("G_scalar = REAL", d["G_scalar"]); ok("LIN is not REAL", d["LIN"], 1e-3, False)
print("C. nonlinear, one planted gain a channel: G_chan must be REAL, G_scalar must not"); net, S, A, d, p = play(False, "chan")
ok("fitted channel gains = planted gains", float(np.abs(A["G_chan"] - net.ac.numpy()).max())); ok("G_chan = REAL", d["G_chan"]); ok("G_scalar is not REAL", d["G_scalar"], 1e-3, False)
print("D. nonlinear, coded groups with other weights: no gain and no first order may give REAL"); net, S, A, d, p = play(False, "other")
for m in gain.GAINS + ("LIN",): ok(f"{m} is not REAL", d[m], 1e-2, False)
print("     R2 a group, G_scalar: " + " ".join(f"{x:.2f}" for x in gain.r2(S, A["G_scalar"])[2:]))
print("E. linear, coded groups with other weights: LIN must be REAL, no gain may be"); net, S, A, d, p = play(True, "other"); ok("LIN = REAL", d["LIN"]); ok("G_scalar is not REAL", d["G_scalar"], 1e-2, False)
o = [gain.r2(S, A[m])[2:] for m in gain.GAINS]; ok("in sample, summed squares: one <= kind <= scalar <= channel (worst break)", max(float((((1 - b) - (1 - a)) * S[2:, :, 2].sum(1)).sum()) for a, b in zip(o, o[1:])), 1e-9)
print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
