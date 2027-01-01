"""CPU, float64. The functions of the real stages (derived.forward, real, measure, gains) on small residual networks written as jets.Net. usage: toy_check.py > toy_check.txt. Every number below is computed on a toy."""
import sys; from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, derived as d; from jets import Net
torch.set_num_threads(4); torch.set_default_dtype(torch.float64); good = True; N, D, T = 12, 16, 9; nr = lambda a, b: float((a - b).norm() / b.norm())
def ok(nm, v, tol=1e-12, below=True): global good; r = v < tol if below else v > tol; good &= r; print("ok  " if r else "FAIL", f"{nm}: {v:.1e} ({'under' if below else 'above'} {tol:.0e} wanted)")
class Toy(Net):
    """original group: tanh of a normed read with a mixing over positions. coded: 'gain' = (1 + a_k) F_k + fixed noise, 'other' = other weights"""
    def __init__(s, coded, seed=3):
        g = torch.Generator().manual_seed(seed); r = lambda *x: torch.randn(*x, generator=g); s.N, s.coded, s.C = N, coded, None
        s.U, s.W, s.E1, s.E2 = ([r(D, D) * .5 / D ** .5 for _ in range(N)] for _ in range(4)); s.n = [.3 * r(1, T, D) for _ in range(N)]; s.a = r(N) * .3 - .4
    def F(s, k, h, U, W): return torch.tanh(h / ((h * h).mean(-1, keepdim=True) + 1e-6).sqrt() @ U) @ W + .1 * h.mean(1, keepdim=True)
    def raw(s, which, k, h):
        f = s.F(k, h, s.U[k], s.W[k])
        return f if not which else f * (1 + s.a[k]) + s.n[k] if s.coded == "gain" else s.F(k, h, s.U[k] + .7 * s.E1[k], .7 * s.W[k] + .5 * s.E2[k])
    def fix(s, h, k): return h if s.C is None else torch.cat([s.C[k + 1][:, :1], h[:, 1:]], 1)
    def zero(s, x): return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:]], 1)
def stream(net, seed):
    h = torch.randn(1, T, D, generator=torch.Generator().manual_seed(seed)); H = [h]; net.C = None
    for k in range(N): h = h + net.raw(0, k, h); H.append(h)
    return H
def parts(net, H): oH = {k: net.raw(0, k, H[k]) for k in range(1, N)}; return oH, {k: net.raw(1, k, H[k]) - oH[k] for k in oH}
def play(net):
    H, H2, H3 = (stream(net, s) for s in (1, 2, 4)); net.C = H; oH, src = parts(net, H); m, a = d.gains(d.measure(net, H, src, oH, H2, 0)); dist = {}
    for nm, K in (("the fit input", H), ("another input", H3)):
        net.C = K; o, s = parts(net, K)
        for c in d.CONF:
            on = d.members(c, N); r = d.real(net, K, on); f = lambda rule: nr(d.forward(net, K, s, rule, on), r); ok(f"{nm}, {c}: exact dE = REAL", f(d.exact_rule(net, s))); ok(f"{nm}, {c}: gains 0 = FS", nr(d.forward(net, K, s, d.gain_rule(K, o, np.zeros(N)), on), d.forward(net, K, s, d.no_term, on))); dist[nm, c] = {"FS": f(d.no_term)} | {x: f(d.gain_rule(K, o, y)) for x, y in zip(d.SETS, a)}
    return m, dist, H
def show(dist):
    print("     distance of the last stream to REAL, relative"); [print(f"     {nm:14s} {c:6s} " + "  ".join(f"{k} {v:.1e}" for k, v in x.items())) for (nm, c), x in dist.items()]
names = "set by set, " + ", ".join(f"{c} {sorted(d.members(c, N))}" for c in d.CONF); print("sets of the toy:", names)
def orth(net):
    """the noise made orthogonal to F_k at the clean fit input, over the positions and channels that the sums read"""
    H = stream(net, 1)
    for k in range(1, N): f = net.zero(net.raw(0, k, H[k])); n = net.n[k]; net.n[k] = n - f * float((n * f).sum() / (f * f).sum())
    return net
print("A. nonlinear F, coded = (1 + a_k) F_k + fixed noise ORTHOGONAL to F_k at the clean point: SHR and every probe must return a_k, every network must be REAL"); net = orth(Toy("gain")); m, dist, _ = play(net)
for s, x in zip(d.SETS, m): ok(f"{s}: measured gains = planted gains, group 1 included", float(np.abs(x[1:] - net.a.numpy()[1:]).max()))
ok("every gain network = REAL, 2 inputs x 5 sets of groups x 7 gain sets, worst", max(v for x in dist.values() for k, v in x.items() if k != "FS")); ok("FS on the full set is not REAL", dist["the fit input", "full"]["FS"], 1e-3, False)
print("B. the same with noise NOT made orthogonal: the probes must still return a_k. SHR must not: it reads a_k + <noise, F> / <F, F>"); net = Toy("gain"); m, dist, H = play(net); bias = [float((net.zero(net.n[k]) * net.zero(net.raw(0, k, H[k]))).sum() / net.zero(net.raw(0, k, H[k])).pow(2).sum()) for k in range(1, N)]
for s, x in zip(d.SETS[1:], m[1:]): ok(f"{s}: measured gains = planted gains", float(np.abs(x[1:] - net.a.numpy()[1:]).max()))
ok("SHR - planted = <noise, F> / <F, F>", float(np.abs(m[0, 1:] - net.a.numpy()[1:] - np.array(bias)).max())); ok("SHR is off, worst group", float(np.abs(m[0, 1:] - net.a.numpy()[1:]).max()), 1e-3, False); ok("the SHR network is not REAL on the full set", dist["the fit input", "full"]["SHR"], 1e-3, False); ok("every probe network = REAL, worst", max(v for x in dist.values() for k, v in x.items() if k not in ("FS", "SHR"))); show(dist)
print("C. coded groups with OTHER weights (.7 W + noise, read through U + noise): no planted gain exists. No network may be REAL on the full set"); net = Toy("other"); m, dist, _ = play(net)
for s in d.SETS: ok(f"{s} is not REAL", dist["the fit input", "full"][s], 1e-2, False)
print("     what happens: the gains depend on the probe. Gains by group (groups 1 to 11)"); [print(f"     {s:9s} " + " ".join(f"{v:+.2f}" for v in x[1:])) for s, x in zip(d.SETS, m)]; show(dist)
f = [x["FS"] for x in dist.values()]; print("     cases, of 10 (2 inputs x 5 sets), where the gain network ends closer to REAL than FS: " + ", ".join(f"{s} {sum(x[s] < y for x, y in zip(dist.values(), f))}" for s in d.SETS))
print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
