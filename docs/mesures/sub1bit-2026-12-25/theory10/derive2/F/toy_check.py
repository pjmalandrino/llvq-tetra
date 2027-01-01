"""CPU, float64. fixed.forward (the function of the real stage) on small residual networks written as jets.Net. usage: toy_check.py > toy_check.txt. Every number below is computed on a toy."""
import sys, math; from pathlib import Path
sys.dont_write_bytecode = True; HD = Path(__file__).resolve().parent; sys.path[:0] = [str(HD), str(HD.parent / "L")]
import torch, fixed; from jets import Net
torch.set_num_threads(2); torch.set_default_dtype(torch.float64); good = True
def ok(nm, v, tol=1e-14): global good; good &= v < tol; print("ok  " if v < tol else "FAIL", f"{nm}: {v:.1e}")
def clean(net, h):
    H = [h]
    for k in range(net.N): h = net.fix(h + net.raw(0, k, h), k); H.append(h)
    return H
class Two(Net):
    """agent 2, section 3: z = g1 + b g2 - .05 g1 g2. Site 1: F = 0, E = 1. Site 2: F = 0, E(h) = b - .05 h. Site 0 is never coded"""
    N = 3
    def __init__(s, b, a=-.05): s.b, s.a = b, a
    def raw(s, which, k, h): return torch.zeros_like(h) if not which or k == 0 else torch.ones_like(h) if k == 1 else s.b + s.a * h
Lz = lambda z: math.log(math.cosh(z / 2))
print("A. two branches, L = log cosh(z / 2)\n     b      z real   z fixed   L real    L fixed   sum solo  gap real   gap fixed  L fixed - L real")
for b in (.03, .07):
    net = Two(b); H = clean(net, torch.zeros(1)); src = {k: fixed.source(net, k, H[k]) for k in (1, 2)}; f = lambda *m: float(fixed.forward(net, H, ("o",) + m, src))
    zr, zf, s1, s2 = f("r", "r"), f("f", "f"), f("r", "o"), f("o", "r"); S = Lz(s1) + Lz(s2)
    print(f"   {b:.2f}  {zr:9.6f} {zf:9.6f} {Lz(zr):9.6f} {Lz(zf):9.6f} {S:9.6f} {Lz(zr) - S:+.6f}  {Lz(zf) - S:+.6f}  {Lz(zf) - Lz(zr):+.6f}")
    ok("real z = 1 + b - .05", abs(zr - (1 + b - .05))); ok("fixed z = 1 + b, so z real - z fixed is the cross term -.05 exactly", max(abs(zf - (1 + b)), abs(zr - zf + .05)))
    ok("one branch alone: fixed = real", max(abs(f("f", "o") - s1), abs(f("o", "f") - s2))); ok("first branch fixed, second live = real (clean input)", abs(f("f", "r") - zr)); ok("second branch fixed, first live = both fixed", abs(f("r", "f") - zf))
class Deep(Net):
    """random residual MLPs with a nonlinear original map and the first coordinate line playing the stored position"""
    def __init__(s, N, d, eps, seed): g = torch.Generator().manual_seed(seed); r = lambda *x: torch.randn(*x, generator=g); s.N = N; s.U = [r(d, d) * .7 / d ** .5 for _ in range(N)]; s.W = [r(d, d) * .7 / d ** .5 for _ in range(N)]; s.V = [w + eps * r(d, d) / d ** .5 for w in s.W]; s.C = None
    def raw(s, which, k, h): n = h / ((h * h).mean(-1, keepdim=True) + 1e-6).sqrt(); return torch.tanh(n @ s.U[k]) @ (s.V if which else s.W)[k] + .1 * h.mean(1, keepdim=True)
    def fix(s, h, k): return h if s.C is None else torch.cat([s.C[k + 1][:, :1], h[:, 1:]], 1)
print("B. random residual network, 8 groups, width 16, 5 positions, first position stored")
net = Deep(8, 16, .4, 3); H = clean(net, torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(1))); net.C = H; src = {k: fixed.source(net, k, H[k]) for k in range(1, 8)}
m = lambda s: ["o"] + list(s); nr = lambda a, b: float((a - b).norm()); real = fixed.forward(net, H, m("rrrrrrr"), src); fs = fixed.forward(net, H, m("fffffff"), src)
h = H[1]; hc = H[1]                                                                                       # the definition written out by hand, clean stream recomputed beside
for k in range(1, 8):
    e = net.raw(1, k, hc) - net.raw(0, k, hc); h = h + net.raw(0, k, h) + e; h[:, 0] = H[k + 1][:, 0]; hc = hc + net.raw(0, k, hc); hc[:, 0] = H[k + 1][:, 0]
ok("all fixed against the definition by hand", nr(fs, h), 1e-12); print(f"     distance fixed to real {nr(fs, real):.3f}, real to clean {nr(real, H[-1]):.3f}: the two models differ, the check is not empty")
ok("each group alone: fixed = real", max(nr(fixed.forward(net, H, fixed.only(i, 'f', 8), src), fixed.forward(net, H, fixed.only(i, 'r', 8), src)) for i in range(1, 8)), 1e-12)
ok("group 1 fixed, rest live = real", nr(fixed.forward(net, H, fixed.only(1, "f", 8, "r"), src), real), 1e-12)
bug = {}; hb = H[1]
for k in range(1, 8): bug[k] = net.raw(1, k, hb) - net.raw(0, k, hb); hb = net.fix(hb + net.raw(0, k, hb) + bug[k], k)
d = nr(fixed.forward(net, H, m("fffffff"), bug), fs); print(f"     planted bug, sources read on the damaged stream: gives the real model ({nr(fixed.forward(net, H, m('fffffff'), bug), real):.1e}), {d:.3f} away from the fixed one"); good &= d > .01
print("C. variant sets"); cnt = {v: sum(x == "f" for x in fixed.modes(v)) for v in fixed.VAR}; print("    ", cnt)
good &= cnt == dict(REAL=0, FS=55, FS_early=27, FS_late=28, FS_attn=27, FS_mlp=28) and all(({k for k in range(56) if fixed.modes(a)[k] == "f"} | {k for k in range(56) if fixed.modes(b)[k] == "f"}) == set(range(1, 56)) for a, b in (("FS_early", "FS_late"), ("FS_attn", "FS_mlp")))
print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
