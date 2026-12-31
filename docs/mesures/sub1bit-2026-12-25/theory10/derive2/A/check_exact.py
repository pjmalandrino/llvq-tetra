"""Tasks 2a to 2d, the generalised T of Step 5, and the finite-difference stencil. 24 nets: the 24 depth orders of a, b, c, d, seeds 0 to 23."""
from itertools import permutations
from toy_a import *
ORD = ["".join(p) for p in permutations("abcd")]; rel = lambda a, b: float((a - b).norm() / b.norm()); u0, v0 = torch.tensor(.2113), torch.tensor(.7887); mx = lambda x: f"max {max(x):.1e}"; md = lambda x: f"median {sorted(x)[len(x) // 2]:.3g} max {max(x):.3g}"
KS = {}
for path in "ow":
    nets = [Net(i, .5, o, path) for i, o in enumerate(ORD)]; R = {k: [] for k in ("first", "firstT", "cutT", "cutD", "pair", "nop0", "nop0out", "share")}
    for n in nets:
        f, fu, fv, fx, di, _ = n.closed(u0, v0); Z, ZT = n.mixed(u0, v0), n.mixed(u0, v0, "T"); a, b = n.first(u0, v0), n.first(u0, v0, "T")
        R["first"].append(max(rel(fu, a[0]), rel(fv, a[1]))); R["firstT"].append(max(rel(b[0], a[0]), rel(b[1], a[1]))); R["cutT"].append(rel(ZT, fx)); R["cutD"].append(rel(Z - ZT, di))
        R["pair"].append(rel(sum(n.pairs(u0, v0).values()), di)); R["nop0"].append(rel(sum(n.pairs(u0, v0, p0src=False).values()), di)); R["nop0out"].append(rel(sum(n.pairs(u0, v0, readp0=False).values()), di)); R["share"].append(float(di.norm() / Z.norm()))
    print(f"== path {path}, 24 nets, one node, eps .5"); print("  recursion's f_u, f_v against AD:", mx(R["first"])); print("  T's f_u, f_v against FULL's:", mx(R["firstT"]))
    print("  2b Z_T against FIXED:", mx(R["cutT"])); print("  2b Z - Z_T against DIRECT:", mx(R["cutD"])); print("  |DIRECT| / |Z|:", md(R["share"]))
    print("  2c sum of the four pairs against DIRECT:", mx(R["pair"])); print("  2c same WITHOUT P0 on the source E_j, the letter of Step 3:", md(R["nop0"])); print("  2c same without P0 on the response J_E x only:", mx(R["nop0out"]))
    for q in (2, 3, 6, 10):
        g = [abs(float(integral(n, q).sum() - n.C4())) for n in nets]; print(f"  2a |int(GN + NL) - C|, {q} x {q} Gauss: median {sorted(g)[12]:.1e} max {max(g):.1e}; median |C| {sorted(abs(float(n.C4())) for n in nets)[12]:.1e}")
print("== 2c, which Jacobians enter. E_j replaced by E_j + (h - h*_j) K: same value at the node, another Jacobian. Relative move of each object, path o")
print("   order  gated group changed (rank)  DIRECT   pairs where it is upstream   other pairs")
g_ = torch.Generator().manual_seed(99)
up = []; first_ = []; later = []
for i, o in enumerate(ORD):
    n = Net(i, .5, o); base = n.pairs(u0, v0); H = n.node(u0, v0)[0][1]; tot = sum(base.values())
    for r, x in enumerate(o):
        n.extra = {n.G[x]: (.5 * torch.randn(D, D, generator=g_) / D ** .5, H[n.G[x]])}; new = n.pairs(u0, v0); a = rel(sum(new.values()), tot); U_ = [rel(new[p], base[p]) for p in base if x in p and n.G[x] == min(n.G[p[0]], n.G[p[1]])]; O_ = [rel(new[p], base[p]) for p in base if not (x in p and n.G[x] == min(n.G[p[0]], n.G[p[1]]))]
        up += U_; (first_ if r == 0 else later).append(a)
        if o in ("abcd", "adbc", "badc"): print(f"   {o}   {x} (rank {r + 1})                {a:8.1e}  {max(U_) if U_ else float('nan'):8.1e}                    {max(O_) if O_ else float('nan'):8.1e}")
    n.extra = {}
print("   over 24 orders: pair terms where the changed group is the upstream one:", mx(up), "| whole DIRECT, shallowest gated group changed:", mx(first_), "| whole DIRECT, any other gated group changed:", md(later), f"min {min(later):.1e}")
print("== 2d, map model E = e + [F(h) - F(H)] A, 24 nets")
R = {k: [] for k in ("J", "cut", "d0", "e0", "T0", "eA", "dA", "fx")}
for i, o in enumerate(ORD):
    n = Net(i, .5, o, kind="map"); H = n.node(u0, v0)[0][1]; x = torch.randn(L, D, generator=g_)
    for k in range(N): R["J"].append(rel(jvp(lambda h: n.E(k, h), (H[k],), (x,))[1], jvp(lambda h: n.F(k, h), (H[k],), (x,))[1] @ n.A[k]))
    f, _, _, fx, di, ye = n.closed(u0, v0); R["cut"].append(rel(n.mixed(u0, v0) - n.mixed(u0, v0, "T"), di)); R["eA"].append(float(ye.norm() / fx.norm())); R["dA"].append(float(di.norm() / fx.norm()))
    m = Net(i, .5, o, kind="map", amap=0.); _, _, _, fx0, d0, ye0 = m.closed(u0, v0); R["d0"].append(float(d0.norm())); R["e0"].append(float(ye0.norm())); R["T0"].append(rel(m.mixed(u0, v0), m.mixed(u0, v0, "T"))); R["fx"].append(rel(fx0, fx))
print("  J_E against (output-side A) J_F:", mx(R["J"])); print("  Z - Z_T against DIRECT:", mx(R["cut"])); print("  A on: |D2E share| / |FIXED|", md(R["eA"]), "; |DIRECT| / |FIXED|", md(R["dA"]))
print("  A = 0: |DIRECT|", mx(R["d0"]), "; |D2E share|", mx(R["e0"]), "; Z against Z_T", mx(R["T0"])); print("  A = 0 also moves what is left of FIXED (transport and node state): relative move", md(R["fx"]))
print("== stencil of frozen.py (S5, diffs) at the node, path o, relative error of the finite difference on Z, Z_T, Z - Z_T")
for h in (.2, .1, .05, .025):
    a, b, c = [], [], []
    for i, o in enumerate(ORD):
        n = Net(i, .5, o); nd = n.node(u0, v0)[0]; fd = lambda m: sum(s1 * s2 * n.fwd(u0 + h * s1, v0 + h * s2, m, nd) for s1 in (1, -1) for s2 in (1, -1)) / (4 * h * h)
        Z, ZT = n.mixed(u0, v0), n.mixed(u0, v0, "T"); x, y = fd("full"), fd("T"); a.append(rel(x, Z)); b.append(rel(y, ZT)); c.append(rel(x - y, Z - ZT))
    print(f"  h {h}: Z {md(a)} | Z_T {md(b)} | direct {md(c)}")
