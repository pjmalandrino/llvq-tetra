"""CPU checks of jets.py, float64, no real weights, no text. usage: toy.py > toy_check.txt
A. agent 2's two-branch example (plan, section 3)   B. agent 2's Game class, trained-size MLP net, 3 coders, terms and depth profile   C. tiny random Qwen3 (28 layers, 55 gates): stencils, planted bugs, closures"""
import os, sys, copy; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); KIT = Path("/Users/pjmalandrino/llvq-sub1bit-runs/agent2-2026-12-31/kit"); sys.path.insert(1, str(KIT))
import numpy as np, torch; from jets import *; import jets
torch.set_num_threads(4); torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64)
gl = lambda n: [(.5 + x / 2, w / 2) for x, w in zip(*np.polynomial.legendre.leggauss(n))]
def path(net, h, a, n, **kw):
    """I_X(a) for every column, B x cols, and the sites"""
    T_, S_ = 0, 0
    for t, w in gl(n): tot, si, _ = node(net, h, [t * y for y in a], a, **kw); T_ = T_ + w * (1 - t) * tot; S_ = S_ + w * (1 - t) * si
    return T_, S_
ok = True
def chk(name, gap, tol): global ok; good = gap < tol; ok &= good; print(f"  {'ok  ' if good else 'FAIL'} {name}: {gap:.1e} (tolerance {tol:.0e})")

print("A. two scalar branches, h0 = 1, F1 = -1, F2 = h - 10b, E1 = 1/2, E2 = -(h - 10b)/10")
class Two(Net):
    N = 2
    def __init__(s, b): s.b = b; s.E = torch.tensor([[1.], [0.]]); s.bias = torch.tensor([10 * b, 0.]); s.lp = torch.full((1, 1, 2), .5).log()
    def branch(s, which, k, j, second, at=None):
        if k == 0: c = (-1., -.5)[which]; return Jet(torch.full_like(j.v, c), None if j.d is None else torch.zeros_like(j.v))
        c = (1., .9)[which]; return Jet(c * (j.v - 10 * s.b), None if j.d is None else c * j.d)
for b, want in ((.03, (.115533, .120227, -.000605, -.004089, -.004694)), (.07, (.124775, .120727, .008292, -.004244, .004048))):
    net = Two(b); h = torch.ones(1, 1, 1); D_, _ = path(net, h, [1., 1.], 24); s = [path(net, h, a, 24)[0] for a in ([1., 0.], [0., 1.])]; L1 = float(path_loss(net, h, [1., 1.])); Ls = sum(float(path_loss(net, h, a)) for a in ([1., 0.], [0., 1.]))
    got = (L1, Ls, float(D_[0, 0] - s[0][0, 0] - s[1][0, 0]), float(D_[0, 1]), L1 - Ls); print(f"  b = {b}: L, sum of solo, gap_G, I_D, gap =", [f"{x:.6f}" for x in got], "solo I_D", float(s[0][0, 1]), float(s[1][0, 1])); chk("largest gap to the table of the plan", max(abs(x - y) for x, y in zip(got, want)), 6e-7); chk("closure of the level", abs(float(D_[0, :3].sum()) - L1), 1e-12)

print("B. agent 2's Game (8 SiLU MLPs, width 32, RMSNorm 1e-5), against Game.split")
import theory as th; from base import fw as _fw
class Kit(Net):
    def __init__(s, g): s.g = g; t = torch.from_numpy; s.U, s.W, s.de = t(g.U), t(g.W), t(g.de); s.E = t(g.B).T; s.lp = t(g.logp)[None]; s.N = th.L; s.NP = len(g.x)
    def branch(s, which, k, j, second, at=None):
        n = rms(j, 1., 1e-5, "norm", second); W = s.W[k] + which * s.de[k]; return silu(n.lin(lambda x: x @ s.U[k]), "act", second).lin(lambda x: x @ W)
    head = lambda s, h: rms_parts(h, 1e-5)[1]
    head_j = lambda s, h, x: rms_j(*rms_parts(h, 1e-5), x)
    head_t = head_j
    head_h = lambda s, h, x: rms_h(*rms_parts(h, 1e-5), x)
rng = np.random.default_rng(5); M = th.make(np.random.default_rng(76100))[1]; xx = rng.normal(size=(64, th.D)); one = np.ones(th.L)
for kind in ("mask", "gain", "round"):
    de = -.5 * M[1] if kind == "gain" else th.compression(M, kind, np.random.default_rng(9)); g = th.Game(M, xx, de); net = Kit(g); h = torch.from_numpy(xx)[None]; worst = 0.
    for t in (.1, .5, .9):
        ref, (z, zu, zv, zd, zk, con) = g.split(t * one, one, one, details=True); tot, si, ex = node(net, h, [t] * th.L, [1.] * th.L, forward=True)
        worst = max(worst, abs(float(tot[0, 0]) - ref["G"]), abs(float(tot[0, 1]) - ref["D"]), abs(float(tot[0, 2:7].sum()) - ref["K"]), np.abs(si[0, :, 0].numpy() - con).max(), max(abs(float(ex["fwd"][y][0] - si[0, :, SITE.index(y)].sum())) for y in ex["fwd"]))
    D_, _ = path(net, h, [1.] * th.L, 12); chk(f"{kind}: G, D, K, D a site, and forward against adjoint, 3 nodes", worst, 1e-12); chk(f"{kind}: closure of the level, 12 nodes, L = {float(path_loss(net, h, [1.] * th.L)):.4f}", abs(float(D_[0, :7].sum() - path_loss(net, h, [1.] * th.L))), 1e-10)

print("C. tiny random Qwen3 (28 layers, width 32, 4 heads, 2 k/v heads), 2 windows of 48 random tokens, float64")
torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
torch.set_default_dtype(torch.float32); cfg = Qwen3Config(hidden_size=32, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa"); org = Qwen3Model(cfg).eval()
for n, p in org.named_parameters():
    p.requires_grad_(False)
    if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (1. if "o_proj" not in n and "down" not in n else 1.6))
    elif "norm" in n: p.mul_(1 + .3 * torch.randn_like(p))                       # learned weights away from 1
org.embed_tokens.weight.normal_(0, .35); cod = copy.deepcopy(org); T_ = 48; X = torch.randint(0, 211, (2, T_)); pe = org.rotary_emb(torch.zeros(1, 1, 32), torch.arange(T_)[None])
for l, b in enumerate(cod.layers):
    for n, p in b.named_parameters():
        if n.endswith("_proj.weight") and not (l == 0 and "attn" in n): p.data = .75 * p + .25 * p.sign() * p.abs().mean()
def hf(M, k, h): b = M.layers[k // 2]; return b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0] if k % 2 == 0 else b.mlp(b.post_attention_layernorm(h))
hh = org.embed_tokens(X); w = max(float((qwen_group(M.layers[k // 2], k % 2, Jet(hh), pe, False).v - hf(M, k, hh)).norm() / hf(M, k, hh).norm()) for M in (org, cod) for k in range(56)); chk("explicit group against transformers' own forward, float32, 112 groups", w, 1e-5)
torch.set_default_dtype(torch.float64); org.double(); cod.double(); pe = tuple(x.double() for x in pe); E = org.embed_tokens.weight.data; ix = torch.arange(1, T_ - 1, 4); N = 56
def make_net(cls=QwenNet):
    h = org.embed_tokens(X); H = [h]
    for k in range(N): h = h + qwen_group(org.layers[k // 2], k % 2, Jet(h), pe, False).v; H.append(h)
    f = org.norm.weight * rms_parts(h, org.norm.variance_epsilon)[1]; return cls(org, cod, pe, E, (f[:, ix] @ E.T).log_softmax(-1), [x[:, 0] for x in H], ix), H
net, H = make_net(); a = [0.] + [1.] * 55; h0 = H[0]; Lf = lambda t: path_loss(net, h0, [t * y for y in a]); L1 = Lf(1.); print("  L(1) a window", L1.tolist(), " L(0)", Lf(0.).abs().max().item())
d2 = lambda f, t, e: (-f(t + 2 * e) + 16 * f(t + e) - 30 * f(t) + 16 * f(t - e) - f(t - 2 * e)) / (12 * e * e)
t = .45; g = [t * y for y in a]; tot, si, ex = node(net, h0, g, a, forward=True); size = float(tot[:, :7].abs().max()); full = tot[:, :7].sum(1)
chk("G + D + K against the second difference of L, over the largest term", float((d2(Lf, t, .002) - full).abs().max()) / size, 1e-6)
chk("forward recursion against adjoint, D and the 4 K types", max(float((ex["fwd"][y] - si[..., SITE.index(y)].sum(1)).abs().max()) for y in SITE) / size, 1e-12)
R = lambda e: ((net.pick(net.head(ex["h"] + e * ex["x"])) @ E.T) * (((net.pick(net.head(ex["h"])) @ E.T).softmax(-1) - net.lp.exp()) / net.NP)).flatten(1).sum(1)
chk("K_head, agent 2's formula with the learned weight, against the second difference of the last norm alone", float((d2(R, 0., .003) - tot[:, 2]).abs().max()) / size, 1e-7)
def var_state(t2, lin, froz):
    """state at t2 with the stream norms linearised at the node (lin) and / or the gated jumps answering as variant T of frozen.py (froz)"""
    h = h0
    for k in range(N):
        at = ex["hs"][k] if lin else None; o = net.branch(0, k, Jet(h), False, at).v
        if k == 0: h = net.fix(h + o, k); continue
        J = net.branch(1, k, Jet(h), False, at).v - o
        if froz: e = net.raw(1, k, ex["hs"][k]) - net.raw(0, k, ex["hs"][k]); J = t * J + (t2 - t) * e
        else: J = t2 * J
        h = net.fix(h + o + J, k)
    return net.pick(net.head(h))
r = ((net.pick(net.head(ex["h"])) @ E.T).softmax(-1) - net.lp.exp()) @ E / net.NP; nl = lambda lin, froz: (d2(lambda u: var_state(u, lin, froz), t, .004) * r).flatten(1).sum(1); FULL_, LIN, FRO = nl(0, 0), nl(1, 0), nl(0, 1)
chk("D + K against <q - p, z''>", float((FULL_ - tot[:, 1:7].sum(1)).abs().max()) / size, 1e-5); chk("K_norm against FULL minus norms linearised at the node", float((FULL_ - LIN - tot[:, 3]).abs().max()) / size, 1e-5); chk("D against FULL minus variant T (lab: DIRECT), K = FIXED", float((FULL_ - FRO - tot[:, 1]).abs().max()) / size, 1e-5)
tf, sf, _ = node_fast(net, h0, g, a); chk("fast pass (adjoint inside the group) against the channel pass, all terms and sites, diagonal", max(float((tf - tot).abs().max()), float((sf - si).abs().max())) / size, 1e-12)
e = net.zero(net.raw(1, 5, H[5]) - net.raw(0, 5, H[5])); z0 = [0.] * N; r1, r2 = (fn(net, H[6] + .3 * e, z0, z0, k0=6, x=e) for fn in (node, node_fast)); chk("the same on a solo path", max(float((u - v).abs().max()) for u, v in zip(r1[:2], r2[:2])), 1e-12)
print("  terms at t = .45, window 0:", {c: round(float(v), 6) for c, v in zip(COLS, tot[0])})
print("  planted bugs, what the checks see (must be large):")
class NoP(QwenNet): zero = lambda s, x: x
b1 = node(make_net(NoP)[0], h0, g, a)[0]; print(f"    projector dropped from tangent and adjoint: closure of L'' off by {float((b1[:, :7].sum(1) - full).abs().max()) / size:.1e}")
print(f"    factor 2 forgotten: off by {float((tot[:, 1] / 2).abs().max()) / size:.1e}")
for n in (4, 6, 8, 12, 24, 48): I, _ = path(net, h0, a, n); e_ = float((I[:, :7].sum(1) - L1).abs().max()); print(f"  closure of the level, {n:2d} nodes: {e_:.1e} nat")
chk("closure of the level at 48 nodes (random weights and a sign code make a rough path: the error above is quadrature)", e_, 1e-5)
print("  solo rays, sites 1, 2, 21, 54, 55 (stream starts after the coded group, original network after it):")
for i in (1, 2, 21, 54, 55):
    e = net.zero(net.raw(1, i, H[i]) - net.raw(0, i, H[i])); ai = [float(k == i) for k in range(N)]; Li = path_loss(net, h0, ai); err = []
    for n in (8, 32):
        I = 0
        for t2, w2 in gl(n): I = I + w2 * (1 - t2) * node(net, H[i + 1] + t2 * e, [0.] * N, [0.] * N, k0=i + 1, x=e)[0]
        err.append(float((I[:, :7].sum(1) - Li).abs().max()))
        if n == 8: J, _ = path(net, h0, ai, 8); chk(f"site {i}: I_D = 0 on the full path, and ray = full path, 8 nodes", max(float(J[:, 1].abs().max()), float((I - J)[:, :7].abs().max())), 1e-9)
    chk(f"site {i}: closure against L(e_i) at 32 nodes (at 8 nodes: {err[0]:.1e})", err[1], 1e-6)
print("D. the lab's square against the diagonal, two-branch example (the convention difference of SPEC.md section 3)")
for b in (.03, .07):
    z = lambda u, v: u + b * v - .05 * u * v; Q = gl(24); c = lambda x: .25 / np.cosh(x / 2) ** 2; r = lambda x: .5 * np.tanh(x / 2)
    GNq = sum(wu * wv * c(z(u, v)) * (1 - .05 * v) * (b - .05 * u) for u, wu in Q for v, wv in Q); Dq = sum(wu * wv * r(z(u, v)) * -.05 for u, wu in Q for v, wv in Q); L_ = lambda u, v: np.log(np.cosh(z(u, v) / 2)); gap = L_(1, 1) - L_(1, 0) - L_(0, 1)
    ID = sum(w * (1 - t) * 2 * -.05 * r(z(t, t)) for t, w in Q); print(f"  b = {b}: gap {gap:+.6f} | square: GN {GNq:+.6f}, DIRECT {Dq:+.6f} | diagonal: gap_G {gap - ID:+.6f}, I_D {ID:+.6f}"); chk("the square closes too", abs(GNq + Dq - gap), 1e-12); chk("at one state D(t) = 2 DIRECT_uv(t, t)", abs(2 * -.05 * r(z(.4, .4)) + .05 * np.tanh(z(.4, .4) / 2)), 1e-15)
print("ALL OK" if ok else "SOME CHECK FAILED"); sys.exit(not ok)
