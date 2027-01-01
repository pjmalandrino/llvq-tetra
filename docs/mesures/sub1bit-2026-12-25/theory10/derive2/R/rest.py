"""The sign of the REST part of the direct term, on bare ordered pairs (j upstream, k downstream). Definitions in SPEC.md.
usage: rest.py gate | old | new
Imports P/swap.py, frozen.py, curv.py and L/jets.py unchanged. gate prints no gamma, no overlap sign and no scalar-gain value of any panel.
v = the logit move of J_E_k d_j, pushed forward once a pair by exact Jacobian products through the live node network. Everything else is a contraction with v:
  a = q(k off) - q(k and j off)    b = q(k and j off) - p    U = a'v = E_up    R = b'v = E_rest    <x, y> = sum_i x_i y_i / mu_i, mu = (p + q(k off) + q(k and j off)) / 3
  bg = qg(k and j off) - p, qg = a network where every OTHER coded group m answers (1 + g_m s_m) F_m; v is untouched. bc = the same with one gain a type."""
import sys, time
sys.dont_write_bytecode = True; sys.path[:0] = ["/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P", "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/L"]
import jets, swap, curv as _cv, frozen
from swap import *
RD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/R"); LD = PD.parent / "L"; OUT = RD; _cv.TOP = RD; NSG = 8; RTOL = 1e-3
CR = ["E", "OWN", "U", "R", "aa", "ab", "bb", "vv", "GUT", "RG", "gg", "bg", "RC", "cc", "bc", "KL", "KLG", "KLC"] + [f"SB{i}" for i in range(NSG)] + [f"SG{i}" for i in range(NSG)]
NEWQ = json.loads((PD / "quads.json").read_text())["quads"]; REF = ["E", "E_own", "E_up", "E_rest"]
SEALED = ("LINES.md", "rest.py", "read_rest.py", "run_rest.sh", str(LD / "jets.py"), str(PD / "one.npz"), str(PD / "real.npz"))
def check_seal_r(top=RD):
    """old and new refuse without LINES.md and SEAL.sha256, or if a listed file changed. P's own seal covers swap.py, frozen.py, curv.py, the maps, both lots and the panels"""
    for f in ("LINES.md", "SEAL.sha256"):
        if not (top / f).exists(): raise SystemExit(f"NOT SEALED: {top / f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (top / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in SEALED:
        if seal.get(f) != sha(top / f): raise SystemExit(f"NOT SEALED: {f} is absent from SEAL.sha256 or changed")
    check_seal()
def pairs_of(q): return [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS]

# ------------------------------------------------------------------------------------------------ the direct logit vector
def zero0(x): return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:]], 1)
def push(nd, k, x):
    """x at the output of group k -> its move of the final normed state at the scored positions. Exact Jacobian products at the node's stream, no stencil"""
    x = zero0(x); pe = _cv.P
    for i in range(k + 1, N):
        h = nd.h[i]; t = lambda M: jets.qwen_fwd(M.layers[i // 2], i % 2, h, x, pe)[1]
        if i in nd.P.rest: d = t(org)
        elif i in nd.g: o = t(org); d = o + nd.g[i] * (t(cod) - o)
        else: d = t(cod)
        x = zero0(x + d)
    r, n = jets.rms_parts(nd.h[N][:, ix], org.norm.variance_epsilon); return org.norm.weight * jets.rms_j(r, n, x[:, ix])

# ------------------------------------------------------------------------------------------------ the scalar-gain network
class Gain:
    """original network where group m answers (1 + g_m s_m) F_m(h): g_m = 1 in the context, the node's gate for the two other gated groups, 0 for j, k and the restored ones. Its own stream, position 0 reset as everywhere"""
    def __init__(s, c, q, T_, sv):
        s.c, s.q, s.rest, s.sv = c, q, set(T_), sv; s.k0 = min(q.values()); h = c["H"][1]
        for m in range(1, s.k0): h = s.step(m, h, [0. if m in s.rest else 1.])
        s.h0 = h
    def step(s, m, h, g): f = 1 + h.new_tensor(g).repeat_interleave(s.c["B"]) * float(s.sv[m - 1]); return fix0(h + f[:, None, None] * raw(org, m, h), s.c["c0"][m + 1].repeat(len(g), 1))
    def states(s, node, prs):
        """one state a pair (j and k at 0), pairs x B x NPOS x D"""
        h = s.h0.repeat(len(prs), 1, 1)
        for m in range(s.k0, N): h = s.step(m, h, [0. if m in s.rest or m in pr else node.get(m, 1.) for pr in prs])
        return org.norm(h)[:, ix].view(len(prs), s.c["B"], NPOS, D)
def common(sv):
    """one gain a type: the plain mean of s over the coded groups of that type"""
    k = torch.arange(1, N); o = sv.clone()
    for z in (0, 1): o[k % 2 == z] = sv[k % 2 == z].mean()
    return o
def signs(V): return torch.from_numpy(np.random.default_rng(20261231).integers(0, 2, (V, NSG)).astype(np.float32) * 2 - 1)        # one sign a token of the vocabulary and seed, the same at every position, window and pair

# ------------------------------------------------------------------------------------------------ contractions
def contract(E_, S, p, q, qk, qjk, qg, qc, V):
    """one pair, node and window. Distributions: positions x vocabulary; V: positions x D. returns len(CR) values, means over positions"""
    mu = (p + qk + qjk) / 3; im = torch.where(mu > 0, 1 / mu, torch.zeros_like(mu)); a, b, g, c = qk - qjk, qjk - p, qg - p, qc - p; con = lambda x: ((x @ E_) * V).sum(-1); ip = lambda x, y: (x * y * im).sum(-1)
    v = V @ E_.T; v = v - (mu * v).sum(-1, keepdim=True); aa, ab, bb, gg, U = ip(a, a), ip(a, b), ip(b, b), ip(g, g), con(a); lp = p.clamp_min(1e-38).log(); kl = lambda x: (p * (lp - x.clamp_min(1e-38).log())).sum(-1)
    out = [con(q - p), con(q - qk), U, con(b), aa, ab, bb, (mu * v * v).sum(-1), torch.where(aa > 0, ab / aa, torch.zeros_like(aa)) * U, con(g), gg, ip(b, g), con(c), ip(c, c), ip(b, c), kl(qjk), kl(qg), kl(qc)]
    for x, n in ((b, bb), (g, gg)): m = x @ S; out += list((((x * v) @ S) * (n[:, None] / (n[:, None] - m * m).clamp_min(1e-30)).sqrt()).unbind(-1))   # signs flipped, sum put back to 0, norm in the mu metric put back, token by token
    return torch.stack(out).cpu().double().mean(1).numpy()
def panel_node(c, q, T_, u, v, G, S, eta=ETA):
    """4 bare pairs x B x columns. G: the two Gain networks (own gain a group, one gain a type)"""
    nd = Node(c, q, T_, u, v); prs = pairs_of(q); src = {}; [src.setdefault(j, set()).add(k) for j, k in prs]; Y = np.zeros((4, c["B"], len(CR)))
    V = {(j, k): push(nd, k, e[0]) for j, ks in src.items() for k, e in nd.responses(j, ks, eta).items() if k in ks}; st = {x: nd.off(x) for x in sorted({(k,) for _, k in prs} | set(prs))}; fg = [g.states(nd.g, prs) for g in G]; sm = lambda f: (f @ E.T).softmax(-1)
    for w in range(c["B"]):
        p = c["lp"][w].exp(); qn = sm(nd.f[w]); qk = {k: sm(st[(k,)][w]) for k in {k for _, k in prs}}
        for i, (j, k) in enumerate(prs): Y[i, w] = contract(E, S, p, qn, qk[k], sm(st[(j, k)][w]), sm(fg[0][i, w]), sm(fg[1][i, w]), V[j, k][w])
    return Y
def against(Y, w):
    """largest gap of E, OWN, U, R to P/one.npz over pairs and windows, each over that column's rms there"""
    return (np.abs(Y[..., :4] - w).max((0, 1)) / np.sqrt((w ** 2).mean((0, 1)))).tolist()
def oneref(one, id_, ni, i): return one["Y"][[str(x) for x in one["ids"]].index(id_), ni][:, i:i + BS][..., [[str(x) for x in one["cols"]].index(n) for n in REF]]
def gains(c, q, T_, sv): return [Gain(c, q, T_, x) for x in (sv, common(sv))]
def sync():
    if DEV == "mps": torch.mps.synchronize()

# ------------------------------------------------------------------------------------------------ gate
def gate(X, sv, one, S, olds=(("q15s", 0), ("q11s", 3)), first="n00", XP=None):
    """old panels: E, OWN, E_up, E_rest against P/one.npz. The gain network at s = 0. Sizes of a and of the numerical noise. No gamma, no sign of <a, b>, no gain value is printed"""
    G = {}; c = clean_pass(X)
    for id_, ni in olds:
        p = PP[id_]; q, T_ = p["q"], ctx(p); gn = gains(c, q, T_, sv); sync(); t0 = time.perf_counter(); Y = panel_node(c, q, T_, *NODES[ni], gn, S); sync(); dt = time.perf_counter() - t0; g = against(Y, oneref(one, id_, ni, 0)); say(id_, f"node {ni}: {dt:.1f} s, gap over rms to P/one.npz", dict(zip(REF, (f"{x:.1e}" for x in g))))
        for n, x in zip(REF, g):
            if n != "E_own": G[f"{id_} {n} against P/one.npz, 4 pairs x {c['B']} windows (limit {RTOL})"] = (x, RTOL)
        G[f"{id_} own + up + rest against E, over rms (limit {RTOL})"] = (float(np.abs(Y[..., 1:4].sum(-1) - Y[..., 0]).max() / np.sqrt((Y[..., 0] ** 2).mean())), RTOL)
        m = Y[..., 4:8].mean(1); say(id_, "|a| / |b| in the mu metric, a pair", np.sqrt(m[:, 0] / m[:, 2]).round(3).tolist())
        nd = Node(c, q, T_, *NODES[ni]); j, k = pairs_of(q)[0]; f2 = nd.off((j, k)); f1 = Panel(c, q, T_, "real").run([nd.g | {j: 0., k: 0.}, nd.g | {k: 0.}], "full"); f3 = nd.off((k,)); nz = []; al = []
        for w in range(c["B"]): x, y, z = ((f[w] @ E.T).softmax(-1) for f in (f2, f1[0], f3)); im = 1 / ((x + z) / 2).clamp_min(1e-38); nz.append(float(((x - y) ** 2 * im).sum(-1).mean())); al.append(float(((z - x) ** 2 * im).sum(-1).mean()))
        G[f"{id_} numerical noise of q(j and k off), two codes, over |a| (limit .01)"] = (float(np.sqrt(np.mean(nz) / np.mean(al))), .01)
    z = Gain(c, q, T_, torch.zeros(N - 1)).states(nd.g, [(j, k)])[0]; G["gain network with every s = 0 against the clean final state, relative (limit 1e-5)"] = (float((z - c["f"]).norm() / c["f"].norm()), 1e-5)
    sync(); t0 = time.perf_counter(); km = min(k for _, k in pairs_of(q)); push(nd, km, nd.h[km]); sync(); t1 = time.perf_counter(); gn[0].states(nd.g, pairs_of(q)); sync(); t2 = time.perf_counter(); say(id_, f"one push {t1 - t0:.2f} s, one gain network of 4 pairs {t2 - t1:.2f} s")
    if first:
        p = next(p for p in NEWQ if p["id"] == first); assert p["first"] == 1; del c; empty(); c = clean_pass(XP); t0 = time.perf_counter(); Y = signed(panel_node(c, p["q"], p["T"], *NODES[1], gains(c, p["q"], p["T"], sv), S))[:, 0]; z = np.load(PD / "real.npz"); O = z["O"][[str(x) for x in z["ids"]].index(first), 1, :len(Y)]; D_ = (O[..., 1] - O[..., 2]).mean(-1)
        say(first, f"node 1 (group 1 in it, new windows): {time.perf_counter() - t0:.1f} s. REPORTED, DIRECT in pair form (eta .1) against P/real.npz (stencil h = .2), 1e-3 nat", (1e3 * Y).round(2).tolist(), (1e3 * D_).round(2).tolist())
    for n, (x, lim) in G.items(): say("gate", "ok  " if x <= lim else "FAIL", n, f"{x:.2e}")
    return [n for n, (x, lim) in G.items() if not x <= lim]

# ------------------------------------------------------------------------------------------------ stages
def stage(st, pan, X, sv, S, one=None):
    """pan: list of (id, q, T). one: P/one.npz, then E, E_up and E_rest are compared at every node and batch and the run stops on a gap above RTOL"""
    W = len(X); Y = np.full((len(pan), 4, 4, W, len(CR)), np.nan); pn = OUT / f"{st}.partial.npz"; i0 = 0; worst = 0.; t0 = time.perf_counter()
    if pn.exists(): z = np.load(pn); i0, Y, worst = int(z["done"]), z["Y"], float(z["worst"]); say("resumed at window", i0)
    for i in range(i0, W, BS):
        c = clean_pass(X[i:i + BS])
        for a, (id_, q, T_) in enumerate(pan):
            assert not set(T_) & set(q.values()) and 0 not in T_; gn = gains(c, q, T_, sv)
            for ni, (u, v) in enumerate(NODES):
                y = Y[a, ni, :, i:i + BS] = panel_node(c, q, T_, u, v, gn, S)
                if one is not None:
                    g = against(y, oneref(one, id_, ni, i)); worst = max(worst, g[0], g[2], g[3])
                    if not worst <= RTOL: raise SystemExit(f"VOID: E, E_up or E_rest leaves P/one.npz by {worst:.1e} of its rms, {id_}, node {ni}, window {i}")
            say(st, id_, "windows", i + BS, round(time.perf_counter() - t0), "s", f"| worst gap to P/one.npz {worst:.1e}" if one is not None else "")
        del c; empty(); np.savez(pn, done=i + BS, Y=Y, worst=worst)
    assert np.isfinite(Y).all(); np.savez(OUT / f"{st}.npz", ids=[p[0] for p in pan], pairs=[pairs_of(p[1]) for p in pan], cols=CR, sign=SG, Y=Y, eta=ETA, worst=worst, s=sv.numpy()); pn.unlink(); clock(f"{st}.npz written {sha(OUT / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
def main(st):
    assert st in ("gate", "old", "new")
    if st != "gate": check_seal_r(); assert not (OUT / f"{st}.npz").exists() and (OUT / "rest.pass").read_text() == sha(RD / "rest.py")
    fit, lots = json.loads((IT / "lots.json").read_text())["FIT"], [json.loads((d / "lot.json").read_text()) for d in (ND, PD)]; assert fit["split"] == "train" and all(not set(fit["chunks"]) & set(l["chunks"]) for l in lots), "the gains were fitted on a window that is read"
    _cv.TOP = ND; load_anchor("A"); _cv.TOP = RD                                                           # the container is read in place at N/w/q_n0.5
    sv = torch.load(IT / "maps-A.pt", mmap=True)["s"].clone(); clock(f"rest {st} opened"); tr = sb.grid(ids("train"), 2048); XN, XP = (torch.from_numpy(read_lot(tr, d / "lot.json", 16)).to(DEV) for d in (ND, PD)); one = dict(np.load(PD / "one.npz")); S = signs(E.shape[0]).to(DEV)
    if st == "gate":
        bad = gate(XN[:BS], sv, one, S, XP=XP[:BS]); say("GATE", "FAIL" if bad else "PASS", bad, "peak GB", round(torch.mps.driver_allocated_memory() / 2 ** 30, 1)); assert not bad; (OUT / "rest.pass").write_text(sha(RD / "rest.py")); return
    if st == "old": stage(st, [(i, PP[i]["q"], ctx(PP[i])) for i in Q8], XN, sv, S, one)
    if st == "new": stage(st, [(p["id"], p["q"], p["T"]) for p in NEWQ], XP, sv, S)
if __name__ == "__main__": main(sys.argv[1])
