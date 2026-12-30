"""frozen-jump split of NL. Imports ../curv/curv.py unchanged (hash in SEAL). Output gate, .5 b/w container, 2 x 2 nodes.
Group k adds F_k(h) + g_k E_k(h). At a node (u*, v*) with node stream h*: e_k = E_k(h*).
FULL: every jump live. T: gated groups add g*_k E_k(h) + (g_k - g*_k) e_k, context live. F: every jump is g_k e_k (the original network with injected constants).
NL_orig = <q-p, Z_F>, NL_transport = <q-p, Z_T - Z_F>, NL_direct = <q-p, Z - Z_T>. kinds: 'real', 'map' (E = e_clean + [F(h) - F(H)] A), 'k0' (A = 0)."""
import sys, hashlib
from pathlib import Path
FZ = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/frozen"); sys.path.insert(0, str(FZ.parent / "curv")); import curv; curv.TOP = FZ
from curv import *
TOP = FZ
PP = {p["id"]: p for p in PAN["panels"]}; P12 = json.loads((RR / "theory10/curv/sets.json").read_text())["beyond"]
def windows(name, n):
    """first-half windows only: positions 0..1023 of a 2,048-token chunk. The AutoQuant confirmation lot (second halves, positions 1024..2047, of validation chunks 64-127) is never touched"""
    assert name in ("FIT", "EVAL") and T == 1024; rec = json.loads((IT / "lots.json").read_text())[name]; x = lot(name); assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"]
    if name == "EVAL":
        assert rec["split"] == "validation" and rec["chunks"][:16] == list(range(64, 80)) and n <= 16
        flat = sb.grid(ids("validation"), 2048)[np.arange(64, 128)]; first = {r.tobytes() for r in flat[:, :1024].astype(np.int64)}; second = {r.tobytes() for r in flat[:, 1024:].astype(np.int64)}
        for r in x[:n]: assert r.tobytes() in first and r.tobytes() not in second, "a window belongs to the AutoQuant confirmation lot"
    return torch.from_numpy(x[:n]).to(DEV)
S5 = [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
class Panel:
    """one panel on one batch of windows, one kind of model"""
    def __init__(s, c, q, T_, kind):
        s.c, s.q, s.kind = c, q, kind; s.rest = set(T_); s.G = set(q.values()); s.k0 = min(s.G); s.B = c["B"]; h = c["H"][1]
        for k in range(1, s.k0): h = s.step(k, h, h.new_ones(s.B) * (0. if k in s.rest else 1.), "live", 1)
        s.h0 = h
    def jump(s, k, h, o, rep):
        if s.kind == "real": return raw(cod, k, h) - o
        e = (s.c["cH"][k] - s.c["oH"][k]).repeat(rep, 1, 1); return e if s.kind == "k0" else e + (o - s.c["oH"][k].repeat(rep, 1, 1)) @ s.c["A"][k - 1]
    def step(s, k, h, g, how, rep, e=None, gs=None, keep=None):
        cc = s.c["c0"][k + 1].repeat(rep, 1)
        if k in s.rest: return fix0(h + raw(org, k, h), cc)
        if s.kind == "real" and k not in s.G and how == "live":            # context, live: the coded group itself, as in curv.stream
            hc = raw(cod, k, h)
            if keep is not None: keep[k] = hc[:s.B] - raw(org, k, h[:s.B])
            return fix0(h + hc, cc)
        o = raw(org, k, h); t = g[:, None, None]
        if how == "const": j = t * e.repeat(rep, 1, 1)
        else:
            J = s.jump(k, h, o, rep)
            if keep is not None: keep[k] = J[:s.B]                     # point 0 is the node
            j = t * J if how == "live" else gs * J + (t - gs) * e.repeat(rep, 1, 1)
        return fix0(h + (o + j), cc)
    def run(s, pts, mode, e=None, node=None, keep=None):
        n = len(pts); h = s.h0.repeat(n, 1, 1)
        for k in range(s.k0, N):
            gated = k in s.G; g = torch.tensor([p[k] if gated else 1. for p in pts], device=DEV).repeat_interleave(s.B)
            how = "live" if mode == "full" or (mode == "T" and not gated) else "const" if mode == "F" else "T"
            h = s.step(k, h, g, how, n, None if e is None else e.get(k), node.get(k) if node and gated else None, keep)
        return org.norm(h)[:, ix].view(n, s.B, NPOS, D)
def diffs(f, h):
    """four corner states ++ +- -+ -- -> f_u, f_v, f_uv"""
    return (f[0] + f[1] - f[2] - f[3]) / (4 * h), (f[0] - f[1] + f[2] - f[3]) / (4 * h), (f[0] - f[1] - f[2] + f[3]) / (4 * h * h)
def node_split(P, u, v, h, modes=("T", "F"), frozen_at="node"):
    """returns state f, dict mode -> f_uv, (f_u, f_v) of FULL, largest relative gap of T's first derivatives a window"""
    node = pt(P.q, u, v); pts = [pt(P.q, u + h * x, v + h * y) for x, y in S5]; e = {}; f = P.run(pts, "full", keep=e); fu, fv, Z = diffs(f[1:], h); out = {"full": Z}; g5 = np.full(P.B, np.nan)
    if frozen_at == "clean": e = {k: P.jump(k, P.c["H"][k], raw(org, k, P.c["H"][k]), 1) for k in e}
    if "F" in modes: ph = [pt(P.q, u + h / 2 * x, v + h / 2 * y) for x, y in S5[1:]]; out["F2"] = (4 * diffs(P.run(ph, "F", e, node), h / 2)[2])         # Richardson: (4 Z_F(h/2) - Z_F(h)) / 3, completed below
    for m in modes:
        a, b, out[m] = diffs(P.run(pts[1:], m, e, node), h)
        if m == "T": g5 = np.array([max(float((x[w] - y[w]).norm() / y[w].norm()) for x, y in ((a, fu), (b, fv))) for w in range(P.B)])
    if "F" in modes: out["F2"] = (out["F2"] - out["F"]) / 3
    return f[0], out, (fu, fv), g5
def weight(c, w, f):
    """(q - p) E, NPOS x D, and q"""
    q = (f[w] @ E.T).softmax(-1); return (q - c["lp"][w].exp()) @ E, q
def inner(d, Z, w): return (d * Z[w]).sum(-1).cpu().double().numpy()
def covp(q, x, y): return ((q * (x - (q * x).sum(-1, keepdim=True))) * y).sum(-1).cpu().double().numpy()
def ctx(p): return [g for g in p["alloc"]["ab"] if g not in p["q"].values()]
NODES = [(u, v) for u in GL[2][0] for v in GL[2][0]]
def split_panel(c, q, T_, kind, h=.2, frozen_at="node"):
    """4 nodes x B x NPOS x 5 (GN, NL, <q-p, Z_T>, <q-p, Z_F>, <q-p, Z_F> by Richardson from h and h/2); g5 4 x B; KL 4 x B"""
    P = Panel(c, q, T_, kind); out = np.zeros((4, c["B"], NPOS, 5)); g5 = np.zeros((4, c["B"])); kl = np.zeros((4, c["B"]))
    for i, (u, v) in enumerate(NODES):
        f, Z, (fu, fv), g5[i] = node_split(P, u, v, h, frozen_at=frozen_at)
        for w in range(c["B"]):
            d, qq = weight(c, w, f); out[i, w] = np.stack([covp(qq, fu[w] @ E.T, fv[w] @ E.T)] + [inner(d, Z[m], w) for m in ("full", "T", "F", "F2")], -1); lp = c["lp"][w]; kl[i, w] = float((lp.exp() * (lp - qq.log())).sum(-1).mean())
    return out, g5, kl
def with_maps(c, A): add_map(c, A); return c
