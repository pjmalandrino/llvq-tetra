"""The value of a coded group IN PLACE, against its prices: isolated, gradient, structure-only network, fixed-source network. The .970 b/w container of ../W/, AutoQuant's 84 groups. Definitions: SPEC.md
usage (under the GPU lock, through run_x.sh):  inplace.py gate   (the gate window of ../G/ and 2 of AutoQuant's price windows: identities, the gradient against AutoQuant's stored one, times. Gaps only)
                                               inplace.py run    (after the seal: the 16 train windows of ../V/lot2.json, writes inplace.npz)
../W/second.py (loader, structure) and what it imports are used unchanged; nothing is written in their folders."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
import json, subprocess, time, copy
from pathlib import Path
XD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/X"); D2 = XD.parent; WD, VD = D2 / "W", D2 / "V"; sys.path[:0] = [str(XD), str(WD)]; AQ = Path("/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/prices")
import numpy as np, torch, second as sc; from second import dv, fixed, members, real, answer, standin, sha, st
HERE = ("LINES.md", "SPEC.md", "inplace.py", "read_inplace.py", "run_x.sh", "gate.pass"); OUTSIDE = (WD / "second.py", WD / "container.json", WD / "second.npz", VD / "lot2.json", sc.SD / "structure.py", AQ / "s1.npz", AQ / "R.npz", AQ / "L.npz", AQ / "windows.json") + st.CHAIN
CODE = lambda: "".join(sha(p) for p in (XD / "inplace.py", WD / "second.py", WD / "container.json", WD / "second.npz", VD / "lot2.json", sc.SD / "structure.py", AQ / "R.npz", AQ / "windows.json") + st.CHAIN)
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (XD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (XD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [XD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == XD else str(f)
        if not f.exists() or seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent, absent from SEAL.sha256, or changed")
    if json.loads((XD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the 84 groups, in AutoQuant's order: block, then q+k, v+o, MLP. Residual unit k = 2 l (attention) or 2 l + 1 (MLP)
KINDS = ("qk", "vo", "mlp"); GROUPS = [(l, q) for l in range(28) for q in KINDS]; ALL = frozenset(GROUPS); NETS = ("REAL", "CUT", "FS", "OWN", "SOLO"); TOL = 1e-5; S0 = sc.S0
unit = lambda g: 2 * g[0] + (g[1] == "mlp"); PART = {"qk": "qk", "vo": "vo"}
def attention(l, a, b, k0=None, v0=None):
    """the attention of block l with q, k of the model a and v, o of the model b: F original, Q coded, C cut. A half that is not the original reads the container's stored key or value at position 0 from block 3 on; an original half reads its own. k0, v0: other stored vectors"""
    m = copy.deepcopy(L.org.layers[l].self_attn); p = PARTS[l]
    for half, w in (("qk", a), ("vo", b)):
        for t in half: getattr(m, f"{t}_proj").weight.data = getattr(SRC[w].layers[l].self_attn, f"{t}_proj").weight.data
    for t, c in (("k", k0 if k0 is not None else p["k0"] if a != "F" else None), ("v", v0 if v0 is not None else p["v0"] if b != "F" else None)):
        if c is not None: getattr(m, f"{t}_proj").register_forward_hook(lambda _m, _a, o, c=c.to(L.DEV): torch.cat([c.expand(len(o), 1, -1), o[:, 1:]], 1))
    return m
def build():
    """the nine attention variants of a block that the networks read; their weights are shared, nothing is copied for good"""
    global SRC, MOD; SRC = dict(F=L.org, Q=L.cod, C=sc.CUT); put = lambda t, x: setattr(sc.CUT.layers[0].get_submodule(L.PATHS[t]).weight, "data", x.float().to(L.DEV)); p = PARTS[0]             # W leaves the attention of block 0 original: its CUT is formed here, by W's own functions
    for t in "qk": Q = sc.span(p["w"][t], sc.RANK[t])[0]; put(t, Q @ (Q.T @ L.org.layers[0].get_submodule(L.PATHS[t]).weight.data.cpu().double()))
    v, o = sc.turned(0, p); put("v", v); put("o", o); MOD = [{ab: attention(l, *ab) for ab in ("FF", "QQ", "CC", "FQ", "QF", "FC", "CF")} for l in range(28)]; empty()
def f(k, w, h, pe=None):
    """unit k answered by the variant w: two letters for an attention (q+k, v+o), one for an MLP"""
    b = L.org.layers[k // 2]; pe = L.P if pe is None else pe
    return MOD[k // 2][w](hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0] if k % 2 == 0 else SRC[w].layers[k // 2].mlp(b.post_attention_layernorm(h))
class Window:
    """the networks on one window. rest: the set of groups put back to the original"""
    def __init__(s, X): s.c, s.net = L.batch(X); s.H, s.v, s.S = s.c["H"], {}, {}
    def clean(s, k, w):
        if (k, w) not in s.v: s.v[k, w] = f(k, w, s.H[k])
        return s.v[k, w]
    def out(s, n, k, h, rest):
        """the answer of unit k in the network n. w: what is coded in it; the same letters with C for its stand-in"""
        l = k // 2; w = ("F" if (l, "mlp") in rest else "Q") if k % 2 else "".join("F" if (l, q) in rest else "Q" for q in ("qk", "vo"))
        if "Q" not in w: return f(k, w, h)
        if n in ("REAL", "OWN", "SOLO"): return f(k, w, h)
        if n == "CUT": r = w.replace("Q", "C"); return s.clean(k, w) + f(k, r, h) - s.clean(k, r)
        o = "F" * len(w); return f(k, o, h) + (s.clean(k, w) - s.clean(k, o))                          # FS
    def step(s, n, k, h, rest):
        h = h + s.out(n, k, h, rest)
        if n != "OWN": return s.net.fix(h, k)                                                            # the first position back to its clean value after every unit, as in ../W/
        return torch.cat([PARTS[k // 2]["h"].to(h.device).expand(len(h), 1, -1), h[:, 1:]], 1) if k % 2 and k // 2 >= S0 - 1 else h       # the container's own rule: free, then stored from the exit of block 2
    def walk(s, n, rest=frozenset(), k0=0, h=None, keep=None):
        h = s.H[0] if h is None else h
        for k in range(k0, 56):
            if keep is not None: keep.append(h)
            h = s.step(n, k, h, rest)
        return h
    def loss(s, h): return fixed.metrics(s.net, s.c, h)[0]                                                    # KL(original || network), 256 positions
    def base(s, n):
        """the network with every group coded; its stream at the input of every unit is kept"""
        s.S[n] = []; return s.loss(s.walk(n, keep=s.S[n]))
    def back(s, n, g):
        """the network n with the group g put back to the original. Before its unit nothing changes, so the pass starts there"""
        k = unit(g); return s.loss(s.walk(n, k0=k + 1, h=s.step(n, k, s.S[n][k], {g})))
    def solo(s, g): k = unit(g); return s.loss(s.walk("SOLO", ALL, k + 1, s.step("SOLO", k, s.H[k], ALL - {g})))    # g alone is coded; its input is clean
    def grad(s):
        """R_g = <dL/dy_k, y_k - y_k with g original>, at the network REAL: AutoQuant's in-place gradient (prices/rl.py), for the loss and the first position of this folder"""
        h = s.H[0]; ys, ins = [], []
        with torch.enable_grad():
            h = h.detach().requires_grad_(True)
            for k in range(56): ins.append(h.detach()); y = s.out("REAL", k, h, ()); ys.append(y); h = s.net.fix(h + y, k)
            z = s.net.pick(s.net.head(h))[0]
        return pull(z, s.c["lp"][0], s.net.E, ys, ins, lambda k, g, x: s.out("REAL", k, x, {g}))
def pull(z, lp, E, ys, ins, other):
    """z: scored normed states. lp: log-probabilities of the original there, or its normed states (then formed 256 positions at a time)"""
    g = torch.zeros_like(z)
    for a in range(0, len(z), 256): q = slice(a, a + 256); p = (lp[q] if lp.shape[-1] == len(E) else (lp[q] @ E.T).log_softmax(-1)).exp(); g[q] = ((z[q].detach() @ E.T).softmax(-1) - p) @ E / len(z)
    G = torch.autograd.grad(z, ys, g); return np.array([float((G[unit(x)] * (ys[unit(x)].detach() - other(unit(x), x, ins[unit(x)]))).sum(-1).cpu().double().sum()) for x in GROUPS])
def autoquant(x, C, pe):
    """AutoQuant's own R on one of its windows (2,048 tokens, every position, the container's own first position, a restored v+o reads the original's stored constant): the same pull(), to be compared with R.npz"""
    X = torch.from_numpy(x[None]).to(L.DEV); h = L.org.embed_tokens(X); ref = h
    for b in L.org.layers: ref = b(ref, attention_mask=None, position_embeddings=pe); ref = ref[0] if isinstance(ref, tuple) else ref
    ref = L.org.norm(ref)[0, :-1]; ys, ins = [], []
    with torch.enable_grad():
        h = h.detach().requires_grad_(True)
        for k in range(56):
            ins.append(h.detach()); y = f(k, "QQ" if k % 2 == 0 else "Q", h, pe); ys.append(y); h = h + y
            if k % 2 and k // 2 >= S0 - 1: h = torch.cat([PARTS[k // 2]["h"].to(h.device).expand(1, 1, -1), h[:, 1:]], 1)
        z = L.org.norm(h)[0, :-1]
    def other(k, g, h):
        l, q = g
        if q == "mlp": return f(k, "F", h)
        m = attention(l, "F" if q == "qk" else "Q", "F" if q == "vo" else "Q", *((PARTS[l]["k0"], C[l][1] if q == "vo" else None) if l >= S0 else ())); return m(hidden_states=L.org.layers[l].input_layernorm(h), attention_mask=None, position_embeddings=pe)[0]
    return pull(z, ref, L.org.embed_tokens.weight, ys, ins, other)

# ---- the real model
def load():
    global L, PARTS; L = sc.load(); PARTS = sc.PARTS = sc.read_container(); sc.attach(PARTS); build(); return L
def note(m):
    with open(XD / "clock.txt", "a") as g: g.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def empty():
    if L.DEV == "mps": L.empty()
FIRST = frozenset({(0, "qk"), (0, "vo")}); REF = dict(REAL=0, FS=1, CUT=2)
def one(w):
    """everything on one window -> base (4 networks x positions), kl (5 networks x 84 x positions; SOLO: the group alone), grad (84)"""
    B = np.stack([w.base(n) for n in NETS[:4]]); K = np.stack([np.stack([w.back(n, g) for g in GROUPS]) for n in NETS[:4]] + [np.stack([w.solo(g) for g in GROUPS])]); return B, K, w.grad()
def identities(w, B):
    """gaps in nat. The networks by another program: ../W/'s, where the attention of block 0 is original and an attention is one group"""
    net, H, m = w.net, w.H, lambda h: fixed.metrics(w.net, w.c, h)[0].mean(); G = {}; net.M = (L.org, L.cod, sc.CUT); val = {j: {k: net.raw(j, k, H[k]) for k in range(1, 56)} for j in range(3)}; src = {k: val[1][k] - val[0][k] for k in val[0]}; full = members("full", 56)
    route = dict(REAL=lambda on: real(net, H, on), FS=lambda on: dv.forward(net, H, src, sc.no_term, on), CUT=lambda on: answer(net, H, *standin(net, val, 2), on)); W_ = {n: m(route[n](full)) for n in REF}
    for n in REF:
        G[f"{n}: block 0's attention put back, against ../W/'s program"] = abs(w.loss(w.walk(n, FIRST)).mean() - W_[n]); G[f"{n}: every group put back, loss"] = abs(w.loss(w.walk(n, ALL)).mean())
        G[f"{n}: both halves of block 9's attention, then block 20's MLP put back, against ../W/'s program without that group, worst"] = max(abs(w.loss(w.walk(n, FIRST | r)).mean() - m(route[n](full - {k}))) for k, r in ((18, {(9, "qk"), (9, "vo")}), (41, {(20, "mlp")})))
    h = H[0]
    for h in sc.container(PARTS, h, L.P): pass
    G["OWN: against ../W/'s forward of the container"] = abs(m(h) - B[NETS.index("OWN")].mean()); return G, W_
def gate(X, Y, Rs, C):
    """gaps only: no loss, no value of a group, no price is printed or saved. Y, Rs: AutoQuant's windows and its stored R on them"""
    say = L.say; t = time.perf_counter(); w = Window(X); net = w.net; T = {}; rel = lambda a, b: float((a - b).norm() / b.norm()); e = []
    for k in range(56):
        for i, M in enumerate((L.org, L.cod, sc.CUT)): e.append(rel(f(k, "FQC"[i] * (2 - k % 2), w.H[k]), L.raw(M, k, w.H[k])) if k or i < 2 else 0.)
    T["the variants FF, QQ, CC of the 28 attentions and the MLPs against the models of ../W/, relative, worst of 168"] = (max(e), 1e-5); e = []
    for l in (1, 9, 27):                                                          # a half by weights written in ../W/'s container itself
        a = L.cod.layers[l].self_attn; keep = {t: getattr(a, f"{t}_proj") for t in "qkvo"}
        for half, v in (("qk", "FQ"), ("vo", "QF")):
            for t in half: setattr(a, f"{t}_proj", getattr(L.org.layers[l].self_attn, f"{t}_proj"))
            e.append(rel(f(2 * l, v, w.H[2 * l]), L.raw(L.cod, 2 * l, w.H[2 * l])))
            for t in half: setattr(a, f"{t}_proj", keep[t])
    T["one half put back in ../W/'s container by swapping its two matrices, blocks 1, 9, 27, relative, worst"] = (max(e), 1e-5); L.sync(); t = time.perf_counter(); B, K, R = one(w); L.sync(); say("time, one window of the stage run, seconds", f"{time.perf_counter() - t:.1f}"); fin = {n: bool(np.isfinite(x).all()) for n, x in zip(NETS, K)}
    T["the 4 full networks, the 420 networks of the 84 groups and the 84 gradients: finite (0 = yes)"] = (float(not (all(fin.values()) and np.isfinite(B).all() and np.isfinite(R).all())), .5); T |= {k + ", nat": (v, 1e-6 if "every group" in k else TOL) for k, v in identities(w, B)[0].items()}; TG = ((0, "qk"), (7, "qk"), (13, "vo"), (24, "mlp"))
    for n in NETS[:4]: T[f"{n}: a group put back from the stored stream against the whole forward, 4 groups, worst, nat"] = (max(abs(K[NETS.index(n), GROUPS.index(g)].mean() - w.loss(w.walk(n, {g})).mean()) for g in TG), 1e-6)
    T["SOLO: from the clean stream against the whole forward, 4 groups, worst, nat"] = (max(abs(K[4, GROUPS.index(g)].mean() - w.loss(w.walk("SOLO", ALL - {g})).mean()) for g in TG), 1e-6)
    for g in ((12, "vo"), (20, "mlp")):
        k = unit(g); h = w.S["REAL"][k]; y, y0 = w.out("REAL", k, h, ()), w.out("REAL", k, h, {g}); a = lambda t: w.loss(w.walk("REAL", k0=k + 1, h=net.fix(h + y - t * (y - y0), k))).mean(); d = (8 * (a(-.03) - a(.03)) - (a(-.06) - a(.06))) / (12 * .03); T[f"the gradient of {g} against central differences at 3 and 6 %, relative"] = (abs(R[GROUPS.index(g)] / d - 1), 1e-2)
    pe = L.pe_(L.org, Y.shape[1]); e = []; b = []
    for y, r in zip(Y, Rs): q = autoquant(y, C, pe); e.append(float(np.linalg.norm(q - r.ravel()) / np.linalg.norm(r))); b.append(float(np.abs(q - r.ravel()).max() / np.abs(r).mean()))
    T["the same gradient with AutoQuant's own first position and loss against its stored R.npz, 2 of its windows, 84 groups, relative norm, worst window"] = (max(e), 1e-3); T["the same, largest gap of one group over the mean |R|"] = (max(b), 1e-3); say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return T
def run(X, W2):
    """W2: ../W/second.npz"""
    out = XD / "inplace.npz"; assert not out.exists(), f"{out} exists"; t0 = time.perf_counter(); n = len(X); B = np.zeros((n, 4, L.NPOS)); K = np.zeros((n, 5, 84, L.NPOS), np.float32); R = np.zeros((n, 84)); chk = []; j = [str(x) for x in W2["nets"]]; old = W2["kl"][:, 0].mean(-1)
    for i in range(n):
        w = Window(torch.from_numpy(X[i:i + 1]).to(L.DEV)); B[i], K[i], R[i] = one(w); G, a = identities(w, B[i]); G |= {f"{v}: ../W/'s program here against second.npz": abs(a[v] - old[i, j.index(v)]) for v in REF} | {"the same groups back from the stored stream and by the whole forward, worst of 4": max(abs(K[i, q, GROUPS.index(g)].mean() - w.loss(w.walk(v, {g})).mean()) for q, v in enumerate(NETS[:4]) for g in ((3, "vo"),))}; chk.append(list(G.values()))
        if not max(chk[-1]) < TOL: raise SystemExit(f"window {i}: an identity is off, {max(G, key=G.get)}: {max(chk[-1]):.1e}. Nothing is written")
        L.say("window", i, f"{time.perf_counter() - t0:.0f} s, largest identity gap {max(chk[-1]):.1e} nat, finite {bool(np.isfinite(K[i]).all() and np.isfinite(R[i]).all())}"); del w; empty()
    np.savez(out, nets=NETS, groups=[f"{l} {q}" for l, q in GROUPS], base=B, kl=K, grad=R, chk=np.array(chk), chk_names=list(G), code=CODE(), lot_sha=sha(VD / "lot2.json")); note(f"inplace.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def main(s):
    if s not in ("gate", "run"): raise SystemExit(__doc__)
    if s == "run": check_seal()
    load(); note(f"{s} opened on {L.DEV}")
    if s == "run": return run(sc.lot2_windows(), np.load(WD / "second.npz"))
    r = json.loads((AQ / "windows.json").read_text()); lots = {c for p in (D2 / "N/lot.json", D2 / "G/fit_lot.json", VD / "lot2.json") for c in json.loads(p.read_text())["chunks"]}; i = [a for a, c in enumerate(r["price_indices"]) if c not in lots][:2]; assert r["split"] == "train" and len(i) == 2
    Y = L.sb.grid(L.ids("train"), 2048)[np.array(r["price_indices"])].astype(np.int64); assert sc.hashlib.sha256(Y.tobytes()).hexdigest() == r["price_sha256"]; C, g = sc.firsts(PARTS, json.loads((sc.CON / "result.json").read_text())); assert g < 1e-4, "the constants of the first position are not those of the build"
    G = gate(dv.gate_windows()[0], Y[i], np.load(AQ / "R.npz")["R"][:, :, i].transpose(2, 0, 1), C); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()]
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (XD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines), indent=1))
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
