"""OUT: the price of the 308 options read at the output of a rehearsed build. REPORT.md derives it. WikiText-2 TRAIN windows only; no HAND weight, no validation token.
modes:  rehearse --tables a.json b.json ...    KL and top-1 of the rehearsed network of each table on the price windows
        price --table base.json                OUT price around one table (default: every group at the hand level)
        restore                                value of each group put back alone, to compare with theory10/derive2/X
        auto                                   price at HAND level -> OUT1, MM4; price at OUT1 -> OUT2; rehearse all with S3ROB, S2, HAND; apply the sealed rule"""
import argparse, os, sys, json, time, re
A = argparse.ArgumentParser(); A.add_argument("mode"); A.add_argument("--device", default="mps"); A.add_argument("--threads", type=int, default=4); A.add_argument("--cal", type=int, default=32); A.add_argument("--hold", type=int, default=4)
A.add_argument("--price", type=int, default=16); A.add_argument("--stride", type=int, default=4); A.add_argument("--follow", type=int, default=1, choices=(0, 1)); A.add_argument("--tables", nargs="*", default=[]); A.add_argument("--table"); A.add_argument("--out", required=True)
A.add_argument("--budget", type=float, default=1e9, help="auto: seconds after which the second price (OUT2) is not started"); A.add_argument("--blocks", help="price only these blocks, e.g. 25-27"); A.add_argument("--dose", type=float, help="fixed dose of down in place of the tail KL (CPU smokes)"); A.add_argument("--dose-tail-from", type=int, default=28, help="with --dose: blocks from this one still read the tail"); A = A.parse_args()
os.environ["PRICE_DEV"] = A.device; os.environ.pop("PRICE_TEST", None); from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "prices")]
from common import *
from safetensors.torch import load_file
import solve_s32 as sv
torch.set_num_threads(A.threads); torch.set_grad_enabled(False); OUTF = Path(A.out); OUTF.parent.mkdir(parents=True, exist_ok=True); assert not OUTF.exists(), OUTF
D, WI, RI, dbl = 1024, 3072, (1e-3, 1e-2, 1e-1, 1.), torch.float64
cal, pr, ids = windows(); cal = np.concatenate([cal[:A.cal], cal[-A.hold:]]); pr = pr[:A.price]; org = load(); head, emb = org.embed_tokens.weight, org.embed_tokens; dev = lambda x: torch.from_numpy(x).to(DEV)
pe = org.rotary_emb(head[None, :1], torch.arange(T, device=DEV)[None]); pe1 = org.rotary_emb(head[None, :1], torch.zeros(1, 1, dtype=torch.long, device=DEV)); fids = np.random.default_rng([SEED, 2]).choice(ids, 2048)
W0 = [{t: b.get_submodule(p).weight.data for t, p in PATHS.items()} for b in org.layers]; empty = lambda: torch.mps.empty_cache() if DEV == "mps" else None
def norm_rows(h): return org.norm(h)[:, :T - 1:A.stride]
def tail(h, L):
    for b in org.layers[L:]: h = b(h, attention_mask=None, position_embeddings=pe)
    return h
by = lambda g, x, n=4: torch.cat([g(x[i:i + n]) for i in range(0, len(x), n)])
PV = emb(dev(pr)); REF = by(lambda x: norm_rows(tail(x, 0)), PV); C1 = sk.constants(org, fids, pe1)       # both before the first position is stored
for L, b in enumerate(org.layers):
    if L >= START - 1: b.sink = sk.Store(C1[L][0] if L >= START else None, C1[L][1] if L >= START else None, C1[L][2]); sk.install(b)
st = lambda b, x: sk.first(x, b.sink.h) if getattr(b, "sink", None) is not None else x
def put(L, w):
    for t, x in w.items(): org.layers[L].get_submodule(PATHS[t]).weight.data = x
now = lambda L, ts: {t: org.layers[L].get_submodule(PATHS[t]).weight.data for t in ts}
def reset(): [put(L, W0[L]) for L in range(NB)]
class Grab:
    def __init__(s, m): s.m = m
    def __enter__(s): s.h = s.m.register_forward_pre_hook(lambda _m, a: setattr(s, "z", a[0])); return s
    def __exit__(s, *_): s.h.remove()
def zo(b, h, p=pe):
    with Grab(b.self_attn.o_proj) as g: b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=p)
    return g.z
def zd(b, mid): x = b.post_attention_layernorm(mid); m = b.mlp; return m.act_fn(m.gate_proj(x)) * m.up_proj(x)
def klt(h, ref):
    """KL to the original and agreement of the winners, one value a window"""
    k, t = np.zeros(len(h)), np.zeros(len(h))
    for i in range(len(h)):
        for s in range(0, h.shape[1], 256):
            lt, ls = (F.log_softmax(x[i, s:s + 256] @ head.T, -1) for x in (ref, h)); k[i] += float((lt.exp() * (lt - ls)).sum()); t[i] += float((lt.argmax(-1) == ls.argmax(-1)).sum())
    return k / h.shape[1], t / h.shape[1]

# ------------------------------------------------------------ what does not depend on the allocation: sizes of the coder's errors, orders of removal, noise
LG = {}
for f in (HERE.parents[1] / "prices").glob("box*_*.log"):                                   # relative error of coded o and down, one line a level
    for m in re.finditer(r"block (\d+) (o|down): \w+ [\w-]+ E ([\d.]+)", f.read_text()): LG.setdefault((int(m[1]), m[2]), []).append(float(m[3]))
assert len(LG) == 56 and all(len(v) == 4 for v in LG.values()); SK = np.load(HERE.parents[1] / "prices/s1.npz")["kl"].mean(2).reshape(28, 3, 4)
def white(gen, n, C, k):
    """n rows of noise whose covariance is C^-1 / k: energy 1 a row in the metric C"""
    c = C + 1e-6 * C.diagonal().mean() * torch.eye(k, dtype=dbl); return torch.linalg.solve_triangular(torch.linalg.cholesky(c).T, gen[:n, :k].double().T, upper=True).T / k ** .5
CELL, PREP = [], []
def prep():
    h, f1 = emb(dev(cal)), emb(dev(fids[:512])[:, None]); g = torch.Generator()
    for L, b in enumerate(org.layers):
        w = {k: x.to(DEV) for x_ in ("attn", "mlp") for k, x in load_file(str(HERE.parents[1] / f"prices/cells/{x_}_{L:02d}.safetensors")).items()}; Cv, Cg, Cz, e = torch.zeros(D, D, device=DEV), torch.zeros(D, D, device=DEV), torch.zeros(16, 128, 128, device=DEV), torch.zeros(WI, device=DEV)
        n = []
        for x in h.split(1):
            z = zo(b, x); a = b.self_attn.o_proj(z); mid = x + a; y = zd(b, mid); o = mid + b.mlp.down_proj(y); s = (x + a)[0, 1:].square().sum(-1, keepdim=True).rsqrt(); p = b.input_layernorm(x)[0, int(L >= START):]; q = b.post_attention_layernorm(mid)[0, int(L >= START - 1):]      # position 0 counts where the builder's own Hessian sees it (sink.SinkBox._hessian)
            Cv += p.T @ p / len(p); Cg += q.T @ q / len(q); u = (z[0, 1:] * s).view(-1, 16, 128); Cz += torch.einsum("tri,trj->rij", u, u) / len(u) / len(h); e += (y[0, 1:].square() / o[0, 1:].square().sum(-1, keepdim=True)).mean(0) / len(h); n.append(st(b, o))
        if L < START - 1:                                                                    # neurons.Pick's second term, blocks 0 and 1
            m1 = f1 + b.self_attn.o_proj(zo(b, f1, pe1)); y = zd(b, m1); o1 = m1 + b.mlp.down_proj(y); e += y[:, 0].square().sum(0) / o1.square().sum(); f1 = o1
        Cv, Cg, Cz = (x.cpu().double() for x in (Cv, Cg, Cz)); O_ = {t: x.cpu().double() for t, x in W0[L].items()}; g.manual_seed(1000 + L); r = lambda n, k: torch.randn(n, k, generator=g)
        en = lambda X, C: float(((X @ C) * X).sum()); d = {}
        for t in ("gate", "up"): K = (w[t] != 0).any(1).cpu(); X = O_[t][K]; d[t] = en(w[t].cpu().double()[K] - X, Cg) / en(X, Cg)
        R = {t: O_[t] + (d[t] * ((O_[t] @ Cg) * O_[t]).sum(1)).sqrt()[:, None] * white(r(WI, D), WI, Cg, D) for t in ("gate", "up")}
        o4, V = O_["o"].view(D, 8, 2, 128), O_["v"].view(8, 128, D); num = den = 0.; M = torch.zeros(2048, 2048, dtype=dbl); ener, Ts, Vn = [], [], O_["v"].clone().view(8, 128, D); nz = r(D, D)
        for G in range(8):
            met = torch.einsum("ari,arj->ij", o4[:, G], o4[:, G]); ev, U = torch.linalg.eigh(met); ev = ev.clamp_min(1e-9 * ev.max()); H = (U * ev.sqrt()) @ U.T; lam, Q = torch.linalg.eigh(H @ (Cz[2 * G] + Cz[2 * G + 1]) @ H); lam, Q = lam.flip(0), Q.flip(1); T_ = Q.T @ H; Ts.append(T_); ener.append(lam)
            X = w["v"].cpu().double().view(8, 128, D)[G]; X = X[(X != 0).any(1)]                 # the coder's own error on v, up to the rotation of the head
            if len(X): S = V[G] @ Cv @ V[G].T; B = torch.linalg.solve(S + 1e-8 * S.diagonal().mean() * torch.eye(128, dtype=dbl), V[G] @ Cv @ X.T).T; num += en(X - B @ V[G], Cv) / (1 - 128 / D); den += en(X, Cv)
        d["v"] = num / den; ener = torch.cat(ener); order = torch.argsort(ener, descending=True); W = white(nz, D, Cv, D)
        for G in range(8): TV = Ts[G] @ V[G]; Vn[G] += torch.linalg.solve(Ts[G], (d["v"] * ((TV @ Cv) * TV).sum(1)).sqrt()[:, None] * W[128 * G:128 * G + 128])
        for i, c in enumerate(order.tolist()):
            G, c = divmod(c, 128)
            for q in (0, 1): M[2 * i + q, 128 * (2 * G + q):128 * (2 * G + q) + 128] = Ts[G][c]
        eo = (e * W0[L]["down"].square().sum(0)).cpu(); od = torch.argsort(eo, descending=True)
        PREP.append(dict(gate=R["gate"].float().to(DEV), up=R["up"].float().to(DEV), v=Vn.reshape(D, D).float().to(DEV), M=M, Mf=M.float().to(DEV), o0=torch.linalg.solve(M.T, O_["o"].T).T, od=od, d0=O_["down"][:, od], no=r(D, 2048), nd=r(D, WI), d=d))
        CELL.append({t: w[t] - W0[L][t] for t in "qk"}); h = torch.cat(n); empty()
        if L in (0, 1, 13, 27): say("prep", L, {k: round(v, 4) for k, v in d.items()}, "o, down", LG[L, "o"][1], LG[L, "down"][1], "energy kept v", [round(float(ener[order[:c]].sum() / ener.sum()), 3) for c in LEV["vo"]], "mlp", [round(float(eo[od[:c]].sum() / eo.sum()), 3) for c in LEV["mlp"]])
qkw = lambda L, j: {t: W0[L][t] + float(np.sqrt(SK[L, 0, j] / SK[L, 0, 1])) * CELL[L][t] for t in "qk"}

# ------------------------------------------------------------ the writers, in closed form on the damaged stream (metric._refit, metric_ls._solve), then their coding error
class Gram:
    """z and r = target - incoming, weighted by 1 / |target|; the last --hold windows choose the ridge"""
    def __init__(s, zf, hs, tg, L, first=None):
        N = len(hs); m = 2048 if zf.kind == "o" else WI; s.kind, s.L = zf.kind, L; C, R = torch.zeros(m, m, device=DEV), torch.zeros(D, m, device=DEV); s.held = []; fit = N - A.hold
        for i in range(N):
            z, t = zf(hs[i:i + 1])[0, 1:], tg[i, 1:]; w = t.square().sum(-1, keepdim=True).rsqrt(); r = (t - hs[i, 1:]) * w; z = z * w
            if i < fit: C += z.T @ z / (fit * len(z)); R += r.T @ z / (fit * len(z))
            else: s.held.append((z, r))
        if first is not None: z, x, t = first; q = 1 / float(t.square().sum()); C += q * z[:, 0].T @ z[:, 0]; R += q * (t - x)[:, 0].T @ z[:, 0]
        s.C, s.R = C.cpu().double(), R.cpu().double(); s.W = PREP[L]["o0" if s.kind == "o" else "d0"]; s.noise = PREP[L]["no" if s.kind == "o" else "nd"]
    def solve(s, j, ridge=None, beta=1.):
        """level j -> writer in the reduced input, the ridge kept. ridge None: chosen, 0 meaning the matrix is left as it is"""
        n = 2 * LEV["vo"][j] if s.kind == "o" else LEV["mlp"][j]; C = s.C[:n, :n]; W = s.W[:, :n]; m = float(s.C.diagonal().mean()); Z = lambda e: W + torch.cholesky_solve((s.R[:, :n] - W @ C).T, torch.linalg.cholesky(C + e * m * torch.eye(n, dtype=dbl))).T
        if ridge is None:
            cost = lambda P: sum(float((z[:, :n] @ P.float().to(DEV).T - r).square().sum()) for z, r in s.held); best = (cost(W), 0., W)
            for e in RI: P = Z(e); best = min(best, (cost(P), e, P), key=lambda q: q[0])
            _, ridge, P = best
        else: P = Z(ridge) if ridge else W
        s.P = P; return s.code(W + beta * (P - W), j), ridge
    def code(s, P, j):
        n = P.shape[1]; C = s.C[:n, :n]; d = LG[s.L, s.kind][j]; X = P + (d * ((P @ C) * P).sum(1)).sqrt()[:, None] * white(s.noise, D, C, n)
        if s.kind == "o": return (X @ PREP[s.L]["M"][:n]).float().to(DEV)
        Y = torch.zeros(D, WI, dtype=dbl); Y[:, PREP[s.L]["od"][:n]] = X; return Y.float().to(DEV)
def zf(kind, L):
    b = org.layers[L]; f = (lambda h, p=pe: zo(b, h, p) @ PREP[L]["Mf"].T) if kind == "o" else (lambda h, p=None: zd(b, h)[..., PREP[L]["od"].to(DEV)]); f.kind = kind; return f
LO, HI = (int(v) for v in A.blocks.split("-")) if A.blocks else (0, NB - 1)
def rehearse(x, every=False):
    """installs the rehearsed network of the levels x[28, 3]; every: also {(L, kind, j): [(block, weights)]}, the writers each other option would get"""
    reset(); hs = emb(dev(cal)); ht = hs; f1 = ft = emb(dev(fids[:512])[:, None]); ALT, carry, info = {}, {}, []; hold = slice(len(cal) - A.hold, None); FT = None
    td = lambda L: A.dose is None or L >= A.dose_tail_from
    if td(27): FT = by(lambda q: norm_rows(tail(q, 0)), hs[hold])
    for L, b in enumerate(org.layers):
        j = x[L]; alts = every and LO <= L <= HI; one = L < START - 1; run = lambda h: h + b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0]
        mt = by(run, ht); ot = by(lambda m: m + b.mlp(b.post_attention_layernorm(m)), mt); m1t = ft + b.self_attn.o_proj(zo(b, ft, pe1)) if one else None; o1t = m1t + b.mlp(b.post_attention_layernorm(m1t)) if one else None
        put(L, qkw(L, j[0]) | {"v": PREP[L]["v"]}); Zo, Zd = zf("o", L), zf("down", L); go = lambda h: Gram(Zo, h, mt, L, (Zo(f1, pe1), f1, m1t) if one else None)
        G = go(hs); o, ro = G.solve(j[1]); put(L, {"o": o})
        for key, h in carry.items(): ALT[key].append((L, {"o": go(h).solve(j[1], ro)[0]}))      # the next writer sees what the option changed
        carry = {}; var = {}
        if alts:
            for c in range(4):
                if c != j[1]: var[L, 1, c] = {"o": G.solve(c, ro)[0]}
            for c in range(3):
                if c != j[0]: w = qkw(L, c); put(L, w); var[L, 0, c] = w | {"o": go(hs).solve(j[1], ro)[0]}
            put(L, qkw(L, j[0]))
        ms = by(run, hs); f1m = f1 + b.self_attn.o_proj(zo(b, f1, pe1)) if one else None; keep = now(L, "qko"); vm = {}
        if A.follow:
            for key, w in var.items(): put(L, w); vm[key] = (by(run, hs), f1 + b.self_attn.o_proj(zo(b, f1, pe1)) if one else None); put(L, keep)
        put(L, {t: PREP[L][t] for t in ("gate", "up")}); gd = lambda h, f: Gram(Zd, h, ot, L, (Zd(f), f, o1t) if one else None); G = gd(ms, f1m); _, rd = G.solve(j[2]); W, P, n = G.W, G.P, G.P.shape[1]; tried = []; mh = ms[hold]
        if td(L):                                                                      # metric_ls.DownLS: strength of the correction, by the KL through the original tail
            for beta in (0., .5, 1.): d = G.code(W[:, :n] + beta * (P - W[:, :n]), j[2]); put(L, {"down": d}); y = by(lambda m: norm_rows(tail(st(b, m + b.mlp(b.post_attention_layernorm(m))), L + 1)), mh); tried.append((klt(y, FT)[0].mean(), beta))
            beta = min(tried)[1]
        else: beta = A.dose
        put(L, {"down": G.code(W[:, :n] + beta * (P - W[:, :n]), j[2])}); base = now(L, ("down",)); step = lambda m: st(b, m + b.mlp(b.post_attention_layernorm(m)))
        for key, w in var.items(): ALT[key] = [(L, w | ({"down": gd(*vm[key]).solve(j[2], rd, beta)[0]} if A.follow else {}))]
        if alts:
            for c in range(4):
                if c != j[2]:
                    w = {"down": G.solve(c, rd, beta)[0]}; ALT[L, 2, c] = [(L, w)]
                    if A.follow and L < NB - 1: put(L, w); carry[L, 2, c] = by(step, ms)
            put(L, base)
        if one: f1 = f1m + b.mlp(b.post_attention_layernorm(f1m)); ft = o1t
        hs = by(step, ms); ht = by(lambda m: st(b, m), ot); info.append((ro, rd, beta, float(((hs - ht)[:, 1:].square().sum(-1) / ht[:, 1:].square().sum(-1)).mean()))); del ms, mt, ot, G, vm; empty()
    return ALT, np.array(info)
def read(h=None, L=0): return klt(by(lambda x: norm_rows(tail(x, L)), PV if h is None else h), REF)
def price(x, name):
    t0 = time.perf_counter(); lo, hi = LO, HI; ALT, info = rehearse(x, True); t1 = time.perf_counter(); k0, a0 = read(); say(name, "base: rehearsed KL %.4f top-1 %.4f" % (k0.mean(), a0.mean()), "rehearsal and other writers %.0f s" % (t1 - t0))
    K, TP = (np.full((84, 4, len(pr)), np.nan) for _ in "ab"); h = PV
    for L in range(NB):
        for g in range(3):
            K[3 * L + g, x[L, g]], TP[3 * L + g, x[L, g]] = (k0, a0) if lo <= L <= hi else (np.nan, np.nan)
            for c in range(3 if g == 0 else 4):
                if c == x[L, g] or not lo <= L <= hi: continue
                old = [(l, now(l, w)) for l, w in ALT[L, g, c]]; [put(l, w) for l, w in ALT[L, g, c]]; K[3 * L + g, c], TP[3 * L + g, c] = read(h, L); [put(l, w) for l, w in old]
        h = by(lambda y: org.layers[L](y, attention_mask=None, position_embeddings=pe), h)
        if L % 4 == 3 or lo <= L <= hi and A.blocks: say(name, "block", L, "done")
    np.savez(OUTF.with_name(f"{OUTF.stem}_{name}.npz"), out=(K - k0).mean(2), kl=K, top1=TP, base=x, base_kl=k0, base_top1=a0, info=info, args=json.dumps(vars(A))); say(name, "price %.0f s" % (time.perf_counter() - t1)); return (K - k0).mean(2)
prep(); RES = {}
def reh(n, x):
    t = time.perf_counter(); _, info = rehearse(x.reshape(28, 3)); k, a = read(); RES[n] = dict(kl=k.tolist(), top1=a.tolist(), dose=info[:, 2].tolist(), drift=info[:, 3].round(4).tolist()); say("REHEARSED", n, "KL %.4f top-1 %.4f" % (k.mean(), a.mean()), "%.0f s" % (time.perf_counter() - t), "dose", info[:, 2].tolist()); OUTF.write_text(json.dumps(RES | {"args": vars(A)}))
if A.mode == "rehearse": [reh(Path(t).stem, sv.levels_of(t)) for t in A.tables]
elif A.mode == "restore":                                                                       # check of the instrument: each group put back to the original alone, the rest frozen (theory10/derive2/X, TRUE)
    rehearse(sv.HAND.reshape(28, 3)); k0, _ = read(); h = PV; V_ = np.zeros((84, len(pr)))
    for L in range(NB):
        for g, ts in enumerate(("qk", "vo", ("gate", "up", "down"))):
            if not LO <= L <= HI: continue
            old = now(L, ts); put(L, {t: W0[L][t] for t in ts}); V_[3 * L + g] = k0 - read(h, L)[0]; put(L, old)
        h = by(lambda y: org.layers[L](y, attention_mask=None, position_embeddings=pe), h)
    np.savez(OUTF.with_suffix(".npz"), restore=V_, base_kl=k0); say("restored one by one, sum %.3f of" % V_.mean(1).sum(), k0)
elif A.mode == "price": price((sv.levels_of(A.table) if A.table else sv.HAND).reshape(28, 3), "P1")
elif A.mode == "auto":
    dest = OUTF.parent / "tables"; R1 = sv.tables(price(sv.HAND.reshape(28, 3), "P1"), dest, "OUT1"); X = {"OUT1": R1["OUT1"], "MM4": R1["MM4"], "S3ROB": sv.levels_of(SUB / "s3x/s3rob/S3_ROBUST.json")}
    for n, y in X.items(): reh(n, y)
    if time.perf_counter() - T0 > A.budget: say("budget: OUT2 not computed")
    else:
        x = X["OUT1"]; p = price(x.reshape(28, 3), "P2"); x2, _ = sv.solve({"OUT": sv.full(p, sv.old_prices())}); (dest / "OUT2.json").write_text(json.dumps(sv.table(x2), indent=0)); X["OUT2"] = x2; reh("OUT2", x2)
    m = {n: float(np.mean(RES[n]["kl"])) for n in X}; c = sorted((m[n], n) for n in ("OUT1", "OUT2", "MM4") if n in X); print("SEALED RULE:", f"MAIN {c[0][1]}, SECOND {c[1][1]}" if c[0][0] < m["S3ROB"] else "no candidate under S3ROB's rehearsed KL: MM4 only", {k: round(v, 4) for k, v in m.items()})
    for n in X:
        if n == "S3ROB": continue
        sv.show(n, X[n]); print("  differs from S3ROB on", int((X[n] != X["S3ROB"]).sum())); assert sv.account(dest / f"{n}.json")
say("DONE")
