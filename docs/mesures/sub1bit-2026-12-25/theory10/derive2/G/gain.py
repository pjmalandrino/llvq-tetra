"""Does a gain on the original block's response turn the fixed-source network into the real one? .5 b/w container, 55 coded groups. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_g.sh):  gain.py gate   (1 train window outside the lot and outside the fit windows: identities and times, never a loss)
                                               gain.py fit    (after the seal: the 8 train windows of fit_lot.json, writes fit.npz)
                                               gain.py run    (after fit: the 16 train windows of ../N/lot.json, writes gain.npz)
The top of the file loads no model, so that toy_check.py drives the same functions. ../F/fixed.py, ../L/*.py and what they import are used unchanged."""
import sys, json, hashlib, subprocess, time, os, copy
from pathlib import Path
sys.dont_write_bytecode = True
GD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/G"); D2 = GD.parent; FD, LD, ND, TH = D2 / "F", D2 / "L", D2 / "N", D2.parent; FNPZ = FD / "fixed.npz"
sys.path[:0] = [str(FD), str(LD)]
import numpy as np, torch, fixed, jets; from fixed import source, modes, sha, rel
HERE = ("LINES.md", "SPEC.md", "gain.py", "read_gain.py", "run_g.sh", "fit_lot.json"); OUTSIDE = (FD / "fixed.py", FNPZ, LD / "level.py", LD / "jets.py", LD / "quad.py", LD / "solo.npz", ND / "lot.json", TH / "frozen/frozen.py", TH / "curv/curv.py")
CODE = lambda: "".join(sha(p) for p in (GD / "gain.py", GD / "fit_lot.json", FD / "fixed.py", LD / "level.py", LD / "jets.py", LD / "quad.py", TH / "frozen/frozen.py", TH / "curv/curv.py"))
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (GD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (GD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [GD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == GD else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from SEAL.sha256 or changed")
    if not (GD / "gate.pass").exists() or json.loads((GD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the networks. h_{k+1} = fix[ h + F_k(h) + E_k(h*_k) + C_k ]. rule(k, h, o) -> C_k, with o = F_k(h) already computed
NETS = ("REAL", "FS", "G_one", "G_kind", "G_scalar", "G_chan", "LIN", "G_scalar_shuf"); GAINS = ("G_one", "G_kind", "G_scalar", "G_chan"); SEED = 20261231; TOL = 1e-5     # nat
def forward(net, H, src, rule, see=None):
    h = H[1]
    for k in range(1, net.N):
        if see: see(k, h)
        o = net.raw(0, k, h); C = rule(k, h, o); h = net.fix(h + ((o + src[k]) if C is None else (o + src[k]) + C), k)
    return h
def no_term(k, h, o): return None
def exact_rule(net, src): return lambda k, h, o: (net.raw(1, k, h) - o) - src[k]
def gain_rule(H, oH, a):
    """a: N numbers, or N x D"""
    a = torch.as_tensor(np.asarray(a), dtype=H[1].dtype, device=H[1].device); return lambda k, h, o: a[k] * (o - oH[k])
def tangent(net, which, k, h, x):
    """J of group k at h, along x. Qwen: the analytic pass of ../L/jets.py. Any other net: torch forward mode"""
    if isinstance(net, jets.QwenNet): return jets.qwen_fwd(net.M[which].layers[k // 2], k % 2, h, x, net.pe)[1]
    return torch.func.jvp(lambda y: net.raw(which, k, y), (h,), (x,))[1]
def lin_rule(net, H): return lambda k, h, o: tangent(net, 1, k, H[k], h - H[k]) - tangent(net, 0, k, H[k], h - H[k])

# ---- the fit, along the real trajectory
def collect(net, H, src, oH):
    """REAL network. -> its last stream, S[k, channel] = sums over windows and positions of dF dF, dE dF, dE dE. The restored first position is left out"""
    S = np.zeros((net.N, H[1].shape[-1], 3)); h = H[1]
    for k in range(1, net.N):
        o = net.raw(0, k, h); c = net.raw(1, k, h); f, e = (net.zero(x).cpu().double() for x in (o - oH[k], (c - o) - src[k]))
        S[k] = torch.stack([(f * f), (e * f), (e * e)], -1).flatten(0, -3).sum(0).numpy(); h = net.fix(h + (o + 1. * (c - o)), k)
    return h, S
def ratio(x, y): return np.divide(x, y, out=np.zeros_like(x), where=y > 0)
def fit(S):
    """S: N x D x 3, summed over the fit windows. Group 1 reads the clean stream (dE = dF = 0): it is left out and its gain is 0. -> model -> N numbers or N x D"""
    S = S.copy(); S[:2] = 0; N, D, _ = S.shape; g = S.sum(1); kind = np.arange(N) % 2; live = np.arange(N) >= 2; ak = np.array([ratio(g[kind == j, 1].sum(), g[kind == j, 0].sum()) for j in (0, 1)])
    return dict(G_one=np.where(live, ratio(g[:, 1].sum(), g[:, 0].sum()), 0.), G_kind=np.where(live, ak[kind], 0.), G_scalar=ratio(g[:, 1], g[:, 0]), G_chan=ratio(S[..., 1], S[..., 0]))
def r2(S, a):
    """share of the sum of squares of dE explained by a dF, not centred; nan where dE = 0 by construction"""
    a = np.asarray(a); a = a[:, None] if a.ndim == 1 else a; ee = S[..., 2].sum(1); res = (S[..., 2] - 2 * a * S[..., 1] + a * a * S[..., 0]).sum(1); o = np.full(len(S), np.nan); o[2:] = 1 - res[2:] / ee[2:]; return o
def cosine(S): g = S.sum(1); o = np.full(len(S), np.nan); o[2:] = g[2:, 1] / np.sqrt(g[2:, 0] * g[2:, 2]); return o
def shuffle(a, seed=SEED):
    """gains permuted inside a kind, groups 2 to N - 1 (group 1 has no gain). -> permuted gains, the permutation"""
    rng = np.random.default_rng(seed); p = np.arange(len(a))
    for j in (0, 1): g = np.arange(2 + j, len(a), 2); p[g] = rng.permutation(g)
    return a[p], p

# ---- the real model
def load():
    global L; L = fixed.load(); return L                                        # fixed.main and level.main are never called: nothing is written in ../F or ../L
def note(m):
    with open(GD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def setup(X):
    c, net = L.batch(X); H = c["H"]; oH = {k: net.raw(0, k, H[k]) for k in range(1, net.N)}; return c, net, {k: net.raw(1, k, H[k]) - oH[k] for k in range(1, net.N)}, oH
def logq(net, h): return (net.pick(net.head(h))[0] @ net.E.T).log_softmax(-1)
def kl(lp, lq): return (lp.exp() * (lp - lq)).sum(-1)
def metrics(c, lq, lr):
    """per position, one window: KL(original || X), top-1 agreement with the original, cross-entropy, KL(REAL || X), top-1 agreement with REAL. The first three as fixed.metrics"""
    lp = c["lp"][0]; t = lq.argmax(-1); return torch.stack([kl(lp, lq), (t == lp.argmax(-1)).float(), -lq.gather(-1, c["nxt"][0][:, None])[:, 0], kl(lr, lq), (t == lr.argmax(-1)).float()]).cpu().double().numpy()
def rules(net, H, src, oH, A): return dict(REAL=None, FS=no_term, LIN=lin_rule(net, H)) | {m: gain_rule(H, oH, A[m]) for m in GAINS + ("G_scalar_shuf",)}
def fd64(k, H, x, e):
    """J_E x at H by central differences in float64 on the CPU, on copies of the two blocks, through the model's own forward (SDPA). The library's RMSNorm casts to float32 inside, so its formula is put back in float64. -> J_E x, largest relative gap of the two copies to the real groups at H"""
    pe = tuple(t.cpu().double() for t in L.P); H0 = H; H, x = H.cpu().double(), x.cpu().double(); out = []; v = 0.
    for M in (L.org, L.cod):
        b = copy.deepcopy(M.layers[k // 2]).cpu().double()
        for n in (b.input_layernorm, b.post_attention_layernorm, b.self_attn.q_norm, b.self_attn.k_norm): n.forward = lambda y, n=n: n.weight * y * (y.pow(2).mean(-1, keepdim=True) + n.variance_epsilon).rsqrt()
        f = (lambda h: b.mlp(b.post_attention_layernorm(h))) if k % 2 else (lambda h: b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0]); v = max(v, rel(f(H), L.raw(M, k, H0).cpu().double())); out.append((f(H + e * x) - f(H - e * x)) / (2 * e))
    return out[1] - out[0], v
def gate(X):
    """identities only. A difference between two routes to the same number is printed, never the number; the losses of the new networks are not computed at all, only whether their streams are finite"""
    G = {}; t0 = time.perf_counter(); c, net, src, oH = setup(X); H = c["H"]; N = net.N; say = L.say; m = lambda h: fixed.metrics(net, c, h)[0].mean(); st = lambda h: net.pick(net.head(h))
    fr, ff = fixed.forward(net, H, modes("REAL"), src), fixed.forward(net, H, modes("FS"), src); hr, S = collect(net, H, src, oH); hf = forward(net, H, src, no_term); lr = logq(net, hr); k3 = lambda h: kl(c["lp"][0], logq(net, h)).mean().item()
    s2 = {k: source(net, k, H[k]) for k in range(1, N)}; G["sources against fixed.source, worst relative"] = (max(rel(src[k], s2[k]) for k in s2), 1e-7); del s2
    G["REAL: loss against F/fixed.py, nat"] = (abs(m(hr) - m(fr)), 1e-6); G["REAL: final state, relative"] = (rel(st(hr), st(fr)), 1e-6); G["FS: loss against F/fixed.py, nat"] = (abs(m(hf) - m(ff)), 1e-6); G["FS: final state, relative"] = (rel(st(hf), st(ff)), 1e-6)
    G["metrics: KL column against fixed.metrics, worst position, nat"] = (float(np.abs(metrics(c, lr, lr)[:3] - fixed.metrics(net, c, hr)).max()), 1e-6)
    z = forward(net, H, src, gain_rule(H, oH, np.zeros(N))); G["all gains 0 against FS, loss, nat"] = (abs(m(z) - m(hf)), 1e-6); z = forward(net, H, src, gain_rule(H, oH, np.zeros((N, L.D)))); G["all channel gains 0 against FS, loss, nat"] = (abs(m(z) - m(hf)), 1e-6)
    z = forward(net, H, src, exact_rule(net, src)); G["C = exact dE against REAL, loss, nat"] = (abs(m(z) - m(hr)), 1e-6); G["the same, final state, relative"] = (rel(st(z), st(hr)), 1e-4); del z, fr, ff
    G["group 1: dE and dF on the real trajectory (clean input), sum of squares"] = (float(S[1].__abs__().max()), 1e-12)
    keep = {}; h = H[1]
    for k in range(1, 37): keep[k] = h; h = net.fix(h + net.raw(1, k, h), k)
    for k in (21, 36):
        x = keep[k] - H[k]; a = lin_rule(net, H)(k, keep[k], None).cpu().double(); (b, v), (b2, _) = fd64(k, H[k], x, 1e-4), fd64(k, H[k], x, 5e-5); G[f"float64 copies of group {k} against the real groups, value, relative"] = (v, 1e-4); G[f"LIN: J_E dh of group {k} against float64 central differences on the CPU, relative"] = (rel(a, b), 1e-3); G[f"   step control of that difference, 1e-4 against 5e-5, group {k}"] = (rel(b, b2), 1e-5)
    del keep, h; say("identities", f"{time.perf_counter() - t0:.0f} s")
    # planted truth on the original weights: coded_k = (1 + a_k) F_k + fixed noise. The fit must return a_k, and G_scalar must be REAL
    rng = np.random.default_rng(SEED); a = np.r_[0., 0., rng.uniform(-.5, .1, N - 2)]; g = torch.Generator().manual_seed(1); P = copy.copy(net); base = net.raw; nz = {k: .3 * oH[k].pow(2).mean(-1, keepdim=True).sqrt() * torch.randn(oH[k].shape, generator=g).to(oH[k]) for k in oH}; P.raw = lambda w, k, h: base(0, k, h) * (1 + float(a[k])) + nz[k] if w else base(0, k, h)
    ps = {k: source(P, k, H[k]) for k in oH}; ph, pS = collect(P, H, ps, oH); pf = fit(pS)["G_scalar"]; G["planted gains on the original weights: worst error of the 54 fitted gains"] = (float(np.abs(pf - a).max()), 1e-3); G["planted gains: G_scalar with the fitted gains against its REAL, loss, nat"] = (abs(m(forward(P, H, ps, gain_rule(H, oH, pf))) - m(ph)), 1e-4); del P, ps, ph, nz
    A = fit(S); A["G_scalar_shuf"], p = shuffle(A["G_scalar"]); fin = all(np.isfinite(v).all() for v in A.values()); G["fit on this window: gains finite, group 1 at 0 (0 = yes)"] = (float(not (fin and all((v[:2] == 0).all() for v in A.values()))), .5)
    G["the permutation keeps the kind and the gains (0 = yes)"] = (float(not ((p % 2 == np.arange(N) % 2).all() and (np.sort(p) == np.arange(N)).all() and p[1] == 1)), .5)
    L.sync(); t = time.perf_counter(); setup(X); L.sync(); say("time, clean pass and 55 sources", f"{time.perf_counter() - t:.3f} s"); t = time.perf_counter(); collect(net, H, src, oH); L.sync(); say("time, REAL with the sums of the fit", f"{time.perf_counter() - t:.3f} s")
    for v, r in rules(net, H, src, oH, A).items():
        if r is None: continue
        L.sync(); t = time.perf_counter(); h = forward(net, H, src, r); ok = bool(torch.isfinite(logq(net, h)).all()); L.sync(); say("time,", v, f"{time.perf_counter() - t:.3f} s"); G[f"{v} runs to the end, output finite (0 = yes)"] = (float(not ok), .5); del h
    say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G
def fit_windows():
    rec = json.loads((GD / "fit_lot.json").read_text()); lot = json.loads((ND / "lot.json").read_text())["chunks"]; assert rec["split"] == "train" and not set(rec["chunks"]) & set(lot) and len(rec["chunks"]) == 8
    x = L.sb.grid(L.ids("train"), 2048)[np.array(rec["chunks"])][:, :L.T].astype(np.int64); assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"], "fit windows changed"; return x
def do_fit(X):
    out = GD / "fit.npz"; assert not out.exists(), f"{out} exists"; S = []; t0 = time.perf_counter()
    for w in range(len(X)):
        c, net, src, oH = setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); S.append(collect(net, c["H"], src, oH)[1]); L.say("fit window", w, f"{time.perf_counter() - t0:.0f} s"); del c, net, src, oH
        if L.DEV == "mps": L.empty()
    S = np.stack(S); T = S.sum(0); A = fit(T); assert np.isfinite(S).all() and all(np.isfinite(v).all() for v in A.values()); A["G_scalar_shuf"], p = shuffle(A["G_scalar"])
    np.savez(out, S=S, perm=p, seed=SEED, models=GAINS, r2=np.stack([r2(T, A[m]) for m in GAINS]), cos=cosine(T), code=CODE(), **A); note(f"fit.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE fit")
def run(X):
    out = GD / "gain.npz"; assert not out.exists(), f"{out} exists"; fz = np.load(GD / "fit.npz"); assert str(fz["code"]) == CODE(), "fit.npz was written by another code"; A = {m: fz[m] for m in GAINS + ("G_scalar_shuf",)}; F = np.load(FNPZ); fv = [str(v) for v in F["var"]]
    R = np.zeros((len(X), len(NETS), 5, L.NPOS)); chk = np.zeros((len(X), 4)); S = []; t0 = time.perf_counter(); assert len(X) == len(F["kl"])
    for w in range(len(X)):
        c, net, src, oH = setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]; hr, s = collect(net, H, src, oH); S.append(s); lr = logq(net, hr); r = rules(net, H, src, oH, A)
        for j, v in enumerate(NETS):
            R[w, j] = metrics(c, lr if v == "REAL" else logq(net, forward(net, H, src, r[v])), lr)
            if j < 2:
                chk[w, j] = np.abs(R[w, j, 0].mean() - F["kl"][w, fv.index(v)].mean())
                if not chk[w, j] < TOL: raise SystemExit(f"window {w}: {v} is {chk[w, j]:.2e} nat off F/fixed.npz. Nothing is written")
        chk[w, 2] = abs(metrics(c, logq(net, forward(net, H, src, gain_rule(H, oH, np.zeros(net.N)))), lr)[0].mean() - R[w, 1, 0].mean()); chk[w, 3] = abs(metrics(c, logq(net, forward(net, H, src, exact_rule(net, src))), lr)[0].mean() - R[w, 0, 0].mean())
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, largest identity gap {chk[w].max():.1e} nat, finite {bool(np.isfinite(R[w]).all())}"); del c, net, src, oH, H, hr, lr, r
        if L.DEV == "mps": L.empty()
    S = np.stack(S); T = S.sum(0)
    np.savez(out, nets=NETS, kl=R[:, :, 0], top1=R[:, :, 1], ce=R[:, :, 2], klR=R[:, :, 3], top1R=R[:, :, 4], chk=chk, chk_names=["REAL - F/fixed.npz", "FS - F/fixed.npz", "all gains 0 - FS", "exact dE - REAL"], S=S, models=GAINS, r2=np.stack([r2(T, A[m]) for m in GAINS]), cos=cosine(T), cos_w=np.stack([cosine(s) for s in S]), fixed_sha=sha(FNPZ), fit_sha=sha(GD / "fit.npz")); note(f"gain.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def gate_window():
    X = fixed.gate_window(); rec = json.loads((L.IT / "lots.json").read_text())["FIT"]; assert rec["chunks"][0] not in json.loads((GD / "fit_lot.json").read_text())["chunks"]; return X
def main(st):
    if st not in ("gate", "fit", "run"): raise SystemExit(__doc__)
    if st != "gate": check_seal()
    if st == "run" and not (GD / "fit.npz").exists(): raise SystemExit("fit.npz is missing: run the stage fit first")
    load(); note(f"{st} opened on {L.DEV}")
    if st == "fit": return do_fit(fit_windows())
    if st == "run": return run(L.lot16())
    G = gate(gate_window()); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()]
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (GD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
