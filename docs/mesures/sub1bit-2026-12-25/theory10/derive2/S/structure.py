"""Is the answer a coded block loses under upstream damage the answer of what the coder removed? .5 b/w container. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_s.sh):  structure.py gate   (after build_float.py; 2 train windows outside the lot and outside the fit windows: identities, structure and times, never a gain nor a loss)
                                               structure.py fit    (after the seal: the 8 train windows of ../G/fit_lot.json, writes fit.npz)
                                               structure.py run    (after fit: the 16 train windows of ../N/lot.json, writes struct.npz)
The file is not called struct.py: that name hides Python's own module struct, and numpy and torch then fail to import. ../H/derived.py and what it imports are used unchanged; nothing is written in their folders."""
import sys, json, subprocess, time, copy, types
from pathlib import Path
sys.dont_write_bytecode = True
SD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S"); D2 = SD.parent; HD, GD, FD, LD, ND, TH = D2 / "H", D2 / "G", D2 / "F", D2 / "L", D2 / "N", D2.parent; HNPZ, HFIT = HD / "derived.npz", HD / "fit.npz"
sys.path[:0] = [str(HD), str(GD), str(FD), str(LD)]
import numpy as np, torch, derived as dv, gain, fixed; from derived import members, real, probe, direction, CONF; from fixed import sha; from gain import no_term, logq, metrics
HERE = ("LINES.md", "SPEC.md", "structure.py", "build_float.py", "build.json", "read_struct.py", "run_s.sh", "gate.pass")
CHAIN = (HD / "derived.py", GD / "gain.py", GD / "fit_lot.json", FD / "fixed.py", LD / "level.py", LD / "jets.py", LD / "quad.py", ND / "lot.json", TH / "frozen/frozen.py", TH / "curv/curv.py"); OUTSIDE = (HNPZ, HFIT) + CHAIN
CODE = lambda: "".join(sha(p) for p in (SD / "structure.py", SD / "build_float.py", SD / "build.json") + CHAIN)
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (SD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (SD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [SD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == SD else str(f)
        if not f.exists() or seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent, absent from SEAL.sha256, or changed")
    if json.loads((SD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the networks. Group kinds: 0 = F original, 1 = Q coded, 2 = CUT, 3 = REFIT
NETS = ("REAL", "FS", "CUT", "REFIT", "CUT_g", "RECON"); PROBES = ("CLEAN", "ISO_0.5", "NAT_0.5"); H_SET = ("SHR", "ISO_0.5", "NAT_0.5"); KIND = ("F", "Q", "CUT", "REFIT"); TOL = 1e-5; TOLG = 1e-3     # nat; gain
def answer(net, H, R, base, on, see=None):
    """h_{k+1} = fix[ h + F_k(h*) + E_k(h*) + R_k(h) - R_k(h*) ] for k in the set, h + F_k(h) for the others. base[k] = Q_k(h*) - R_k(h*)"""
    h = H[1]
    for k in range(1, net.N):
        if see: see(k, h)
        h = net.fix(h + ((R(k, h) + base[k]) if k in on else net.raw(0, k, h)), k)
    return h
def standin(net, val, j, g=None):
    """-> R, base for the kind j, times 1 + g_k. val[j][k] = kind j of group k on the clean stream"""
    if g is None: return (lambda k, h: net.raw(j, k, h)), {k: val[1][k] - val[j][k] for k in val[1]}
    return (lambda k, h: (1 + float(g[k])) * net.raw(j, k, h)), {k: val[1][k] - (1 + float(g[k])) * val[j][k] for k in val[1]}
def recon(net, val):
    """the complement of CUT: R = F + (Q - CUT), so that dR = dF - (dCUT - dQ). -> R, base = Q(h*) - R(h*) = CUT(h*) - F(h*)"""
    return (lambda k, h: net.raw(0, k, h) + (net.raw(1, k, h) - net.raw(2, k, h))), {k: val[2][k] - val[0][k] for k in val[1]}
def nets(net, H, src, val, g, on, see=None):
    """the last streams, in the order of NETS. REAL and FS are the functions of ../H/derived.py"""
    yield real(net, H, on, see); yield dv.forward(net, H, src, no_term, on)
    for a in ((2, None), (3, None), (2, g)): yield answer(net, H, *standin(net, val, *a), on)
    yield answer(net, H, *recon(net, val), on)

# ---- the block-local sums. Group k alone, at the clean point and under the probes ISO_0.5 and NAT_0.5 of ../H/
def gram(net, xs): X = torch.stack([net.zero(x) for x in xs]).cpu().double().flatten(1); return (X @ X.T).numpy()
def measure(net, H, val, H2, w):
    """-> PROBES x N x 4 x 4: inner products of the values (CLEAN) or of the changes (probes) of F, Q, CUT, REFIT. First position left out, as in H"""
    S = np.zeros((len(PROBES), net.N, 4, 4))
    for k in range(1, net.N):
        S[0, k] = gram(net, [val[j][k] for j in range(4)])
        for i, kind in enumerate(("ISO", "NAT")): h = H[k] + probe(net, k, H[k], direction(kind, k, H, H2, w), .5); S[1 + i, k] = gram(net, [net.raw(j, k, h) - val[j][k] for j in range(4)])
    return S
class Road:
    """what a trajectory says at the input of every group: median over positions of |h - h*| / |h*| and |h| / |h*|; with val, the inner products of dF, dQ, dCUT, dREFIT under its own damage. First position left out. Stored, never logged"""
    def __init__(s, net, H, val=None, on=()): s.net, s.H, s.val, s.on, s.size, s.S = net, H, val, on, np.zeros((net.N, 2)), np.zeros((net.N, 4, 4)); s.size[0, 1] = 1.
    def __call__(s, k, h):
        n = s.H[k].norm(dim=-1); s.size[k] = [float(np.median((x.norm(dim=-1) / n)[0, 1:].cpu().double().numpy())) for x in (h - s.H[k], h)]
        if s.val and k in s.on: s.S[k] = gram(s.net, [s.net.raw(j, k, h) - s.val[j][k] for j in range(4)])
def div(a, b): return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
def gains(S): """gain of Q, CUT, REFIT against F: <dR - dF, dF> / <dF, dF>"""; return div(S[..., 1:, 0], S[..., 0, 0][..., None]) - 1
def share(S): """1 - |dQ - dR|^2 / |dQ|^2 for CUT, REFIT"""; q = S[..., 1, 1][..., None]; return div(2 * S[..., 1, 2:] - np.stack([S[..., 2, 2], S[..., 3, 3]], -1), q)
def shrink(S): """c_k of CUT_g: <Q - CUT, CUT> / <CUT, CUT> at the clean point. Group 1 at 0: its input is clean in every network"""; c = div(S[0, :, 1, 2], S[0, :, 2, 2]) - 1; c[:2] = 0; return c

# ---- the real model
def load():
    global L; L = dv.load(); return L
def attach(parts):
    """the two stand-in models: the original's blocks with other weights. parts: block -> tensors of build_float.py"""
    global CUT, REF; CUT, REF = (types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)) for _ in range(2)); put = lambda M, l, t, x: setattr(M.layers[l].get_submodule(L.PATHS[t]).weight, "data", x)
    for l, p in parts.items():
        p = {t: x.to(L.DEV) for t, x in p.items()}; I = p["I"]; o = lambda t: L.org.layers[l].get_submodule(L.PATHS[t]).weight.data
        for t in ("gate", "up"): x = torch.zeros_like(o(t)); x[I] = o(t)[I]; put(CUT, l, t, x); put(REF, l, t, x)
        for M, d in ((CUT, o("down")[:, I]), (REF, p["down"])): x = torch.zeros_like(o("down")); x[:, I] = d; put(M, l, "down", x)
        if l:
            for t in "qkv": put(CUT, l, t, p[t]); put(REF, l, t, p[t])
            put(CUT, l, "o", p["o_cut"]); put(REF, l, "o", p["o_refit"])
def parts():
    from safetensors.torch import load_file; j = json.loads((SD / "build.json").read_text()); assert all(sha(f) == s for f, s in j["code"].items()), "build_float.py or a file of the builder changed since the build"; d = SD / "w/parts"
    assert len(j["parts"]) == 28 and all(sha(d / f) == s for f, s in j["parts"].items()), "w/parts changed since the build"; return {int(f[:2]): load_file(str(d / f)) for f in j["parts"]}, j
def note(m):
    with open(SD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def empty():
    if L.DEV == "mps": L.empty()
def setup(X):
    c, net, src, oH = gain.setup(X); H = c["H"]; net.M = (L.org, L.cod, CUT, REF); val = {0: oH} | {j: {k: net.raw(j, k, H[k]) for k in range(1, net.N)} for j in (1, 2, 3)}; return c, net, src, val
def spectrum(W, r, seed=0):
    """singular values of W times a Gaussian block of r + 24 columns: W has rank r or less exactly when only r of them are not zero"""
    X = W.detach().cpu().double(); return torch.linalg.svdvals(X @ torch.randn(X.shape[1], r + 24, generator=torch.Generator().manual_seed(seed), dtype=X.dtype)).numpy()
def structure(P, ranks):
    """what is kept, in the coded model and in the two stand-ins: gaps only"""
    G = {}; w = lambda M, l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data; bad = 0; a, z = [], []
    for l, p in P.items():
        I = p["I"].to(L.DEV); keep = torch.zeros(len(w(L.org, l, "gate")), dtype=torch.bool, device=L.DEV); keep[I] = True
        for M in (L.cod, CUT, REF): bad += int((((w(M, l, "gate") != 0).any(1) != keep) | ((w(M, l, "up") != 0).any(1) != keep) | ((w(M, l, "down") != 0).any(0) != keep)).sum())
        for M in (CUT, REF): a += [float((w(M, l, t)[keep] - w(L.org, l, t)[keep]).abs().max()) for t in ("gate", "up")]; z += [float(w(M, l, t)[~keep].abs().max()) for t in ("gate", "up")] + [float(w(M, l, "down")[:, ~keep].abs().max())]
        a.append(float((w(CUT, l, "down")[:, keep] - w(L.org, l, "down")[:, keep]).abs().max()))
    G["MLP, 28 blocks: neurons not kept or not removed as in the coded model, CUT and REFIT"] = (float(bad), .5); G["MLP: kept weights of CUT, and kept gate and up of REFIT, against the original's, largest difference"] = (max(a), 1e-30); G["MLP: removed weights of CUT and REFIT, largest value"] = (max(z), 1e-30)
    for nm, M in (("the coded model", L.cod), ("CUT", CUT), ("REFIT", REF)):
        s = [(spectrum(w(M, l, t), ranks[t]), ranks[t]) for l in P if l for t in "qkvo"]; G[f"attention, 27 blocks, {nm}: ranks {'/'.join(str(ranks[t]) for t in 'qkvo')}, singular value r + 1 over value r, worst of 108"] = (max(float(x[r] / x[r - 1]) for x, r in s), 1e-2)
    G["attention: q, k, v of CUT and REFIT are the same (0 = yes)"] = (float(any(not torch.equal(w(CUT, l, t), w(REF, l, t)) for l in P if l for t in "qkv")), .5); return G
def gate(X, X2, P, ranks):
    """gaps between two routes to one number, never the number. Gains and shares of the stand-ins are computed to run the networks: neither printed nor saved"""
    say = L.say; t0 = time.perf_counter(); G = structure(P, ranks); say("structure", f"{time.perf_counter() - t0:.0f} s"); c, net, src, val = setup(X); H = c["H"]; H2 = dv.clean(X2); N = net.N; m = lambda h: fixed.metrics(net, c, h)[0].mean(); on = {v: members(v, N) for v in CONF}
    for v in CONF:
        r, f = m(real(net, H, on[v])), m(dv.forward(net, H, src, no_term, on[v])); md = lambda q: ["o"] + [q if k in on[v] else "o" for k in range(1, N)]
        G[f"{v}: REAL and FS against the modes of F/fixed.py, worst, nat"] = (max(abs(r - m(fixed.forward(net, H, md("r"), src))), abs(f - m(fixed.forward(net, H, md("f"), src)))), 1e-6)
        G[f"{v}: R = Q against REAL of H/derived.py, nat"] = (abs(m(answer(net, H, *standin(net, val, 1), on[v])) - r), 1e-6); G[f"{v}: R = F against FS of H/derived.py, nat"] = (abs(m(answer(net, H, *standin(net, val, 0), on[v])) - f), 1e-6)
    a = m(answer(net, H, *standin(net, val, 2), on["full"])); G["CUT_g with c = 0 against CUT, nat"] = (abs(m(answer(net, H, *standin(net, val, 2, np.zeros(N)), on["full"])) - a), 1e-6); del a
    Pn = copy.copy(net); Pn.raw = lambda w, k, h: L.raw((L.org, CUT, CUT, REF)[w], k, h); pv = dict(val) | {1: val[2]}; G["planted, coded = CUT: RECON against FS, five sets, worst, nat"] = (max(abs(m(answer(Pn, H, *recon(Pn, pv), on[v])) - m(answer(Pn, H, *standin(Pn, pv, 0), on[v]))) for v in CONF), 1e-6)
    Pn = copy.copy(net); Pn.raw = lambda w, k, h: L.raw((L.org, L.cod, L.org, REF)[w], k, h); pv = dict(val) | {2: val[0]}; G["planted, cut = original: RECON against REAL, five sets, worst, nat"] = (max(abs(m(answer(Pn, H, *recon(Pn, pv), on[v])) - m(real(net, H, on[v]))) for v in CONF), 1e-6)
    ro = Road(net, H, val, on["full"]); real(net, H, on["full"], ro); cs = gain.collect(net, H, src, val[0])[1].sum(1); q = ro.S[2:]; mine = np.stack([q[:, 0, 0], q[:, 1, 0] - q[:, 0, 0], q[:, 1, 1] - 2 * q[:, 1, 0] + q[:, 0, 0]], -1); G["along REAL, full: sums of dF dF, dE dF, dE dE against G/gain.py's, worst relative of 54 groups"] = (float(np.abs(mine / cs[2:] - 1).max()), 1e-2)
    G["along REAL and FS, five sets: sums and stream sizes finite (0 = yes)"] = (0., .5)
    for v in CONF:
        a, b = Road(net, H, val, on[v]), Road(net, H); real(net, H, on[v], a); answer(net, H, *standin(net, val, 0), on[v], b)
        if not all(np.isfinite(x).all() for x in (a.S, a.size, b.size)): G["along REAL and FS, five sets: sums and stream sizes finite (0 = yes)"] = (1., .5)
    del ro, cs, q, mine, a, b
    for j, nm in ((2, "CUT"), (3, "REFIT")):                                      # planted: the coded model IS the stand-in
        Pn = copy.copy(net); K = (L.org, net.M[j], CUT, REF); Pn.M = K; Pn.raw = lambda w, k, h, K=K: L.raw(K[w], k, h); pv = dict(val) | {1: val[j]}; G[f"planted, coded = {nm}: its network against its own REAL, five sets, worst, nat"] = (max(abs(m(answer(Pn, H, *standin(Pn, pv, j), on[v])) - m(real(Pn, H, on[v]))) for v in CONF), 1e-6)
    empty(); L.sync(); t = time.perf_counter(); S = measure(net, H, val, H2, 0); L.sync(); say("time, block-local sums on 55 groups", f"{time.perf_counter() - t:.2f} s"); g = shrink(S)
    G["block-local: gains, shares and c finite on groups 1 to 55 (0 = yes)"] = (float(not (np.isfinite(gains(S)[:, 1:]).all() and np.isfinite(share(S)[:, 1:]).all() and np.isfinite(g).all())), .5)
    ds = dv.measure(net, H, src, val[0], H2, 0); dm = dv.gains(ds)[0]; G["block-local: gains of the coded groups against H/derived.py's own measure, three probes, worst of 165"] = (float(np.abs(gains(S)[:, 1:, 0] - dm[[dv.SETS.index(s) for s in H_SET]][:, 1:]).max()), TOLG)
    t = time.perf_counter()
    for v in CONF: G[f"{v}: the six networks run to the end, outputs finite (0 = yes)"] = (float(not all(bool(torch.isfinite(dv.metrics_t(net, c, h)).all()) for h in nets(net, H, src, val, g, on[v]))), .5)
    L.sync(); say("time, the 30 networks", f"{time.perf_counter() - t:.1f} s"); say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G
def do_fit(X):
    out = SD / "fit.npz"; assert not out.exists(), f"{out} exists"; hf = np.load(HFIT); hi = [[str(s) for s in hf["sets"]].index(s) for s in H_SET]; assert len(hf["measured_w"]) == len(X); S = []; gap = 0.; t0 = time.perf_counter(); x = lambda w: torch.from_numpy(X[w % len(X)][None]).to(L.DEV)
    for w in range(len(X)):
        c, net, src, val = setup(x(w)); s = measure(net, c["H"], val, dv.clean(x(w + 1)), w); S.append(s); e = float(np.abs(gains(s)[:, 1:, 0] - hf["measured_w"][w][hi][:, 1:]).max()); gap = max(gap, e); L.say("fit window", w, f"{time.perf_counter() - t0:.0f} s, coded gains against H/fit.npz, worst {e:.1e}")
        if not e < TOLG: raise SystemExit("the coded gains are not those of H/fit.npz: other probes or another container. Nothing is written")
        del c, net, src, val; empty()
    S = np.stack(S); T = S.sum(0); assert np.isfinite(S).all()
    np.savez(out, probes=PROBES, kinds=KIND, S=S, gains=gains(T), share=share(T), c=shrink(T), hgap=gap, code=CODE(), hfit_sha=sha(HFIT)); note(f"fit.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE fit")
def run(X):
    out = SD / "struct.npz"; assert not out.exists(), f"{out} exists"; ft = np.load(SD / "fit.npz"); assert str(ft["code"]) == CODE(), "fit.npz comes from another code"; g = ft["c"]; Z = np.load(HNPZ); hn = [str(v) for v in Z["nets"]]; assert [str(v) for v in Z["conf"]] == list(CONF) and len(Z["kl"]) == len(X); ref = Z["kl"][:, :, [hn.index(v) for v in NETS[:2]]].mean(-1)
    R = np.zeros((len(X), len(CONF), len(NETS), 5, L.NPOS)); chk = np.zeros((len(X), len(CONF), 4)); road = np.zeros((len(X), len(CONF), 56, 4, 4)); size = np.zeros((len(X), len(CONF), 2, 56, 2)); t0 = time.perf_counter()
    for w in range(len(X)):
        c, net, src, val = setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]
        for i, v in enumerate(CONF):
            on = members(v, net.N); lr = None; see = Road(net, H, val, on), Road(net, H)
            for j, h in enumerate(nets(net, H, src, val, g, on, see[0])):
                lq = logq(net, h); lr = lq if j == 0 else lr; R[w, i, j] = metrics(c, lq, lr); del h, lq
                if j < 2:
                    chk[w, i, j] = abs(R[w, i, j, 0].mean() - ref[w, i, j])
                    if not chk[w, i, j] < TOL: raise SystemExit(f"window {w}: {v} {NETS[j]} is {chk[w, i, j]:.2e} nat off H/derived.npz. Nothing is written")
            for j, k in ((2, 1), (3, 0)): chk[w, i, j] = abs(metrics(c, logq(net, answer(net, H, *standin(net, val, k), on, see[1] if j == 3 else None)), lr)[0].mean() - R[w, i, 1 - k, 0].mean())
            road[w, i] = see[0].S; size[w, i] = see[0].size, see[1].size
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, largest identity gap {chk[w].max():.1e} nat, finite {bool(np.isfinite(R[w]).all())}"); del c, net, src, val, H, lr; empty()
    np.savez(out, conf=CONF, nets=NETS, **{n: R[:, :, :, j] for j, n in enumerate(("kl", "top1", "ce", "klR", "top1R"))}, road=road, size=size, chk=chk, chk_names=["REAL - H/derived.npz", "FS - H/derived.npz", "R = Q - REAL", "R = F - FS"], c=g, fit_sha=sha(SD / "fit.npz"), derived_sha=sha(HNPZ), hfit_sha=sha(HFIT), build_sha=sha(SD / "build.json")); note(f"struct.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def main(st):
    if st not in ("gate", "fit", "run"): raise SystemExit(__doc__)
    if st != "gate": check_seal()
    if not (SD / "build.json").exists(): raise SystemExit("build.json is missing: run the stage build first")
    if st == "run" and not (SD / "fit.npz").exists(): raise SystemExit("fit.npz is missing: run the stage fit first")
    load(); P, j = parts(); attach(P); note(f"{st} opened on {L.DEV}")
    if st == "fit": return do_fit(gain.fit_windows())
    if st == "run": return run(L.lot16())
    G = gate(*dv.gate_windows(), P, j["ranks"]); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = ["(build) " + x for x in j["checks"]] + [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()]
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (SD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
