"""Gains measured on each coded block ALONE, on the clean stream: do they give the loss of the jointly coded network, and of other sets of coded groups? .5 b/w container. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_h.sh):  derived.py gate   (2 train windows outside the lot and outside the fit windows: identities and times, never a gain of the coder nor a loss)
                                               derived.py fit    (after the seal: the 8 train windows of ../G/fit_lot.json, writes fit.npz)
                                               derived.py run    (after fit: the 16 train windows of ../N/lot.json, writes derived.npz)
The top of the file loads no model, so that toy_check.py drives the same functions. ../G/gain.py, ../F/fixed.py, ../L/*.py are used unchanged, and nothing is written in their folders."""
import sys, json, subprocess, time, copy
from pathlib import Path
sys.dont_write_bytecode = True
HD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/H"); D2 = HD.parent; GD, FD, LD, ND, TH = D2 / "G", D2 / "F", D2 / "L", D2 / "N", D2.parent; FNPZ, GNPZ, GFIT = FD / "fixed.npz", GD / "gain.npz", GD / "fit.npz"
sys.path[:0] = [str(GD), str(FD), str(LD)]
import numpy as np, torch, gain, fixed; from fixed import sha, rel; from gain import gain_rule, exact_rule, no_term, logq, metrics, ratio
HERE = ("LINES.md", "SPEC.md", "derived.py", "read_derived.py", "run_h.sh", "gate.pass")
OUTSIDE = (GD / "gain.py", GFIT, GNPZ, GD / "fit_lot.json", FD / "fixed.py", FNPZ, LD / "level.py", LD / "jets.py", LD / "quad.py", LD / "solo.npz", ND / "lot.json", TH / "frozen/frozen.py", TH / "curv/curv.py")
CODE = lambda: "".join(sha(p) for p in (HD / "derived.py", GD / "gain.py", GFIT, GD / "fit_lot.json", FD / "fixed.py", LD / "level.py", LD / "jets.py", LD / "quad.py", TH / "frozen/frozen.py", TH / "curv/curv.py"))
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (HD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (HD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [HD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == HD else str(f)
        if not f.exists() or seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent, absent from SEAL.sha256, or changed")
    if json.loads((HD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the configurations: which groups are coded. The others are ORIGINAL: no error, no correction. Partition of ../F/fixed.py
CONF = ("full", "attn", "mlp", "early", "late"); EPS = (.25, .5, 1.); PROBES = tuple(f"{d}_{e:g}" for d in ("ISO", "NAT") for e in EPS); SETS = ("SHR",) + PROBES; NETS = ("REAL", "FS", "TRAJ") + SETS; SEED = 20261231; TOL = 1e-5     # nat
def members(c, N=56): f = {"full": lambda k: True, "attn": lambda k: k % 2 == 0, "mlp": lambda k: k % 2 == 1, "early": lambda k: k < N // 2, "late": lambda k: k >= N // 2}[c]; return frozenset(k for k in range(1, N) if f(k))
def forward(net, H, src, rule, on):
    """h_{k+1} = fix[ h + F_k(h) + 1[k in on] (E_k(h*_k) + C_k) ]. rule(k, h, o) -> C_k or None, o = F_k(h). With all groups on: gain.forward"""
    h = H[1]
    for k in range(1, net.N):
        o = net.raw(0, k, h)
        if k in on: C = rule(k, h, o); o = (o + src[k]) if C is None else (o + src[k]) + C
        h = net.fix(h + o, k)
    return h
def real(net, H, on, see=None):
    """the groups of `on` really coded, each on its damaged stream; written as gain.collect writes it"""
    h = H[1]
    for k in range(1, net.N):
        if see: see(k, h)
        o = net.raw(0, k, h)
        if k in on: o = o + 1. * (net.raw(1, k, h) - o)
        h = net.fix(h + o, k)
    return h

# ---- the block-local gains. Group k alone, input H[k] (clean) or H[k] + d. The restored first position is not probed and is left out of the sums
def direction(kind, k, H, H2, w):
    """ISO: one Gaussian draw a (fit window, group), the same for the three sizes. NAT: another window's clean stream minus this one's"""
    return torch.randn(H[k].shape, generator=torch.Generator().manual_seed(SEED + 1000 * w + k), dtype=H[k].dtype).to(H[k].device) if kind == "ISO" else H2[k] - H[k]
def probe(net, k, h, u, eps):
    """u rescaled, a position at a time, to eps |h|; 0 at the first position"""
    return net.zero(u * (eps * h.norm(dim=-1, keepdim=True) / u.norm(dim=-1, keepdim=True).clamp_min(1e-30)))
def sums(net, e, f):
    e, f = (net.zero(x).cpu().double() for x in (e, f)); return [float((f * f).sum()), float((e * f).sum()), float((e * e).sum())]
def measure(net, H, src, oH, H2, w):
    """-> SETS x N x 3: sums of F F, E F, E E at the clean point for SHR, of dF dF, dE dF, dE dE for a probe"""
    S = np.zeros((len(SETS), net.N, 3))
    for k in range(1, net.N):
        S[0, k] = sums(net, src[k], oH[k])
        for i, kind in enumerate(("ISO", "NAT")):
            u = direction(kind, k, H, H2, w)
            for j, e in enumerate(EPS): h = H[k] + probe(net, k, H[k], u, e); o = net.raw(0, k, h); S[1 + 3 * i + j, k] = sums(net, (net.raw(1, k, h) - o) - src[k], o - oH[k])
    return S
def gains(S):
    """S summed over windows. -> measured gains (group 1 included, group 0 nan), network gains (group 1 at 0: its input is clean in every network)"""
    m = ratio(S[..., 1], S[..., 0]); m[:, 0] = np.nan; a = m.copy(); a[:, :2] = 0; return m, a
def cos(S): o = np.full(S.shape[:2], np.nan); o[:, 1:] = S[:, 1:, 1] / np.sqrt(S[:, 1:, 0] * S[:, 1:, 2]); return o
def damage(net, H, on):
    """|h_k - h*_k| / |h*_k| on the REAL trajectory, N x positions. Reported only: no gain reads it"""
    out = [np.zeros(H[1].shape[1])]; real(net, H, on, lambda k, h: out.append(((h - H[k]).norm(dim=-1) / H[k].norm(dim=-1))[0].cpu().double().numpy())); return np.stack(out)

# ---- the real model
def load():
    global L; L = gain.load(); return L                                         # only the loader: the stages of gain, fixed and level are never called
def note(m):
    with open(HD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def empty():
    if L.DEV == "mps": L.empty()
def clean(X): return L.clean_pass(X)["H"]
def traj(): return np.load(GFIT)["G_scalar"]
def gate(X, X2):
    """identities only. A difference between two routes to one number is printed, never the number. Gains of the real coder are computed here to run the networks: they are neither printed nor saved"""
    G = {}; c, net, src, oH = gain.setup(X); H = c["H"]; H2 = clean(X2); N = net.N; m = lambda h: fixed.metrics(net, c, h)[0].mean(); st = lambda h: net.pick(net.head(h)); say = L.say; on = {v: members(v) for v in CONF}; al = on["full"]; T = traj()
    say("sizes of the sets", {v: len(s) for v, s in on.items()}); G["the sets are 55, 27, 28, 27, 28 groups; attn + mlp = early + late = full (0 = yes)"] = (float(not ([len(on[v]) for v in CONF] == [55, 27, 28, 27, 28] and on["attn"] | on["mlp"] == on["early"] | on["late"] == al)), .5)
    g = gain.collect(net, H, src, oH)[0]; h = real(net, H, al); G["(i) full REAL against G/gain.py, loss, nat"] = (abs(m(h) - m(g)), 1e-6); G["(i) the same, final state, relative"] = (rel(st(h), st(g)), 1e-6)
    G["(ii) REAL of a set given as 55 separate groups against F/fixed.py, nat"] = (abs(m(real(net, H, frozenset(range(1, N)))) - m(fixed.forward(net, H, fixed.modes("REAL"), src))), 1e-6)
    for nm, r in (("FS", no_term), ("TRAJ", gain_rule(H, oH, T))): g = gain.forward(net, H, src, r); h = forward(net, H, src, r, al); G[f"(i) full {nm} against G/gain.py, loss, nat"] = (abs(m(h) - m(g)), 1e-6); G[f"(i) full {nm}, final state, relative"] = (rel(st(h), st(g)), 1e-6)
    none = frozenset(); G["(ii) no group coded, REAL, loss, nat"] = (abs(m(real(net, H, none))), 1e-6); G["(ii) no group coded, gain network, loss, nat"] = (abs(m(forward(net, H, src, gain_rule(H, oH, T), none))), 1e-6); del g, h
    for v in CONF:
        r, f = m(real(net, H, on[v])), m(forward(net, H, src, no_term, on[v])); G[f"(ii) {v}: gains 0 against FS, nat"] = (abs(m(forward(net, H, src, gain_rule(H, oH, np.zeros(N)), on[v])) - f), 1e-6); G[f"(ii) {v}: exact dE against REAL, nat"] = (abs(m(forward(net, H, src, exact_rule(net, src), on[v])) - r), 1e-6)
    # the definition of FS_c and REAL_c by the independent modes of F/fixed.py
    for v in CONF[1:]: G[f"(ii) {v}: REAL and FS against the modes of F/fixed.py, worst, nat"] = (max(abs(m(a) - m(fixed.forward(net, H, ["o"] + [q if k in on[v] else "o" for k in range(1, N)], src))) for a, q in ((real(net, H, on[v]), "r"), (forward(net, H, src, no_term, on[v]), "f"))), 1e-6)
    k = 21; d = probe(net, k, H[k], direction("NAT", k, H, H2, 0), .5); G["probe size: |d| / |h*| - eps, worst position"] = (float(((d.norm(dim=-1) / H[k].norm(dim=-1))[0, 1:] - .5).abs().max()), 1e-5); G["probe at the first position"] = (float(d[:, 0].abs().max()), 1e-30); empty()
    # planted truth on the original weights: coded_k = (1 + a_k) F_k
    a = np.r_[0., np.random.default_rng(SEED).uniform(-.5, .1, N - 1)]; P = copy.copy(net); base = net.raw; P.raw = lambda w, k, h: base(0, k, h) * (1 + float(a[k])) if w else base(0, k, h); ps = {k: P.raw(1, k, H[k]) - oH[k] for k in oH}
    pm, pa = gains(measure(P, H, ps, oH, H2, 0))
    for s, x in zip(SETS, pm): G[f"(iii) planted gains, {s}: worst error of the 55 measured gains"] = (float(np.abs(x[1:] - a[1:]).max()), 1e-3)
    for v in CONF: r = m(real(P, H, on[v])); G[f"(iii) planted gains, {v}: worst of the seven networks against its REAL, nat"] = (max(abs(m(forward(P, H, ps, gain_rule(H, oH, x), on[v])) - r) for x in pa), 1e-4)
    del P, ps; empty(); L.sync(); t = time.perf_counter(); S = measure(net, H, src, oH, H2, 0); L.sync(); say("time, SHR and six probes on 55 groups", f"{time.perf_counter() - t:.2f} s"); ms, A = gains(S); D = damage(net, H, al)
    G["(iv) the measured gains and the damage are finite (0 = yes)"] = (float(not (np.isfinite(ms[:, 1:]).all() and np.isfinite(D).all())), .5); t0 = time.perf_counter()
    for v in CONF: G[f"(iv) {v}: the ten networks run to the end, outputs finite (0 = yes)"] = (float(not all(bool(torch.isfinite(metrics_t(net, c, h)).all()) for h in nets(net, H, src, oH, A, T, on[v]))), .5)
    L.sync(); say("time, the 50 networks", f"{time.perf_counter() - t0:.1f} s"); say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G
def metrics_t(net, c, h): lq = logq(net, h); return torch.as_tensor(metrics(c, lq, lq))
def nets(net, H, src, oH, A, T, on):
    """the ten last streams of a configuration, in the order of NETS"""
    yield real(net, H, on); yield forward(net, H, src, no_term, on)
    for a in (T, *A): yield forward(net, H, src, gain_rule(H, oH, a), on)
def do_fit(X):
    out = HD / "fit.npz"; assert not out.exists(), f"{out} exists"; S, D = [], []; t0 = time.perf_counter(); x = lambda w: torch.from_numpy(X[w % len(X)][None]).to(L.DEV)
    for w in range(len(X)):
        c, net, src, oH = gain.setup(x(w)); H = c["H"]; H2 = clean(x(w + 1)); S.append(measure(net, H, src, oH, H2, w)); D.append(damage(net, H, members("full"))); L.say("fit window", w, f"{time.perf_counter() - t0:.0f} s"); del c, net, src, oH, H, H2; empty()
    S, D = np.stack(S), np.stack(D); T = S.sum(0); m, a = gains(T); q = cos(T); assert np.isfinite(S).all() and np.isfinite(D).all() and np.isfinite(m[:, 1:]).all()
    np.savez(out, sets=SETS, a=a, measured=m, measured_w=np.stack([gains(s)[0] for s in S]), cos=q, r2=q * q, S=S, damage=np.median(D[:, :, 1:], (0, 2)), damage_w=np.median(D[:, :, 1:], 2), eps=EPS, seed=SEED, code=CODE()); note(f"fit.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE fit")      # r2 of a one-number least-squares fit without intercept = cos^2, in sample
def run(X):
    out = HD / "derived.npz"; assert not out.exists(), f"{out} exists"; ft = np.load(HD / "fit.npz"); assert str(ft["code"]) == CODE(), "fit.npz comes from another code"; assert [str(s) for s in ft["sets"]] == list(SETS)
    F, Gz, T, A = np.load(FNPZ), np.load(GNPZ), traj(), ft["a"]; ref = {"REAL": F["kl"][:, [str(v) for v in F["var"]].index("REAL")], "FS": F["kl"][:, [str(v) for v in F["var"]].index("FS")], "TRAJ": Gz["kl"][:, [str(v) for v in Gz["nets"]].index("G_scalar")]}; assert len(X) == len(ref["FS"]) == len(ref["TRAJ"])
    R = np.zeros((len(X), len(CONF), len(NETS), 5, L.NPOS)); chk = np.zeros((len(X), 3 + 2 * len(CONF))); t0 = time.perf_counter()
    for w in range(len(X)):
        c, net, src, oH = gain.setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]
        for i, v in enumerate(CONF):
            on = members(v); lr = None
            for j, h in enumerate(nets(net, H, src, oH, A, T, on)):
                lq = logq(net, h); lr = lq if j == 0 else lr; R[w, i, j] = metrics(c, lq, lr); del h, lq
                if i == 0 and j < 3:
                    chk[w, j] = abs(R[w, 0, j, 0].mean() - ref[NETS[j]][w].mean())
                    if not chk[w, j] < TOL: raise SystemExit(f"window {w}: full {NETS[j]} is {chk[w, j]:.2e} nat off its stored value. Nothing is written")
            k = lambda r: metrics(c, logq(net, forward(net, H, src, r, on)), lr)[0].mean(); chk[w, 3 + i] = abs(k(gain_rule(H, oH, np.zeros(net.N))) - R[w, i, 1, 0].mean()); chk[w, 8 + i] = abs(k(exact_rule(net, src)) - R[w, i, 0, 0].mean())
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, largest identity gap {chk[w].max():.1e} nat, finite {bool(np.isfinite(R[w]).all())}"); del c, net, src, oH, H, lr, k; empty()
    np.savez(out, conf=CONF, nets=NETS, **{n: R[:, :, :, j] for j, n in enumerate(("kl", "top1", "ce", "klR", "top1R"))}, chk=chk, chk_names=["full REAL - F/fixed.npz", "full FS - F/fixed.npz", "full TRAJ - G/gain.npz"] + [f"{v}: gains 0 - FS" for v in CONF] + [f"{v}: exact dE - REAL" for v in CONF], traj=T, fit_sha=sha(HD / "fit.npz"), fixed_sha=sha(FNPZ), gain_sha=sha(GNPZ), gfit_sha=sha(GFIT)); note(f"derived.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def gate_windows():
    """the gate window of ../F/ and ../G/, and the next one of the same FIT lot for the NAT probe; both outside the lot and outside the fit windows"""
    bad = set(json.loads((ND / "lot.json").read_text())["chunks"]) | set(json.loads((GD / "fit_lot.json").read_text())["chunks"]); rec = json.loads((L.IT / "lots.json").read_text())["FIT"]; assert rec["split"] == "train" and not set(rec["chunks"][:2]) & bad; x = L.windows("FIT", 4); assert torch.equal(x[:1], gain.gate_window()); return x[:1], x[1:2]
def main(st):
    if st not in ("gate", "fit", "run"): raise SystemExit(__doc__)
    if st != "gate": check_seal()
    if st == "run" and not (HD / "fit.npz").exists(): raise SystemExit("fit.npz is missing: run the stage fit first")
    load(); note(f"{st} opened on {L.DEV}")
    if st == "fit": return do_fit(gain.fit_windows())
    if st == "run": return run(L.lot16())
    G = gate(*gate_windows()); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()]
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (HD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
