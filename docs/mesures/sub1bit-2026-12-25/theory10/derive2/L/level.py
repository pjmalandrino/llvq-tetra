"""The KL level and the gap to additivity along the coding path, .5 b/w container, 55 gates, output gate. Definitions: SPEC.md. Exact pass: jets.py. Imports ../../frozen/frozen.py and ../../curv/curv.py unchanged.
usage (under the GPU lock, through run_l.sh):  level.py gate      (1 FIT train window, no seal needed: prints gaps and times, never a signed term)
                                               level.py solo | diag | step | axes | axlite | axstep      (after the seal; windows of ../N/lot.json)
solo: L(1), the 55 true L(e_i), L(0), and L at t = .25, .5, .75 (partial closures).
diag: adaptive Simpson on g = t 1, a window at a time (quad.py), until the summed error estimate of the worst term is under TOL nat or NMAX points are used.
step: on the first NS windows, every final panel of diag halved.
axes: the 55 solo paths, original network only, same rule with RTOL. axlite: the same with G and K_head only: the internal curvatures of the solo paths are then known by subtraction only.
axstep: groups AXS, first NS windows, two starting panels and RTOL / 4."""
import sys, json, hashlib, subprocess, time
from pathlib import Path
LD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/L"); ND = LD.parent / "N"; TH = LD.parents[1]; sys.path.insert(0, str(LD)); sys.dont_write_bytecode = True
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
HERE = ("LINES.md", "SPEC.md", "jets.py", "quad.py", "level.py", "read_level.py", "run_l.sh"); OUTSIDE = (ND / "lot.json", TH / "frozen/frozen.py", TH / "curv/curv.py")
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (LD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (LD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [LD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == LD else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from SEAL.sha256 or changed")
CODE = lambda: sha(LD / "jets.py") + sha(LD / "quad.py") + sha(LD / "level.py")
if __name__ == "__main__" and sys.argv[1] != "gate":
    check_seal()
    if not (LD / "gate.pass").exists() or (LD / "gate.pass").read_text() != CODE(): raise SystemExit("the gate has not passed on this code")
sys.path.insert(0, str(TH / "frozen")); import frozen, curv as _cv; from frozen import *
import jets, quad; from jets import QwenNet, node, node_fast, path_loss, advance, COLS, SITE, Jet, rms_parts, rms_j
_cv.TOP = ND                                                                     # load_anchor("A") reads N/w/q_n0.5. Nothing is written there: this file has its own clock
BS = 1; NW = 16; TOL = .02; NMAX = 81; RTOL = .002; RMAX = 17; DL = .01; NS = 4; AXS = [1, 2, 3, 5, 9, 21, 36, 53]; ONE = [0.] + [1.] * (N - 1); OFF = [0.] * N
def note(m):
    with open(LD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def lot16():
    rec = json.loads((ND / "lot.json").read_text()); assert rec["split"] == "train"; x = sb.grid(ids("train"), 2048)[np.array(rec["chunks"])][:, :T].astype(np.int64); assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"], "lot changed"; return x[:NW]
def batch(X):
    """clean pass and the net of one batch. Losses and the adjoint use the lab's own forward (curv.raw, SDPA); jets.py has an explicit attention"""
    c = clean_pass(X); return c, QwenNet(org, cod, P, E, c["lp"], c["c0"], ix, raw=lambda M, k, h: raw(M, k, h), N=N)
def np_(x): return x.detach().cpu().double().numpy()
def sync(): torch.mps.synchronize() if DEV == "mps" else None
def Lt(net, c, t): return np_(path_loss(net, c["H"][1], [t * y for y in ONE], 1))
def solo_losses(net, c):
    out = np.zeros((net_B(c), N))
    for i in range(1, N): h = advance(net, i, c["H"][i], 1.); out[:, i] = np_(path_loss(net, h, OFF, i + 1))
    return out
def net_B(c): return c["B"]
def integrand(net, h0, e, i, second=True):
    """(1 - t) x (7 terms), (1 - t) x sites. i = 0: the diagonal from H_1; else the solo path of group i from H_{i+1} + t e. At t = 1 the weight is 0; at t = 0, q = p and only G is left"""
    def f(t):
        if t == 1.: return np.zeros(7), np.zeros((N, len(SITE)))
        a = (net, h0, [t * y for y in ONE], ONE, 1) if i == 0 else (net, h0 + t * e, OFF, OFF, i + 1, e); tot, si, _ = node_fast(*a, second=second and t > 0); return (1 - t) * np_(tot)[0, :7], (1 - t) * np_(si)[0]
    return f
def ray(net, c, i, tol=None, base=1, second=True):
    """solo path of group i: its input is the clean stream, so h_{i+1}(t) = H_{i+1} + t P0 E_i and only the original network follows"""
    if i == N - 1: pass                                                          # the last group is followed by the last norm only: same code
    e = net.zero(raw(cod, i, c["H"][i]) - raw(org, i, c["H"][i])); return quad.adapt(integrand(net, c["H"][i + 1], e, i, second), tol or RTOL, RMAX, base)
def d2(f, t, e): return (-f(t + 2 * e) + 16 * f(t + e) - 30 * f(t) + 16 * f(t - e) - f(t - 2 * e)) / (12 * e * e)
def gate(X):
    """every gap is over |gap to additivity| of the same windows (mean), unless it says relative. The gap itself, and the terms, are not printed"""
    G = {}; t0 = time.perf_counter(); c, net = batch(X); B = c["B"]; h1 = c["H"][1]; mx = lambda x: float(np.abs(x).max())
    G["explicit group against the lab's forward, relative, worst of 111"] = (max(float((net.branch(m, k, Jet(c["H"][k]), False).v - raw(M, k, c["H"][k])).norm() / raw(M, k, c["H"][k]).norm()) for m, M in enumerate((org, cod)) for k in range(N) if not (m and k == 0)), 1e-4)
    L1 = Lt(net, c, 1.); Ls = solo_losses(net, c); sc = mx((L1 - Ls.sum(1)).mean()); f = stream(c, {}, [{1: 1.}], "o")[0]; G["L(1) against curv.stream, over the gap"] = (mx(L1 - kl3(c, f)[:, 0]) / sc, 1e-3); G["L(0), 55 times, over the gap"] = (55 * mx(Lt(net, c, 0.)) / sc, 5e-3); say("losses", round(time.perf_counter() - t0), "s")
    # t = .3: L is smooth there on this window. At t = .7 it bends on a scale of .002, and only the float64 stencils of f64.py converge
    t = .3; tot, si, ex = node(net, h1, [t * y for y in ONE], ONE, k0=1, forward=True); tot = np_(tot); two = np_(si).sum(1)
    G["forward recursion against adjoint, D and K types, over the gap"] = (max(mx(np_(ex["fwd"][y]) - two[:, SITE.index(y)]) for y in SITE) / sc, 5e-3)
    a, b, _ = node_fast(net, h1, [t * y for y in ONE], ONE, k0=1); G["fast pass against the channel pass, all terms and sites, over the gap"] = (max(mx(np_(a) - tot), mx(np_(b) - np_(si))) / sc, 5e-3)
    rr = torch.stack([((f_ @ E.T).softmax(-1) - c["lp"][w].exp()) @ E / NPOS for w, f_ in enumerate(net.pick(net.head(ex["h"])))]); R = lambda e: np_((net.pick(net.head(ex["h"] + e * ex["x"])) * rr).flatten(1).sum(1)); L1p = np_((net.pick(net.head_j(ex["h"], ex["x"])) * rr).flatten(1).sum(1)); e = DL / 2; v = [Lt(net, c, t + j * e) for j in (-2, -1, 1, 2)]; G["dL/dt from the tangent against the first difference of L, relative"] = (mx((v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * e) / L1p - 1), .02); G["K_head formula against the second difference of the last norm alone, over the gap"] = (mx(d2(R, 0., .05) - tot[:, 2]) / sc, .05)
    if DEV == "mps": empty()
    A = Panel(c, {k: k for k in range(1, N)}, [], "real"); q = lambda u: {k: u for k in range(1, N)}; e = {}; A.run([q(t)], "full", keep=e); st = lambda mode: (lambda u: np_((A.run([q(u)], mode, e, q(t))[0] * rr).flatten(1).sum(1)))
    ds = DL; ZF, ZT = d2(st("full"), t, ds), d2(st("T"), t, ds); G["K against FIXED of frozen.py (variant T on 55 gates), over the gap"] = (mx(ZT - tot[:, 2:7].sum(1)) / sc, .1); G["D against DIRECT of frozen.py, over the gap"] = (mx(ZF - ZT - tot[:, 1]) / sc, .1); del e, A; say("node checks", round(time.perf_counter() - t0), "s")
    def lin(u):
        h = h1
        for k in range(1, N): o = net.branch(0, k, Jet(h), False, ex["hs"][k]).v; J = net.branch(1, k, Jet(h), False, ex["hs"][k]).v; h = net.fix(h + o + u * (J - o), k)
        return np_((net.pick(net.head(h)) * rr).flatten(1).sum(1))
    G["K_norm against FULL minus norms linearised, over the gap"] = (mx(ZF - d2(lin, t, ds) - tot[:, 3]) / sc, .1); del ex; say("norms", round(time.perf_counter() - t0), "s")
    for i in (5, 21): R = ray(net, c, i); G[f"solo path of group {i}: closure against its true loss, {R['n']} points, over the gap"] = (mx(R["I"].sum() - Ls[:, i]) / sc, .01)
    say("solo paths", round(time.perf_counter() - t0), "s"); return G
def times(X):
    """seconds a node, one window"""
    c, net = batch(X); clk = {}; h1 = c["H"][1]; g = [.5 * y for y in ONE]
    def tick(nm, f): sync(); t0 = time.perf_counter(); f(); sync(); clk[nm] = time.perf_counter() - t0; say(nm, f"{clk[nm]:.3f} s")
    tick("diag node", lambda: node_fast(net, h1, g, ONE, 1)); tick("path loss", lambda: Lt(net, c, .5))
    for i in (1, 28, 50): e = net.zero(raw(cod, i, c["H"][i]) - raw(org, i, c["H"][i])); f, l = (integrand(net, c["H"][i + 1], e, i, x) for x in (True, False)); tick(f"solo path from {i}, a node", lambda: f(.5)); tick(f"solo path from {i}, a node, lite", lambda: l(.5))
    say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if DEV == "mps" else "n/a"); return clk
def pad(R):
    """the points of one adaptive integral, padded: t, weights, (1 - t) x terms, panel ends"""
    n, m = NMAX, len(R["P"]); t, w, X, Q = np.full(n, np.nan), np.full(n, np.nan), np.full((n, 7), np.nan), np.full((n, 2), np.nan); t[:R["n"]], w[:R["n"]], X[:R["n"]] = R["t"], R["w"], R["X"]; Q[:m] = [p[1:] for p in R["P"]]; return dict(t=t, w=w, X=X, P=Q)
def stage(st, X):
    out = LD / f"{st}.npz"; pn = LD / f"{st}.partial.npz"; assert not out.exists(), f"{out} exists"; A = {}; i0 = 0; t0 = time.perf_counter(); W = NS if st in ("step", "axstep") else len(X)
    if pn.exists(): z = np.load(pn); i0 = int(z["done"]); A = {k: z[k] for k in z.files if k != "done"}; say("resumed at window", i0)
    dz = dict(np.load(LD / "diag.npz")) if st == "step" else None
    for b in range(i0, W):
        c, net = batch(torch.from_numpy(X[b:b + 1]).to(DEV)); r = {}; f = integrand(net, c["H"][1], None, 0)
        if st == "solo": r = dict(L1=Lt(net, c, 1.)[0], L0=Lt(net, c, 0.)[0], Ls=solo_losses(net, c)[0], Lg=np.array([Lt(net, c, t)[0] for t in (.25, .5, .75)]))
        if st == "diag": R = quad.adapt(f, TOL, NMAX); r = dict(I=R["I"], J=R["J"], n=R["n"], err=R["err"], absD=R["w"] @ np.abs(R["X"][:, 1])) | pad(R)
        if st == "step":
            k = np.isfinite(dz["t"][b]); q = np.isfinite(dz["P"][b][:, 0]); R = quad.halve(f, dict(V={float(t): (x, 0.) for t, x in zip(dz["t"][b][k], dz["X"][b][k])}, P=[[0., float(u), float(v)] for u, v in dz["P"][b][q]])); r = dict(I=R["I"], n=R["n"])
        if st in ("axes", "axlite", "axstep"):
            R = [ray(net, c, i, RTOL / 4, 2) if st == "axstep" else ray(net, c, i, second=st == "axes") for i in (AXS if st == "axstep" else range(1, N))]; r = dict(I=np.stack([x["I"] for x in R]), J=np.stack([x["J"] for x in R]), n=np.array([x["n"] for x in R]), err=np.array([x["err"] for x in R]))
        r = {k: np.asarray(v)[None] for k, v in r.items()}; assert all(np.isfinite(r[k]).all() for k in r if k not in ("t", "w", "X", "P")); A = {k: np.concatenate([A[k], v]) if k in A else v for k, v in r.items()}; del c, net, f
        if DEV == "mps": empty()
        np.savez(pn, done=b + 1, **A); say(st, "window", b, round(time.perf_counter() - t0), "s, points", int(np.sum(r["n"])) if "n" in r else "", "error estimate", float(np.sum(r["err"])) if "err" in r else "")
    np.savez(out, cols=COLS[:7], sites=SITE, TOL=TOL, RTOL=RTOL, DL=DL, axs=AXS, **A); pn.unlink(); note(f"{st}.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
def main(st):
    if os.environ.get("LEVEL_CAP"): import signal; signal.alarm(int(os.environ["LEVEL_CAP"]))                # hard stop, seconds: used for the gate only
    load_anchor("A"); note(f"{st} opened")
    if st == "gate":
        X = windows("FIT", 4)[:1]; G = gate(X); bad = [k for k, (v, tol) in G.items() if not v < tol]; times(X)
        for k, (v, tol) in G.items(): say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})")
        say("GATE", "FAIL" if bad else "PASS", bad); assert not bad
        if DEV == "mps": (LD / "gate.pass").write_text(CODE())                    # a CPU run of the gate checks the code and unlocks nothing
        return
    stage(st, lot16())
if __name__ == "__main__": main(sys.argv[1])
