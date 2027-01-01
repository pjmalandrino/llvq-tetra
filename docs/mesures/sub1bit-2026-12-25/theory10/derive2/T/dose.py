"""Does the effect of the original network's response to damage change sign with the size of the damage? .5 b/w container, 55 coded groups. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_t.sh):  dose.py gate   (1 train window outside the lot, that of ../G: identity gaps and times, never a loss or a hidden error of a new network)
                                               dose.py run    (after the seal: the 16 train windows of ../N/lot.json, writes dose.npz)
The top of the file loads no model. ../G/gain.py, ../F/fixed.py and what they import are used unchanged; the forward of the family is written here, not imported, so that the gate compares two programs."""
import sys, json, subprocess, time
from pathlib import Path
sys.dont_write_bytecode = True
TD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/T"); D2 = TD.parent; GD, FD, LD, ND, TH = D2 / "G", D2 / "F", D2 / "L", D2 / "N", D2.parent; FNPZ = FD / "fixed.npz"
sys.path[:0] = [str(GD), str(FD), str(LD)]
import numpy as np, torch, fixed, gain; from fixed import modes, sha, rel
HERE = ("LINES.md", "SPEC.md", "dose.py", "read_dose.py", "run_t.sh"); PROG = (GD / "gain.py", GD / "fit_lot.json", FD / "fixed.py", LD / "level.py", LD / "jets.py", LD / "quad.py", TH / "frozen/frozen.py", TH / "curv/curv.py"); OUTSIDE = PROG + (FNPZ, ND / "lot.json")
CODE = lambda: "".join(sha(p) for p in (TD / "dose.py",) + PROG)
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (TD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (TD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [TD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == TD else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from SEAL.sha256 or changed")
    if not (TD / "gate.pass").exists() or json.loads((TD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the family. h_{k+1} = fix[ h + F_k(h) + t E_k(h*_k) + a (F_k(h) - F_k(h*_k)) ]
DOSES = (.03, .1, .3, 1.); GAINS = (-1., -.75, -.5, -.25, 0., .25); FAM = [(t, a) for t in DOSES for a in GAINS]; NETS = ["REAL"] + [f"t{t:g}_a{a:g}" for t, a in FAM]; FS = NETS.index("t1_a0"); TOL = 1e-5
TAPS = (14, 28, 42); TAPN = ("after block 6", "after block 13", "after block 20", "last state")      # blocks counted from 0; the input of group 2 (b + 1) is the stream after block b
def forward(net, H, src, oH, t, a, taps=TAPS):
    """H: clean stream at the input of every group; src: k -> E_k(H[k]); oH: k -> F_k(H[k]). -> the stream at the input of the groups in taps, then the last state (input of the final norm)"""
    h = H[1]; out = []
    for k in range(1, net.N):
        if k in taps: out.append(h)
        o = net.raw(0, k, h); h = net.fix(h + ((o + t * src[k]) + a * (o - oH[k])), k)
    return out + [h]
def real(net, H, taps=TAPS):
    h = H[1]; out = []
    for k in range(1, net.N):
        if k in taps: out.append(h)
        o = net.raw(0, k, h); h = net.fix(h + (o + 1. * (net.raw(1, k, h) - o)), k)
    return out + [h]
def running(net, src, taps=TAPS):
    """the running sum of the clean-stream errors (first position 0) at the same places as forward's output. float64 on the CPU"""
    s = 0.; out = []
    for k in range(1, net.N):
        if k in taps: out.append(s)
        s = s + net.zero(src[k]).detach().cpu().double()
    return out + [s]
def cpu(x): return x.detach().cpu().double()
def ident(net, H, S, hs, t, taps=TAPS):
    """a = -1: |stream - (h* + t S)| / |h* + t S| at every tap, first position left out (its large norm would hide a gap)"""
    return [rel(cpu(h)[:, 1:], (cpu(H[k]) + t * s)[:, 1:]) for h, s, k in zip(hs, S, taps + (net.N,))]
def herr(H, hs, N, taps=TAPS):
    """|h - h*| / |h*| at every position but the first, one window. taps x positions"""
    return np.stack([cpu((h - H[k]).norm(dim=-1) / H[k].norm(dim=-1))[0, 1:].numpy() for h, k in zip(hs, taps + (N,))])

# ---- the real model
def load():
    global L; L = gain.load(); return L                                          # gain.main, fixed.main, level.main are never called: nothing is written outside T/
def note(m):
    with open(TD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def gate(X):
    """identities only. A difference between two routes to the same number is printed, never the number. Of a new network: finite or not"""
    G = {}; t0 = time.perf_counter(); c, net, src, oH = gain.setup(X); H = c["H"]; N = net.N; say = L.say; m = lambda h: fixed.metrics(net, c, h)[0].mean(); S = running(net, src)
    a, b = real(net, H)[-1], gain.collect(net, H, src, oH)[0]; G["REAL against G/gain.py, loss, nat"] = (abs(m(a) - m(b)), 1e-6); G["REAL against G/gain.py, last state, relative"] = (rel(a, b), 1e-6)
    b = fixed.forward(net, H, modes("REAL"), src); G["REAL against F/fixed.py, loss, nat"] = (abs(m(a) - m(b)), 1e-6)
    a, b = forward(net, H, src, oH, 1., 0.)[-1], gain.forward(net, H, src, gain.no_term); G["t = 1, a = 0 against FS of G/gain.py, loss, nat"] = (abs(m(a) - m(b)), 1e-6); G["t = 1, a = 0 against FS of G/gain.py, last state, relative"] = (rel(a, b), 1e-6)
    b = fixed.forward(net, H, modes("FS"), src); G["t = 1, a = 0 against FS of F/fixed.py, loss, nat"] = (abs(m(a) - m(b)), 1e-6)
    for t, g in ((.3, -.5), (1., .25)):
        a, b = forward(net, H, src, oH, t, g)[-1], gain.forward(net, H, {k: t * s for k, s in src.items()}, gain.gain_rule(H, oH, np.full(N, g))); G[f"t = {t:g}, a = {g:g} against G/gain.py with scaled sources and a common gain, last state, relative"] = (rel(a, b), 1e-6)
    for t in DOSES: G[f"a = -1, t = {t:g}: stream against h* + t x running sum, worst of the four places, relative"] = (max(ident(net, H, S, forward(net, H, src, oH, t, -1.), t)), TOL)
    z = [forward(net, H, src, oH, 0., g) for g in GAINS]; G["t = 0: loss, worst of the six a, nat"] = (max(abs(m(x[-1])) for x in z), 1e-6); G["t = 0: relative hidden error, worst position, place and a"] = (max(float(herr(H, x, N).max()) for x in z), 1e-6); del z
    G["hidden error of a planted stream 1.1 h*, worst distance to .1"] = (float(np.abs(herr(H, [1.1 * H[k] for k in TAPS + (N,)], N) - .1).max()), 1e-6)
    G["the places are those of the clean stream: t = 0 stream against H, relative"] = (max(rel(x, H[k]) for x, k in zip(forward(net, H, src, oH, 0., 0.), TAPS + (N,))), 1e-6); say("identities", f"{time.perf_counter() - t0:.0f} s")
    L.sync(); t1 = time.perf_counter(); fin = {}
    for t, g in FAM: hs = forward(net, H, src, oH, t, g); fin[f"t{t:g}_a{g:g}"] = bool(torch.isfinite(gain.logq(net, hs[-1])).all() and all(torch.isfinite(h).all() for h in hs))
    L.sync(); say("time, the 24 networks", f"{time.perf_counter() - t1:.2f} s"); say("not finite on the gate window (recorded, not a failure):", [k for k, v in fin.items() if not v] or "none")
    t1 = time.perf_counter(); gain.setup(X); L.sync(); say("time, clean pass and 55 sources", f"{time.perf_counter() - t1:.2f} s"); say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G, fin
def run(X):
    out = TD / "dose.npz"; assert not out.exists(), f"{out} exists"; F = np.load(FNPZ); fv = [str(v) for v in F["var"]]; W = len(X); assert W == len(F["kl"])
    R = np.full((W, len(NETS), 3, L.NPOS), np.nan); U = np.full((W, len(NETS), len(TAPN), L.T - 1), np.nan, np.float32); chk = np.zeros((W, 2)); idn = np.zeros((W, len(DOSES))); t0 = time.perf_counter()
    for w in range(W):
        c, net, src, oH = gain.setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]; S = running(net, src)
        for j in [0, FS] + [j for j in range(1, len(NETS)) if j != FS]:            # the two references first
            t, a = FAM[j - 1] if j else (1., None); hs = forward(net, H, src, oH, t, a) if j else real(net, H); R[w, j] = fixed.metrics(net, c, hs[-1]); U[w, j] = herr(H, hs, net.N)
            if j in (0, FS):
                i = int(j > 0); chk[w, i] = np.abs(R[w, j, 0].mean() - F["kl"][w, fv.index(("REAL", "FS")[i])].mean())
                if not chk[w, i] < TOL: raise SystemExit(f"window {w}: {NETS[j]} is {chk[w, i]:.2e} nat off F/fixed.npz. Nothing is written")
            if a == -1.: idn[w, DOSES.index(t)] = ident(net, H, S, hs, t)[-1]
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, REAL and FS within {chk[w].max():.1e} nat, a = -1 identity within {idn[w].max():.1e}, networks not finite {int((~np.isfinite(R[w, :, 0]).all(-1)).sum())}"); del c, net, src, oH, H, S, hs
        if L.DEV == "mps": L.empty()
    np.savez(out, nets=NETS, doses=DOSES, gains=GAINS, taps=TAPN, kl=R[:, :, 0], top1=R[:, :, 1], ce=R[:, :, 2], herr=U, chk=chk, chk_names=["REAL - F/fixed.npz", "FS - F/fixed.npz"], ident=idn, fixed_sha=sha(FNPZ), lot_sha=sha(ND / "lot.json"), code=CODE()); note(f"dose.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def main(st):
    if st not in ("gate", "run"): raise SystemExit(__doc__)
    if st == "run": check_seal()
    load(); note(f"{st} opened on {L.DEV}")
    if st == "run": return run(L.lot16())
    G, fin = gate(gain.gate_window()); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()]
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (TD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines, finite=fin), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
