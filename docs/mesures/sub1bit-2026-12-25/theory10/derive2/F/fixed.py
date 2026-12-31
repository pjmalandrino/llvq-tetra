"""The fixed-source model against the real coded network, .5 b/w container, 55 coded groups. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_f.sh):  fixed.py gate   (1 FIT train window outside the lot: prints identities and times, never the loss of a fixed-source variant)
                                               fixed.py run    (after the seal: the 16 train windows of ../N/lot.json, writes fixed.npz)
The top of the file loads no model, so that toy_check.py drives the same functions. ../L/level.py and what it imports are used unchanged."""
import sys, json, hashlib, subprocess, time, os
from pathlib import Path
sys.dont_write_bytecode = True
FD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/F"); LD = FD.parent / "L"; ND = FD.parent / "N"; TH = FD.parents[1]; SOLO = LD / "solo.npz"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
HERE = ("LINES.md", "SPEC.md", "fixed.py", "read_fixed.py", "run_f.sh"); OUTSIDE = (LD / "level.py", LD / "jets.py", LD / "quad.py", LD / "solo.npz", ND / "lot.json", TH / "frozen/frozen.py", TH / "curv/curv.py")
CODE = lambda: "".join(sha(p) for p in (FD / "fixed.py", LD / "level.py", LD / "jets.py", LD / "quad.py", TH / "frozen/frozen.py", TH / "curv/curv.py"))
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (FD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (FD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [FD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == FD else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from SEAL.sha256 or changed")
    if not (FD / "gate.pass").exists() or (FD / "gate.pass").read_text() != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the model. A mode a group: "o" original, "r" coded and live (reads the damaged stream), "f" original plus the fixed source E_k(h*_k)
def source(net, k, Hk): return net.raw(1, k, Hk) - net.raw(0, k, Hk)
def forward(net, H, mode, src, k0=1):
    """h_{k+1} = fix[ h + F_k(h) + s_k ], s_k = 0, E_k(h) or E_k(h*_k). H: the clean stream at the input of every group; src: k -> E_k(H[k]). Written as jets.advance writes it: o + 1 * (coded - o)"""
    h = H[k0]
    for k in range(k0, net.N):
        o = net.raw(0, k, h); m = mode[k]
        if m == "r": o = o + 1. * (net.raw(1, k, h) - o)
        elif m == "f": o = o + 1. * src[k]
        elif m != "o": raise ValueError(m)
        h = net.fix(h + o, k)
    return h
VAR = ("REAL", "FS", "FS_early", "FS_late", "FS_attn", "FS_mlp"); HALF = 28                    # groups 1..27 = blocks 0 to 13, groups 28..55 = blocks 14 to 27; k even = attention
def modes(v, N=56):
    f = {"REAL": lambda k: False, "FS": lambda k: True, "FS_early": lambda k: k < HALF, "FS_late": lambda k: k >= HALF, "FS_attn": lambda k: k % 2 == 0, "FS_mlp": lambda k: k % 2 == 1}[v]; return ["o"] + ["f" if f(k) else "r" for k in range(1, N)]
def only(i, m, N=56, rest="o"): x = [rest] * N; x[0] = "o"; x[i] = m; return x
SOLO_G = (1, 5, 21, 36, 55); CHK = (5, 36); TOL_REAL = 1e-4; TOL_ID = 1e-3                       # nat

# ---- the real model
def load():
    global L, torch, np
    sys.path.insert(0, str(LD)); import level as L; import torch, numpy as np; L.load_anchor("A"); return L       # level.main is never called: nothing is written in ../L
def note(m):
    with open(FD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def metrics(net, c, h):
    """per position, one window: KL(p || q), top-1 agreement, cross-entropy of the next token. Same formula and positions as jets.loss and curv.kl3"""
    f = net.pick(net.head(h)); assert len(f) == 1; lp = c["lp"][0]; lq = (f[0] @ net.E.T).log_softmax(-1)
    return torch.stack([(lp.exp() * (lp - lq)).sum(-1), (lq.argmax(-1) == lp.argmax(-1)).float(), -lq.gather(-1, c["nxt"][0][:, None])[:, 0]]).cpu().double().numpy()
def setup(X):
    c, net = L.batch(X); return c, net, {k: source(net, k, c["H"][k]) for k in range(1, net.N)}
def rel(a, b): return float((a - b).norm() / b.norm())
def gate(X):
    """identities only. A difference between two routes to the same number is printed, never the number"""
    G = {}; c, net, src = setup(X); H = c["H"]; N = net.N; kl = lambda h: metrics(net, c, h)[0].mean(); st = lambda h: net.pick(net.head(h)); say = L.say
    real = forward(net, H, modes("REAL"), src); G["REAL: loss against level.py's own L(1), nat"] = (abs(kl(real) - L.Lt(net, c, 1.)[0]), 1e-6)
    G["REAL: final state against curv.stream, relative"] = (rel(st(real), L.stream(c, {}, [{1: 1.}], "o")[0]), 1e-4)
    G["nothing coded: loss, nat"] = (abs(kl(forward(net, H, ["o"] * N, src))), 1e-6)
    a, b, z = [], [], []
    for i in SOLO_G:
        f = forward(net, H, only(i, "f"), src); r = forward(net, H, only(i, "r"), src); a.append(abs(kl(f) - kl(r))); b.append(rel(st(f), st(r))); z.append(abs(kl(f) - float(L.path_loss(net, L.advance(net, i, H[i], 1.), L.OFF, i + 1)[0])))
    G[f"one group alone, groups {SOLO_G}: fixed source against live, worst loss difference, nat"] = (max(a), 1e-4); G["the same, final state, relative"] = (max(b), 1e-3); G["the same, fixed source against level.py's solo route, nat"] = (max(z), 1e-4)
    g1 = forward(net, H, only(1, "f", rest="r"), src); G["group 1 fixed, 54 live, against REAL (its input is clean), nat"] = (abs(kl(g1) - kl(real)), TOL_ID); del g1, real
    # an independent program for the full fixed-source model: frozen.py, unmodified, constant jumps, with the jumps taken at the clean stream
    P = L.Panel(c, {k: k for k in range(1, N)}, [], "real"); e = {k: P.jump(k, H[k], L.raw(L.org, k, H[k]), 1) for k in range(1, N)}; f2 = P.run([{k: 1. for k in range(1, N)}], "F", e)[0]; fs = forward(net, H, modes("FS"), src)
    G["all 55 fixed: final state against frozen.py, mode F on clean jumps, relative"] = (rel(st(fs), f2), 1e-3); G["the same, loss, nat"] = (abs(kl(fs) - L.kl3(c, f2)[0, 0]), TOL_ID); G["first position untouched after 55 fixed sources"] = (rel(fs[:, 0], c["c0"][N]), 1e-7); del P, e, f2
    G["sources at the first position are erased by the reset, not used: largest effect on the loss, nat"] = (abs(kl(forward(net, H, modes("FS"), {k: net.zero(s) for k, s in src.items()})) - kl(fs)), 1e-6)
    for v in VAR: L.sync(); t = time.perf_counter(); h = forward(net, H, modes(v), src); L.sync(); say("time,", v, f"{time.perf_counter() - t:.3f} s"); del h
    L.sync(); t = time.perf_counter(); setup(X); L.sync(); say("time, clean pass and 55 sources", f"{time.perf_counter() - t:.3f} s"); return G
def gate_window():
    rec = json.loads((L.IT / "lots.json").read_text())["FIT"]; assert rec["split"] == "train" and rec["chunks"][0] not in json.loads((ND / "lot.json").read_text())["chunks"]; return L.windows("FIT", 4)[:1]
def run(X):
    """X: windows x T. The REAL loss is checked against ../L/solo.npz on a window before any fixed source of that window is used"""
    out = FD / "fixed.npz"; assert not out.exists(), f"{out} exists"; so = np.load(SOLO); A = np.zeros((len(X), len(VAR), 3, L.NPOS)); chk = np.zeros((len(X), 2 + len(CHK))); t0 = time.perf_counter(); assert len(X) == len(so["L1"])
    for w in range(len(X)):
        c, net, src = setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]
        for j, v in enumerate(VAR):
            A[w, j] = metrics(net, c, forward(net, H, modes(v), src))
            if j == 0:
                chk[w, 0] = A[w, 0, 0].mean() - so["L1"][w]
                if not abs(chk[w, 0]) < TOL_REAL: raise SystemExit(f"window {w}: REAL is {chk[w, 0]:+.2e} nat off L/solo.npz. Nothing is written")
        chk[w, 1] = metrics(net, c, forward(net, H, only(1, "f", rest="r"), src))[0].mean() - A[w, 0, 0].mean()
        for j, i in enumerate(CHK): chk[w, 2 + j] = metrics(net, c, forward(net, H, only(i, "f"), src))[0].mean() - so["Ls"][w, i]
        assert np.isfinite(A[w]).all(); L.say("window", w, f"{time.perf_counter() - t0:.0f} s, largest identity gap {np.abs(chk[w]).max():.1e} nat"); del c, net, src
        if L.DEV == "mps": L.empty()
    np.savez(out, var=VAR, kl=A[:, :, 0], top1=A[:, :, 1], ce=A[:, :, 2], chk=chk, chk_names=["REAL - solo.npz L1", "group 1 fixed, rest live - REAL"] + [f"group {i} alone, fixed - solo.npz Ls" for i in CHK], solo_sha=sha(SOLO)); note(f"fixed.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def main(st):
    if st not in ("gate", "run"): raise SystemExit(__doc__)
    if st == "run": check_seal()
    if os.environ.get("FIXED_CAP"): import signal; signal.alarm(int(os.environ["FIXED_CAP"]))
    load(); note(f"{st} opened on {L.DEV}")
    if st == "run": return run(L.lot16())
    G = gate(gate_window()); bad = [k for k, (v, tol) in G.items() if not v < tol]
    for k, (v, tol) in G.items(): L.say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})")
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (FD / "gate.pass").write_text(CODE())                                    # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
