"""Does the original network's amplification of an injected error depend on the SHAPE of that error? .5 b/w container, 55 coded groups. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_u.sh):  shape.py gate   (the gate window of ../G and the next one of the same lot, both outside ../N/lot.json: identity gaps and times, never a loss, a hidden error or a cosine of a new network)
                                               shape.py run    (after the seal: the 16 train windows of ../N/lot.json, writes shape.npz)
The top of the file loads no model. ../T/dose.py, ../G/gain.py, ../F/fixed.py and what they import are used unchanged; nothing is written in their folders."""
import sys, json, subprocess, time
from pathlib import Path
sys.dont_write_bytecode = True
UD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/U"); D2 = UD.parent; TD, GD, FD, LD, ND, TH = D2 / "T", D2 / "G", D2 / "F", D2 / "L", D2 / "N", D2.parent; DNPZ = TD / "dose.npz"
sys.path[:0] = [str(TD), str(GD), str(FD), str(LD)]
import numpy as np, torch, dose, fixed, gain; from fixed import sha, rel; from dose import TAPS, TAPN, herr, running, ident, cpu
HERE = ("LINES.md", "SPEC.md", "shape.py", "read_shape.py", "run_u.sh", "gate.pass")
PROG = (TD / "dose.py", GD / "gain.py", GD / "fit_lot.json", FD / "fixed.py", LD / "level.py", LD / "jets.py", LD / "quad.py", TH / "frozen/frozen.py", TH / "curv/curv.py"); OUTSIDE = PROG + (DNPZ, ND / "lot.json")
CODE = lambda: "".join(sha(p) for p in (UD / "shape.py",) + PROG)
def check_seal():
    for f in ("LINES.md", "SEAL.sha256", "gate.pass"):
        if not (UD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (UD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [UD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == UD else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from SEAL.sha256 or changed")
    if json.loads((UD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the five sources, every one at the norm of the coder's error, group by group and position by position
SRC = ("COD", "ISO", "PERM", "NAT", "OUT"); DOSES = (.03, .3, 1.); GAINS = (-1., 0.); SEED = 20261231; TOL = 1e-5; TINY = 1e-4
NETS = [(s, t, a) for s in SRC for t in DOSES for a in GAINS]; IX = lambda s, t, a: (SRC.index(s), DOSES.index(t), GAINS.index(a)); LAB = lambda s, t, a: f"{s}_t{t:g}_a{a:g}"
def iso(x, k, w): return torch.randn(x.shape, generator=torch.Generator().manual_seed(SEED + 1000 * w + k), dtype=x.dtype).to(x.device)      # the draw of ../H/derived.py
def sources(net, H, src, oH, H2, src2, w):
    """H, src, oH: clean streams, coder's errors, clean outputs of this window. H2, src2: clean streams and coder's errors of the partner window. -> kind -> k -> source; number of positions where the partner gives no direction (same prefix) and the ISO draw is used instead, PERM and NAT.
    COD is src itself. The others are 0 at the first position, where the reset erases every source anyway"""
    S = {s: {} for s in SRC}; lost = torch.zeros(2, dtype=torch.long); S["COD"] = src
    for k in range(1, net.N):
        n = src[k].norm(dim=-1, keepdim=True); g = iso(H[k], k, w); to = lambda u: net.zero(u * (n / u.norm(dim=-1, keepdim=True)))
        S["ISO"][k] = to(g); S["OUT"][k] = to(-oH[k])
        for i, (s, u, r) in enumerate((("PERM", src2[k], n), ("NAT", H2[k] - H[k], H[k].norm(dim=-1, keepdim=True)))):
            bad = u.norm(dim=-1, keepdim=True) < TINY * r; lost[i] += int(bad[:, 1:].sum()); S[s][k] = to(torch.where(bad, g, u))
    return S, lost.numpy()
def norm_gap(src, s):
    """worst group and position of | |s| / |E| - 1 |, float64, first position left out"""
    return max(float((cpu(s[k])[:, 1:].norm(dim=-1) / cpu(src[k])[:, 1:].norm(dim=-1) - 1).abs().max()) for k in src)
def cos(a, b): return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
def med(x): return np.median(cpu(x).numpy()[..., 1:], -1)                        # over positions, first one left out
def forward(net, H, s, oH, t, a, rec=False):
    """h_{k+1} = fix[ h + F_k(h) + t s_k + a (F_k(h) - F_k(h*_k)) ]. -> the stream at the places TAPS, then the last state; and, if rec, N x 2 medians over positions, with d = h - h*_k the error the group reads and r = F_k(h) - F_k(h*_k): cos(d, r), |d + r| / |d|. Groups 0 and 1 (d = 0) are nan"""
    h = H[1]; out = []; R = np.full((net.N, 2), np.nan); C = []
    for k in range(1, net.N):
        if k in TAPS: out.append(h)
        o = net.raw(0, k, h); r = o - oH[k]
        if rec and k > 1: d = h - H[k]; C.append(torch.stack([cos(d, r)[0], (d + r).norm(dim=-1)[0] / d.norm(dim=-1)[0]]))
        h = net.fix(h + ((o + t * s[k]) + a * r), k)
    if rec: R[2:] = med(torch.stack(C))
    return out + [h], R
def looks(net, H, src, oH, s):
    """what a kind of source looks like: N x 3 medians over positions of its cosine with the clean stream it is added to, with the group's own clean output, with the coder's error"""
    R = np.full((net.N, 3), np.nan); R[1:] = med(torch.stack([torch.stack([cos(s[k], x[k])[0] for x in (H, oH, src)]) for k in range(1, net.N)])); return R
def coherence(s, total):
    """|sum of the 55 sources| / sqrt(sum of their squared norms), median over positions. 1 for directions with no relation from group to group. total: the last entry of dose.running"""
    q = sum(cpu(s[k])[0, 1:].pow(2).sum(-1) for k in s); return float((total[0, 1:].norm(dim=-1) / q.sqrt()).median())

# ---- the real model
def load():
    global L; L = dose.load(); return L                                         # only the loader: no stage of dose, gain, fixed or level is called
def note(m):
    with open(UD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def gate(X, X2):
    """identities only. Of a new network: finite or not"""
    G = {}; t0 = time.perf_counter(); c, net, src, oH = gain.setup(X); H = c["H"]; N = net.N; c2, _, src2, _ = gain.setup(X2); H2 = c2["H"]; say = L.say; m = lambda h: fixed.metrics(net, c, h)[0]
    L.sync(); t1 = time.perf_counter(); S, lost = sources(net, H, src, oH, H2, src2, 0); L.sync(); say("time, five sources", f"{time.perf_counter() - t1:.2f} s"); say("positions without a partner direction, PERM and NAT", lost.tolist(), "of", 55 * (L.T - 1))
    for t in DOSES:
        for a in GAINS: x, y = forward(net, H, S["COD"], oH, t, a, a == 0.)[0], dose.forward(net, H, src, oH, t, a); G[f"COD, t = {t:g}, a = {a:g} against T/dose.py: loss, worst position, nat"] = (float(np.abs(m(x[-1]) - m(y[-1])).max()), 1e-6); G[f"COD, t = {t:g}, a = {a:g} against T/dose.py: stream, worst of the four places, relative"] = (max(rel(p, q) for p, q in zip(x, y)), 1e-6)
    for s in SRC: G[f"{s}: norm against the coder's error, worst group and position, relative"] = (norm_gap(src, S[s]), TOL)
    own = {"ISO": lambda k: iso(H[k], k, 0), "PERM": lambda k: src2[k], "NAT": lambda k: H2[k] - H[k], "OUT": lambda k: -oH[k]}
    for s, f in own.items(): e = torch.stack([(1 - cos(cpu(S[s][k]), cpu(f(k))))[0, 1:] for k in range(1, N)]); G[f"{s}: 1 - cosine with its defining direction, worst position outside the replaced ones"] = (float(np.sort(e.flatten().numpy())[: e.numel() - int(lost[1 if s == 'NAT' else 0] if s in ('PERM', 'NAT') else 0)][-1]), TOL)
    G["ISO: two groups do not share a draw (0 = yes)"] = (float(rel(iso(H[2], 2, 0), iso(H[3], 3, 0)) < 1), .5)
    for s in SRC: Z = running(net, S[s]); G[f"{s}: a = -1, stream against h* + t x running sum, worst of three doses and four places, relative"] = (max(max(ident(net, H, Z, forward(net, H, S[s], oH, t, -1.)[0], t)) for t in DOSES), TOL)
    say("identities", f"{time.perf_counter() - t0:.0f} s"); L.sync(); t1 = time.perf_counter(); fin = {}
    for s, t, a in NETS: hs, R = forward(net, H, S[s], oH, t, a, a == 0.); fin[LAB(s, t, a)] = bool(torch.isfinite(gain.logq(net, hs[-1])).all() and all(torch.isfinite(h).all() for h in hs) and (a or np.isfinite(R[2:]).all()))
    L.sync(); say("time, the 30 networks", f"{time.perf_counter() - t1:.2f} s"); say("not finite on the gate window (recorded, not a failure):", [k for k, v in fin.items() if not v] or "none"); G["looks and coherence of the five sources are finite (0 = yes)"] = (float(not all(np.isfinite(looks(net, H, src, oH, S[s])[1:]).all() and np.isfinite(coherence(S[s], running(net, S[s])[-1])) for s in SRC)), .5)
    say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G, fin
def run(X):
    out = UD / "shape.npz"; assert not out.exists(), f"{out} exists"; W = len(X); Z = np.load(DNPZ); assert W == len(Z["kl"]) and str(Z["lot_sha"]) == sha(ND / "lot.json"), "T/dose.npz was measured on other windows"; ref = {(t, a): [str(v) for v in Z["nets"]].index(f"t{t:g}_a{a:g}") for t in DOSES for a in GAINS}
    sh = (W, len(SRC), len(DOSES), len(GAINS)); R = np.full(sh + (3, L.NPOS), np.nan); U = np.full(sh + (len(TAPN), L.T - 1), np.nan, np.float32); P = np.full(sh[:3] + (56, 2), np.nan); K = np.full((W, len(SRC), 56, 3), np.nan); co = np.zeros((W, len(SRC))); nrm = np.zeros((W, len(SRC))); idn = np.zeros(sh[:3]); chk = np.zeros((W,) + sh[2:] + (2,)); lost = np.zeros((W, 2), int); t0 = time.perf_counter()
    get = lambda w: gain.setup(torch.from_numpy(X[w % W:w % W + 1]).to(L.DEV)); cur = get(0)
    for w in range(W):
        nxt = get(w + 1); c, net, src, oH = cur; H = c["H"]; S, lost[w] = sources(net, H, src, oH, nxt[0]["H"], nxt[2], w)
        for i, s in enumerate(SRC):                                                # COD first: it is checked before any new network runs
            r = running(net, S[s]); nrm[w, i] = norm_gap(src, S[s]); K[w, i] = looks(net, H, src, oH, S[s]); co[w, i] = coherence(S[s], r[-1])
            for j, t in enumerate(DOSES):
                for g, a in enumerate(GAINS):
                    hs, q = forward(net, H, S[s], oH, t, a, a == 0.); R[w, i, j, g] = fixed.metrics(net, c, hs[-1]); U[w, i, j, g] = herr(H, hs, net.N)
                    if a == 0.: P[w, i, j] = q
                    else: idn[w, i, j] = max(ident(net, H, r, hs, t))
                    if i == 0:
                        z = ref[t, a]; chk[w, j, g] = abs(R[w, i, j, g, 0].mean() - Z["kl"][w, z].mean()), np.abs(np.median(U[w, i, j, g], -1) / np.median(Z["herr"][w, z], -1) - 1).max()
                        if not chk[w, j, g, 0] < TOL: raise SystemExit(f"window {w}: {LAB(s, t, a)} is {chk[w, j, g, 0]:.2e} nat off T/dose.npz. Nothing is written")
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, COD within {chk[w, ..., 0].max():.1e} nat of T, norms within {nrm[w].max():.1e}, a = -1 identity within {np.nanmax(idn[w]):.1e}, networks not finite {int((~np.isfinite(R[w, ..., 0, :]).all(-1)).sum())}, positions without a partner direction {lost[w].tolist()}"); cur = nxt; del c, net, src, oH, H, S, hs, r, nxt
        if L.DEV == "mps": L.empty()
    np.savez(out, src=SRC, doses=DOSES, gains=GAINS, taps=TAPN, kl=R[..., 0, :], top1=R[..., 1, :], ce=R[..., 2, :], herr=U, resp=P, resp_names=["cos(d, response)", "|d + response| / |d|"], looks=K, looks_names=["cos with the clean stream", "cos with the clean output", "cos with the coder's error"], coherence=co, norm=nrm, ident=idn, chk=chk, chk_names=["loss - T/dose.npz, nat", "hidden error against T/dose.npz, relative"], replaced=lost, seed=SEED, dose_sha=sha(DNPZ), lot_sha=sha(ND / "lot.json"), code=CODE()); note(f"shape.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def gate_windows():
    """the gate window of ../G, and the next one of the same lot as its partner (the pair of ../H)"""
    bad = set(json.loads((ND / "lot.json").read_text())["chunks"]) | set(json.loads((GD / "fit_lot.json").read_text())["chunks"]); rec = json.loads((L.IT / "lots.json").read_text())["FIT"]; assert rec["split"] == "train" and not set(rec["chunks"][:2]) & bad; x = L.windows("FIT", 4); assert torch.equal(x[:1], gain.gate_window()); return x[:1], x[1:2]
def main(st):
    if st not in ("gate", "run"): raise SystemExit(__doc__)
    if st == "run": check_seal()
    load(); note(f"{st} opened on {L.DEV}")
    if st == "run": return run(L.lot16())
    G, fin = gate(*gate_windows()); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()]
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (UD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines, finite=fin), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
