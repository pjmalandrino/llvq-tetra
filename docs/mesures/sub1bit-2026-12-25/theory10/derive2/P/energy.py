"""Energies of the linearised 'up' part, in the downstream metric (M1/POLAR.md). Imports swap.py (sealed, unchanged): same 8 panels, 32 bare pairs, 4 nodes, windows of N/lot.json, same ETA.
usage: energy.py gate | one      (needs ENERGY-LINES.md and ENERGY-SEAL.sha256)
At a node of the REAL gated model, pair (j upstream, k downstream):
  x  = T_{j+1->k} P0 E_j(h_j)   the d of swap.py: j's full error at the node, WITHOUT its gate g_j, carried to the input of k by the live node transports (groups between: gated ones at their node gate, context coded, restored ones original); 0 at position 0
  F  = J_F_k x, Er = J_E_k x    responses at the coded node state h_k of the ORIGINAL group and of its error (coded - original), central difference, step ETA; Ax = F A_k (swap 1's response)
  M  = R' G R / 256             R: output of k -> scored final states, node transports of k+1.., position 0 reset; G = cov_q of the logits, centred under q at the node
  linearised UP = g_j < x + F, Er >_M = g_j (XE + FE): k's own error is out of the first slot. To be compared with E_up of swap.py, which already holds g_j through its cotangent.
Each of x, F, Er, Ax goes through R by a central difference: +- STEP of the stream's norm (position 0 apart), then rescaled. No backward pass in stage 'one'; no forward-mode JVP.
Saved a pair, node and window, mean over the 256 positions, g_j NOT included (saved beside): the 10 products of the 4 vectors."""
import sys
sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from pcommon import *
EHERE = ("ENERGY-LINES.md", "energy.py", "read_energy.py", "pcommon.py", "swap.py", "read_p.py", "run_p.sh")
def check_energy_seal(top=PD):
    """refuses without ENERGY-LINES.md and ENERGY-SEAL.sha256, or if any listed file changed"""
    for f in ("ENERGY-LINES.md", "ENERGY-SEAL.sha256"):
        if not (top / f).exists(): raise SystemExit(f"NOT SEALED: {top / f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (top / "ENERGY-SEAL.sha256").read_text().splitlines()) if len(p) == 2 and len(p[0]) == 64}
    for f in [top / n for n in EHERE] + list(OUTSIDE):
        k = f.name if f.parent == top else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from ENERGY-SEAL.sha256 or changed")
if __name__ == "__main__": check_energy_seal()
import swap; from swap import *
OUT = PD; STEP = .01; LADDER = (.04, .02, .01, .005, .0025); IJ = [(i, j) for i in range(4) for j in range(i, 4)]
ECOL = ["XX", "XF", "XE", "AXE", "FF", "FE", "AFE", "EE", "AEE", "AA"]                                     # order of IJ; AXE = <x, Ax>, AFE = <F, Ax>, AEE = <Er, Ax>
def pairs_of(q): return [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS]
def legs(nd, j, ks, eta):
    """k -> (x, J_F x, J_E x). Node.responses with x returned too"""
    e = raw(cod, j, nd.h[j]) - raw(org, j, nd.h[j]); c0 = nd.c["c0"][j + 1].repeat(2, 1); h = fix0(nd.h[j + 1].repeat(2, 1, 1) + torch.cat([eta * e, -eta * e]), c0); out = {}; B = nd.P.B; dv = lambda t: (t[:B] - t[B:]) / (2 * eta)
    for k in range(j + 1, max(ks) + 1):
        if k in ks: o = raw(org, k, h); out[k] = (dv(h), dv(o), dv(raw(cod, k, h) - o))
        if k < max(ks): h = nd.step(k, h, 2)
    return out
def push(nd, k, t, step):
    """R t: B x NPOS x D"""
    B = nd.P.B; m = step * nd.h[k + 1][:, 1:].norm() / t[:, 1:].norm(); h = fix0(nd.h[k + 1].repeat(2, 1, 1) + torch.cat([m * t, -m * t]), nd.c["c0"][k + 1].repeat(2, 1))
    for i in range(k + 1, N): h = nd.step(i, h, 2)
    z = org.norm(h)[:, ix]; return (z[:B] - z[B:]) / (2 * m)
def gram(nd, V):
    """B x 10: cov_q of the logit moves, mean over positions. 64 positions at a time"""
    out = np.zeros((nd.P.B, len(IJ)))
    for w in range(nd.P.B):
        for a in range(0, NPOS, 64):
            q = (nd.f[w, a:a + 64] @ E.T).softmax(-1); Z = torch.stack([v[w, a:a + 64] @ E.T for v in V], 1); Z = (Z - (q[:, None] * Z).sum(-1, keepdim=True)) * q[:, None].sqrt(); g = (Z @ Z.transpose(1, 2)).cpu().double().sum(0).numpy(); out[w] += [g[i, j] for i, j in IJ]
    return out / NPOS
def energies(nd, A, eta=ETA, step=STEP):
    """4 pairs x B x 10, and g_j a pair"""
    prs = pairs_of(nd.q); src = {}; [src.setdefault(j, set()).add(k) for j, k in prs]; L = {(j, k): v for j, ks in src.items() for k, v in legs(nd, j, ks, eta).items()}
    return np.stack([gram(nd, [push(nd, k, t, step) for t in (*L[j, k], L[j, k][1] @ A[k - 1])]) for j, k in prs]), np.array([nd.g[j] for j, _ in prs])
def by_backward(nd, eta=ETA):
    """4 pairs x B x 2 (XE, FE) by the adjoint: G R Er sent back to the output of k, then met with x and F there. The gate's second road; the push of x and F is not used"""
    prs = pairs_of(nd.q); Y = np.zeros((4, nd.P.B, 2))
    for p, (j, k) in enumerate(prs):
        x, f, e = legs(nd, j, {k}, eta)[k]; z = push(nd, k, e, STEP); C = torch.zeros_like(z)
        for w in range(nd.P.B): q = (nd.f[w] @ E.T).softmax(-1); y = z[w] @ E.T; C[w] = (q * (y - (q * y).sum(-1, keepdim=True))) @ E / NPOS
        v = nd.h[N].detach().clone().requires_grad_(True)
        with torch.enable_grad(): o = org.norm(v)[:, ix]
        C = torch.autograd.grad(o, v, C)[0]
        for i in range(N - 1, k, -1):
            v = nd.h[i].detach().clone().requires_grad_(True)
            with torch.enable_grad(): o = nd.step(i, v, 1)
            C = torch.autograd.grad(o, v, C)[0]
        C[:, 0] = 0; Y[p] = torch.stack([(C * t).sum(-1).cpu().double().sum(1) for t in (x, f)], -1).numpy()
    return Y
def gap(a, b): return float(np.abs(a - b).max() / np.sqrt((b ** 2).mean()))
def gate(c, id_, A, s):
    """one panel, one node. A gap is the largest over pairs and windows, over that column's rms"""
    p = PP[id_]; q, T_ = p["q"], ctx(p); u, v = NODES[1]; nd = Node(c, q, T_, u, v); G = {}; t0 = time.perf_counter(); Y = {st: energies(nd, A, step=st)[0] for st in LADDER}; say(id_, "one node, seconds a step of the ladder", round((time.perf_counter() - t0) / len(LADDER), 1)); Y0 = Y[STEP]; g = np.array([nd.g[j] for j, _ in pairs_of(q)]); worst = lambda Z: max(gap(Z[..., i], Y0[..., i]) for i in range(10))
    for st in LADDER: say("  push step", st, "against", STEP, {n: f"{gap(Y[st][..., i], Y0[..., i]):.3f}" for i, n in enumerate(ECOL)})
    G["push step halved"] = worst(Y[STEP / 2]); G["push step doubled"] = worst(Y[2 * STEP]); G["ETA halved"] = worst(energies(nd, A, ETA / 2)[0])
    (j, k) = pairs_of(q)[0]; a = legs(nd, j, {k}, ETA)[k]; b = nd.responses(j, {k}, ETA)[k]; G["J_F x and J_E x against swap.py's responses"] = max(float((a[1] - b[1]).norm() / b[1].norm()), float((a[2] - b[0]).norm() / b[0].norm()))
    Bk = by_backward(nd); G["XE and FE by the backward road"] = max(gap(Y0[..., ECOL.index(n)], Bk[..., i]) for i, n in enumerate(("XE", "FE")))
    up = g[:, None] * (Y0[..., ECOL.index("XE")] + Y0[..., ECOL.index("FE")]); Yp = pair_rows(nd, operators(q.values(), A, s), ETA)[0][..., COL.index("E_up")]; say("REPORTED, not a gate: linearised UP against E_up, a pair, mean of windows (1e-6)", (1e6 * up.mean(1)).round(2).tolist(), (1e6 * Yp.mean(1)).round(2).tolist(), f"rms gap {np.sqrt(((up - Yp) ** 2).mean() / (Yp ** 2).mean()):.3f}, same sign {float((up * Yp > 0).mean()):.2f} of pair-windows")
    for n, x in G.items(): say("gate", n, f"{x:.4f}")
    return G
def main(st):
    assert st in ("gate", "one"); load_anchor("A"); mp = torch.load(IT / "maps-A.pt"); A, s = mp["A"].to(DEV), mp["s"]
    if st == "one": assert not (OUT / "energy.npz").exists() and (OUT / "energy.pass").read_text() == sha(PD / "energy.py")
    clock(f"energy {st} opened")
    if st == "gate": G = gate(clean_pass(windows("FIT", 4)), "q17s", A, s); bad = [k for k, x in G.items() if not x <= .10]; say("GATE", "FAIL" if bad else "PASS", bad); assert not bad; (OUT / "energy.pass").write_text(sha(PD / "energy.py")); return
    stage(torch.from_numpy(read_lot(sb.grid(ids("train"), 2048), ND / "lot.json", NW)).to(DEV), A, s)
def stage(X, A, s):
    W = len(X); Q = swap.Q8; Y = np.full((len(Q), 4, 4, W, len(ECOL)), np.nan); g = np.full((len(Q), 4, 4), np.nan); i0 = 0; pn = OUT / "energy.partial.npz"; t0 = time.perf_counter()
    if pn.exists(): z = np.load(pn); i0, Y, g = int(z["done"]), z["Y"], z["g"]; say("resumed at window", i0)
    for i in range(i0, W, BS):
        c = clean_pass(X[i:i + BS])
        for pi, id_ in enumerate(Q):
            p = PP[id_]
            for ni, (u, v) in enumerate(NODES): nd = Node(c, p["q"], ctx(p), u, v); Y[pi, ni, :, i:i + BS], g[pi, ni] = energies(nd, A); del nd
            say("energy", id_, "windows", i + BS, round(time.perf_counter() - t0), "s"); assert np.isfinite(Y[pi, :, :, i:i + BS]).all()
        del c; empty(); np.savez(pn, done=i + BS, Y=Y, g=g)
    np.savez(OUT / "energy.npz", ids=Q, cols=ECOL, sign=SG, Y=Y, g=g, pairs=np.array([pairs_of(PP[i]["q"]) for i in Q]), s=np.array([[float(s[k - 1]) for _, k in pairs_of(PP[i]["q"])] for i in Q]), eta=ETA, step=STEP); pn.unlink(); clock(f"energy.npz written {sha(OUT / 'energy.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE")
if __name__ == "__main__": main(sys.argv[1])
