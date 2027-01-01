"""Gaussian rate-distortion references for one MLP group, against the coder's actual distortion. CPU, 2 threads.
bounds.py <block> [<block> ...]     needs work/mlp<L>.npz (ana_mlp.py)

Unit everywhere: distortion at the group output, relative to P = tr(D C D^T), C = E s^2 a a^T (the map's E).
Metrics: down exact, tr(dD C dD^T). gate, up linearised (K-FAC): tr(dW^T G dW H), G = (D^T D) o E[b b^T], b the local
slope of the hidden unit times s, H = E x x^T.

Parts:
 A. format-free surrogate at 1.0 b/w over the whole group (gate, up, down, every neuron), reverse water-filling with one
    water level, two Gaussian models of each whitened matrix W' = G^1/2 W A^1/2: rows iid, columns iid.
 B. coding stage of the current container (energy subset, k = 1,488, 2 bits an entry): the Tetra48 coder's distortion
    on gate_I, up_I (under H, as the container codes them) and down_I (under C_II), read in the coder's metric and in
    the true one, against (i) Shannon at 2 bits on an iid source, (ii) water-filling with per-row variances (iso), (iii)
    rows iid with their covariance known (aniso), at the same bits.
 C. the ideal deletion-plus-coding curve: E_del(k) (OBS, exact) + E_code(k) with the coder's measured noise rescaled
    to an ideal Gaussian code at b = budget / (3 * 1024 * k) bits."""
import sys
import json
import time
import numpy as np
import torch
from lib import Model, mlp_io, sb, RUNS, ct

WORK = RUNS / "design2/A/work"
blocks = [int(b) for b in sys.argv[1:]]
M = Model("q06")
fit = M.windows("fit", 8)
tmp = WORK / "tmp_bounds"
sb.pin_matquant(tmp)
out = {}


def wf(var, mult, bits):
    """Reverse water-filling: components of variance var (each with multiplicity mult), total bits -> distortion."""
    var = np.asarray(var, float); mult = np.broadcast_to(np.asarray(mult, float), var.shape)
    keep = var > 0; var, mult = var[keep], mult[keep]
    lo, hi = np.log(var.min()) - 60, np.log(var.max())
    for _ in range(200):
        th = (lo + hi) / 2
        R = float((mult * 0.5 * np.log2(np.maximum(var / np.exp(th), 1.0))).sum())
        lo, hi = (th, hi) if R > bits else (lo, th)
    th = np.exp(hi)
    return float((mult * np.minimum(var, th)).sum())


def psd_sqrt(A):
    w, U = np.linalg.eigh((A + A.T) / 2)
    return (U * np.sqrt(np.maximum(w, 0))) @ U.T, w


def code(name, W, Hm):
    st = sb.Stage({name: W}, Hm, (0, name, name), tmp, 2, 0)
    q, side = st.matquant("tetra", {name: sb.pad_input(W, Hm)})[name]
    return q[:, : W.shape[1]].astype(np.float64), sb.mq_bits(side)["total"]


cur = 0
for L in sorted(blocks):
    t0 = time.time()
    fit = M.advance(fit, cur, L); cur = L
    z = np.load(WORK / f"mlp{L}.npz")
    C, H = z["C"].astype(float), z["H"].astype(float)
    mlp = M.m.layers[L].mlp
    Wg, Wu, D = (mlp.gate_proj.weight.double().numpy(), mlp.up_proj.weight.double().numpy(), mlp.down_proj.weight.double().numpy())
    n = D.shape[1]
    Bg = torch.zeros(n, n, dtype=torch.float64); Bu = torch.zeros_like(Bg); N = 0
    with torch.no_grad():
        for (x, a, y, s, _) in mlp_io(M, L, fit):
            g = mlp.gate_proj(x); u = mlp.up_proj(x); sg = torch.sigmoid(g)
            bg = ((sg + g * sg * (1 - sg)) * u * s[:, None]).double(); bu = (torch.nn.functional.silu(g) * s[:, None]).double()
            Bg += bg.T @ bg; Bu += bu.T @ bu; N += len(x)
    DtD = D.T @ D
    Gg, Gu = DtD * (Bg.numpy() / N), DtD * (Bu.numpy() / N)
    P = float(np.sum((D @ C) * D))
    Hh, lamH = psd_sqrt(H); Ch, lamC = psd_sqrt(C)
    res = {"P": P}
    # ---- A. format-free surrogate, whole group, 1.0 b/w
    Bits = 1.0 * 3 * n * D.shape[0]
    comps = {}
    for t, W, G, A in (("gate", Wg, Gg, Hh), ("up", Wu, Gu, Hh)):
        Gh, _ = psd_sqrt(G)
        comps[t] = np.linalg.svd(Gh @ W @ A, compute_uv=False)
    comps["down"] = np.linalg.svd(D @ Ch, compute_uv=False)
    lin_power = {t: float((v ** 2).sum()) / P for t, v in comps.items()}
    shapes = {"gate": Wg.shape, "up": Wu.shape, "down": D.shape}
    for model in ("rows", "cols"):
        var, mult = [], []
        for t, sv in comps.items():
            ns = shapes[t][0] if model == "rows" else shapes[t][1]
            var.append(sv ** 2 / ns); mult.append(np.full(len(sv), ns))
        res[f"A_{model}"] = wf(np.concatenate(var), np.concatenate(mult), Bits) / P
    res["lin_power"] = lin_power
    # ---- B. coding stage of the current container
    I = np.sort(z["eorder"][:1488])
    CI = C[np.ix_(I, I)]
    DI = np.linalg.solve(CI + 1e-6 * np.trace(CI) / len(I) * np.eye(len(I)), (D @ C[:, I]).T).T
    parts = {}
    for t, W, G, Mc in (("gate", Wg[I], Gg[np.ix_(I, I)], H), ("up", Wu[I], Gu[np.ix_(I, I)], H), ("down", DI, None, CI)):
        Q, bits = code(f"L{L}.{t}", W, Mc)
        dW = W - Q
        d_coder = float(np.sum((dW @ Mc) * dW)) / float(np.sum((W @ Mc) * W))
        d_true = (float(np.sum((dW @ Mc) * dW)) if t == "down" else float(np.trace(dW.T @ G @ dW @ H))) / P
        sig_true = (float(np.sum((W @ Mc) * W)) if t == "down" else float(np.trace(W.T @ G @ W @ H))) / P
        lam = np.linalg.eigvalsh((Mc + Mc.T) / 2)
        rown = (W ** 2).sum(1) / W.shape[1]
        iso_coder = wf(np.outer(rown, lam).ravel(), 1, bits) / float(np.sum((W @ Mc) * W))
        if t == "down":
            iso_true = iso_coder * sig_true
            aniso = wf(np.linalg.svd(W @ psd_sqrt(Mc)[0], compute_uv=False) ** 2 / W.shape[0], W.shape[0], bits) / P
        else:
            iso_true = wf(np.outer(rown * np.diag(G), lam).ravel(), 1, bits) / P
            aniso = wf(np.linalg.svd(psd_sqrt(G)[0] @ W @ Hh, compute_uv=False) ** 2 / W.shape[1], W.shape[1], bits) / P
        parts[t] = dict(bits=bits, bpe=bits / W.size, d_coder=d_coder, d_true=d_true, sig_true=sig_true,
                        iso_coder=iso_coder, iso_true=iso_true, aniso_true=aniso, shannon_rel=2 ** (-2 * bits / W.size))
        print(f"block {L} {t}: {bits / W.size:.3f} b/entry; coder-metric rel. distortion {d_coder:.4f} (Shannon iid "
              f"{2 ** (-2 * bits / W.size):.4f}, iso water-filling {iso_coder:.4f}); true metric: coded {d_true:.4f}, iso WF "
              f"{iso_true:.4f}, aniso WF {aniso:.4f} (of P; signal {sig_true:.3f})", flush=True)
    res["B"] = parts
    print(f"block {L} A: linearised power gate {lin_power['gate']:.3f} up {lin_power['up']:.3f} down {lin_power['down']:.3f}; "
          f"surrogate RD at 1.0 b/w: rows-iid {res['A_rows']:.4f}, cols-iid {res['A_cols']:.4f}; {time.time() - t0:.0f} s", flush=True)
    out[L] = res
    json.dump(out, open(WORK / f"bounds_{'_'.join(map(str, blocks))}.json", "w"), indent=1)
import shutil
shutil.rmtree(tmp, ignore_errors=True)
