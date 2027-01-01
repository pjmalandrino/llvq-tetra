"""Deletion alone, in floats, with the closed-form refit of `down`, exact in the output metric (no coding).
ana_mlp.py <block> [<block> ...]
Per block: E of the energy subset (the map's), of a greedy OBS subset (structured backward elimination with refit),
of a random subset, at k = 1,488 and a few other k; held-out (the map's 16 KL windows), fits on the first 32 windows.
Saves C, H, energies and the OBS order in work/mlp<L>.npz."""
import sys
import time
import numpy as np
import torch
from lib import Model, mlp_io

blocks = [int(b) for b in sys.argv[1:]]
M = Model("q06")
NF, NV = 32, 16
fit, val = M.windows("fit", NF), M.windows("kl", NV)
t0 = time.time()
cur = 0
for L in sorted(blocks):
    fit, val = M.advance(fit, cur, L), M.advance(val, cur, L)
    cur = L
    D = M.m.layers[L].mlp.down_proj.weight.double()
    n = D.shape[1]
    C = torch.zeros(n, n, dtype=torch.float64); Cv = torch.zeros_like(C); H = torch.zeros(D.shape[0], D.shape[0], dtype=torch.float64)
    e = torch.zeros(n, dtype=torch.float64); N = 0
    for (x, a, y, s, _) in mlp_io(M, L, fit):
        z = (a * s[:, None]).double()
        C += z.T @ z; H += x.double().T @ x.double(); e += z[1:].square().sum(0); N += len(z)
    C /= N; H /= N; e = e / N * D.square().sum(0)
    Nv = 0
    for (x, a, y, s, _) in mlp_io(M, L, val):
        z = (a * s[:, None]).double(); Cv += z.T @ z; Nv += len(z)
    Cv /= Nv
    Cn, Cvn, Dn, en = C.numpy(), Cv.numpy(), D.numpy(), e.numpy()
    P = float(np.sum((Dn @ Cvn) * Dn))
    damp = 1e-6 * np.mean(np.diag(Cn))

    def E_of(I):
        I = np.sort(I)
        CI = Cn[np.ix_(I, I)] + damp * np.eye(len(I))
        DI = np.linalg.solve(CI, (Dn @ Cn[:, I]).T).T          # refit: D C_{:,I} C_II^-1
        Dhat = np.zeros_like(Dn); Dhat[:, I] = DI
        R = Dn - Dhat
        return float(np.sum((R @ Cvn) * R)) / P, DI

    # greedy OBS, backward elimination from all n
    t1 = time.time()
    Ci = np.linalg.inv(Cn + damp * np.eye(n))
    W = Dn.copy()
    alive = np.ones(n, bool); removed = []
    wn = (W ** 2).sum(0)
    for step in range(n - 24):
        idx = np.flatnonzero(alive)
        cost = wn[idx] / np.diag(Ci)[idx]
        j = idx[np.argmin(cost)]
        cj = Ci[:, j].copy(); g = cj[j]
        W -= np.outer(W[:, j], cj) / g
        Ci -= np.outer(cj, cj) / g
        alive[j] = False; W[:, j] = 0; Ci[j, :] = 0; Ci[:, j] = 0
        wn = (W ** 2).sum(0)
        removed.append(j)
    obs_order = np.array(list(np.flatnonzero(alive)) + removed[::-1])   # most important first
    t2 = time.time()
    eorder = np.argsort(-en, kind="stable")
    rng = np.random.default_rng(1)
    res = {}
    for k in (744, 1084, 1488, 2040, 2280):
        Ee = E_of(eorder[:k])[0]; Eo = E_of(obs_order[:k])[0]
        Er = E_of(rng.permutation(n)[:k])[0] if k == 1488 else float("nan")
        ov = len(set(eorder[:k]) & set(obs_order[:k])) / k
        res[k] = (Ee, Eo, Er, ov)
        print(f"block {L} k {k}: E energy {Ee:.4f}  E obs {Eo:.4f} ({Eo / Ee - 1:+.1%})  E random {Er:.4f}  overlap {ov:.2f}", flush=True)
    ek = np.sort(en)[::-1]
    kept = ek[:1488]
    print(f"block {L}: energy kept share {kept.sum() / ek.sum():.3f}; kept energies max/median {kept[0] / np.median(kept):.1f}, "
          f"median/min {np.median(kept) / kept[-1]:.2f}; AM/GM kept {kept.mean() / np.exp(np.log(kept).mean()):.3f}; "
          f"OBS {t2 - t1:.0f} s; total {time.time() - t0:.0f} s", flush=True)
    np.savez(f"/Users/pjmalandrino/llvq-sub1bit-runs/design2/A/work/mlp{L}.npz", C=Cn.astype(np.float32), Cv=Cvn.astype(np.float32),
             H=H.numpy().astype(np.float32), e=en, obs=obs_order, eorder=eorder)
