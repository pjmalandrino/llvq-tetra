"""Is the format-free surrogate's room real? Float rank-r products of gate and up fitted under the input metric only (the
map's products) against the two-sided linearised metric G (x) H, `down` refit then cut to rank r under C. No coding.
prodmetric.py <block> [<block> ...]; E on the map's 16 KL windows (relative weighted output error, the map's E)."""
import sys
import time
import numpy as np
import torch
from lib import Model, mlp_io, RUNS

WORK = RUNS / "design2/A/work"
blocks = [int(b) for b in sys.argv[1:]]
M = Model("q06")
fit, val = M.windows("fit", 16), M.windows("kl", 16)
r = 408


def sqrt_isqrt(A, eps=1e-8):
    w, U = np.linalg.eigh((A + A.T) / 2)
    w = np.maximum(w, eps * w.max())
    return (U * np.sqrt(w)) @ U.T, (U / np.sqrt(w)) @ U.T


def trunc(W, Lm, Rm, Lmi, Rmi, r):
    """best rank r of W in the metric |Lm dW Rm|_F."""
    U, s, Vt = np.linalg.svd(Lm @ W @ Rm, full_matrices=False)
    return Lmi @ (U[:, :r] * s[:r]) @ Vt[:r] @ Rmi


cur = 0
for L in sorted(blocks):
    t0 = time.time()
    fit, val = M.advance(fit, cur, L), M.advance(val, cur, L); cur = L
    mlp = M.m.layers[L].mlp
    Wg, Wu, D = (mlp.gate_proj.weight.double().numpy(), mlp.up_proj.weight.double().numpy(), mlp.down_proj.weight.double().numpy())
    n = D.shape[1]
    F = mlp_io(M, L, fit)
    H = sum(x.double().T @ x.double() for x, *_ in F).numpy() / sum(len(x) for x, *_ in F)
    Bg = 0; Bu = 0; N = 0
    with torch.no_grad():
        for (x, a, y, s, _) in F:
            g = mlp.gate_proj(x); u = mlp.up_proj(x); sg = torch.sigmoid(g)
            bg = ((sg + g * sg * (1 - sg)) * u * s[:, None]).double(); bu = (torch.nn.functional.silu(g) * s[:, None]).double()
            Bg = Bg + bg.T @ bg; Bu = Bu + bu.T @ bu; N += len(x)
    DtD = D.T @ D
    Gg, Gu = DtD * (Bg.numpy() / N), DtD * (Bu.numpy() / N)
    Hs, Hi = sqrt_isqrt(H)
    I3 = np.eye(n)
    arms = {"H only": {"gate": trunc(Wg, I3, Hs, I3, Hi, r), "up": trunc(Wu, I3, Hs, I3, Hi, r)}}
    Gs, Gi = sqrt_isqrt(Gg); arms["G x H"] = {"gate": trunc(Wg, Gs, Hs, Gi, Hi, r)}
    Gs, Gi = sqrt_isqrt(Gu); arms["G x H"]["up"] = trunc(Wu, Gs, Hs, Gi, Hi, r)
    for name, w in arms.items():
        g_, u_ = torch.from_numpy(w["gate"]).float(), torch.from_numpy(w["up"]).float()
        # down: refit on the product's activations (target the original output), then rank r under that C
        C = 0; R = 0; Nn = 0
        for (x, a, y, s, _) in F:
            z = (torch.nn.functional.silu(x @ g_.T) * (x @ u_.T) * s[:, None]).double()
            C = C + z.T @ z; R = R + (y * s[:, None]).double().T @ z; Nn += len(x)
        C, R = C.numpy() / Nn, R.numpy() / Nn
        Dr = np.linalg.solve(C + 1e-6 * np.trace(C) / n * np.eye(n), R.T).T
        Cs, Ci = sqrt_isqrt(C)
        Dr = trunc(Dr, np.eye(D.shape[0]), Cs, np.eye(D.shape[0]), Ci, r)
        num = den = 0.0
        for (x, a, y, s, _) in mlp_io(M, L, val):
            yh = (torch.nn.functional.silu(x @ g_.T) * (x @ u_.T)) @ torch.from_numpy(Dr).float().T
            num += float(((yh - y) * s[:, None]).square().sum()); den += float((y * s[:, None]).square().sum())
        print(f"block {L} rank {r} {name}: float E {num / den:.4f}  ({time.time() - t0:.0f} s)", flush=True)
