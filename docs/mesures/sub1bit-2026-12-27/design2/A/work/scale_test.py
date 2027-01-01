"""Free diagonal metric scaling before the Tetra48 coder: does it take part of the rate-allocation gap?
scale_test.py <block> [<block> ...]     needs work/mlp<L>.npz

gate, up (kept rows): W' = W diag(d), metric H' = diag(1/d) H diag(1/d), d = diag(H)^(a/2); exact and free: diag(1/d)
folds into the weight of post_attention_layernorm, shared by gate and up.
down (kept columns): D' = D diag(1/c), metric C' = diag(c) C_II diag(c), c = diag(C_II)^(a/2); exact and free through the
scale symmetry of a neuron between up (row times c_i) and down (column over c_i).
Read: distortion of the coded matrix in the true metric, relative to P = tr(D C D^T), summed over the three matrices,
for a in 0, 0.25, 0.5, 0.75, 1."""
import sys
import numpy as np
import torch
from lib import Model, mlp_io, sb, RUNS

WORK = RUNS / "design2/A/work"
blocks = [int(b) for b in sys.argv[1:]]
M = Model("q06")
fit = M.windows("fit", 8)
tmp = WORK / "tmp_scale"
sb.pin_matquant(tmp)


def code(name, W, Hm):
    st = sb.Stage({name: W}, Hm, (0, name, name), tmp, 2, 0)
    q, side = st.matquant("tetra", {name: sb.pad_input(W, Hm)})[name]
    return q[:, : W.shape[1]].astype(np.float64)


cur = 0
for L in sorted(blocks):
    fit = M.advance(fit, cur, L); cur = L
    z = np.load(WORK / f"mlp{L}.npz")
    C, H = z["C"].astype(float), z["H"].astype(float)
    mlp = M.m.layers[L].mlp
    Wg, Wu, D = (mlp.gate_proj.weight.double().numpy(), mlp.up_proj.weight.double().numpy(), mlp.down_proj.weight.double().numpy())
    n = D.shape[1]
    Bg = 0; Bu = 0; N = 0
    with torch.no_grad():
        for (x, a, y, s, _) in mlp_io(M, L, fit):
            g = mlp.gate_proj(x); u = mlp.up_proj(x); sg = torch.sigmoid(g)
            bg = ((sg + g * sg * (1 - sg)) * u * s[:, None]).double(); bu = (torch.nn.functional.silu(g) * s[:, None]).double()
            Bg = Bg + bg.T @ bg; Bu = Bu + bu.T @ bu; N += len(x)
    I = np.sort(z["eorder"][:1488])
    DtD = D.T @ D
    Gg, Gu = (DtD * (Bg.numpy() / N))[np.ix_(I, I)], (DtD * (Bu.numpy() / N))[np.ix_(I, I)]
    P = float(np.sum((D @ C) * D))
    CI = C[np.ix_(I, I)]
    DI = np.linalg.solve(CI + 1e-6 * np.trace(CI) / len(I) * np.eye(len(I)), (D @ C[:, I]).T).T
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        d = np.diag(H) ** (a / 2)
        Hp = H / np.outer(d, d)
        tot = {}
        for t, W, G in (("gate", Wg[I], Gg), ("up", Wu[I], Gu)):
            dW = W - code(f"L{L}.{t}", W * d[None], Hp) / d[None]
            tot[t] = float(np.trace(dW.T @ G @ dW @ H)) / P
        c = np.diag(CI) ** (a / 2)
        dD = DI - code(f"L{L}.down", DI / c[None], CI * np.outer(c, c)) * c[None]
        tot["down"] = float(np.sum((dD @ CI) * dD)) / P
        s = sum(tot.values())
        print(f"block {L} a {a:.2f}: gate {tot['gate']:.4f} up {tot['up']:.4f} down {tot['down']:.4f} sum {s:.4f}", flush=True)
import shutil
shutil.rmtree(tmp, ignore_errors=True)
