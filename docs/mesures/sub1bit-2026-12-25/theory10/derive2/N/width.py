"""Does the per-token SIZE survive the response rotation when the width grows? Random nets of toy_c.py (unchanged copy of ../C/toy.py), tangent dial TJ at 90 degrees, coded context, eps 1, centre node.
In width D a random direction has cosine about 1 / sqrt(D) with the adjoint: if the real response is aligned token by token, its size advantage grows as sqrt(D)."""
from toy_c import *
import toy_c, inspect, numpy as np
src = inspect.getsource(toy_c.split).replace("def split(net, g, gu, gv):", "def split_rot(net, g, gu, gv, R):").replace("dr = (gu[k] * Y[0] + gv[k] * X[0]) @ B.T", "dr = (gu[k] * Y[0] + gv[k] * X[0]) @ B.T; dr = dr @ R[k].T if R is not None and (gu[k] or gv[k]) else dr")
assert "R[k].T" in src; exec(src); torch.set_grad_enabled(False)
def skew(D, g):
    Q, _ = torch.linalg.qr(torch.randn(D, D, generator=g)); J = torch.zeros(D, D); h = D // 2; J[:h, h:] = torch.eye(h); J[h:, :h] = -torch.eye(h); return Q @ J @ Q.T
r = lambda v: float(np.sqrt(np.mean(np.square(np.asarray(v))))); NN = 12
print(f"{'kind':8}{'ctx':>4}{'D':>5} | size D_r/D  mean D_r/D  coherence D, D_r (floor {512 ** -.5:.3f})  | brackets of the two ratios leaving one net out")
for ctx in (1., 0.):
    for kind in ("sign", "lowrank", "noise"):
        for D in (16, 32, 64, 128, 256):
            A = []
            for sd in range(NN):
                n = Net(D, 16, sd, S=512); n.errors(kind); g = torch.Generator().manual_seed(77 + sd)
                for a, b in ((4, 8), (3, 12)):
                    G = gates(16, a, b, ctx=ctx); R = {k: skew(D, g) for k in (a, b)}; x, y = split_rot(n, *G, None)["D"], split_rot(n, *G, R)["D"]; A.append([sd, r(x), r(y), float(x.mean()), float(y.mean())])
            A = np.array(A); f = lambda m: (r(A[m, 2]) / r(A[m, 1]), r(A[m, 4]) / r(A[m, 3])); al = f(np.ones(len(A), bool)); lo = np.array([f(A[:, 0] != s) for s in range(NN)])
            print(f"{kind:8}{int(ctx):4}{D:5} |{al[0]:9.2f}{al[1]:12.2f}{r(A[:, 3]) / r(A[:, 1]):13.3f}{r(A[:, 4]) / r(A[:, 2]):8.3f} | [{lo[:, 0].min():.2f}, {lo[:, 0].max():.2f}] [{lo[:, 1].min():.2f}, {lo[:, 1].max():.2f}]", flush=True)
