"""One s1.npz from the blocks of a fast pass, and the q+k top levels still to be made. usage: python -I assemble.py OUT [L.npz REP.npy]   (REP: 84 x 8)
A missing q+k top level is read, in log price against log bits, on the line of the two lower ones, and carried to the windows by the hand level.
If a table (S1, and with L and REP also S3 and S3ROB) takes such a level, the block is named: make it with FAST_QK=3 in a second folder, copy its npz over, assemble again."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from alloc_study import *
from alloc_study import rob
OUT = Path(sys.argv[1]); N = None; missing = []
for L in range(28):
    for m, gs in (("attn", (0, 1)), ("mlp", (2,))):
        z = np.load(OUT / f"blocks/{m}_{L:02d}.npz")
        for q in gs:
            g = ("qk", "vo", "mlp")[q]; i = 3 * L + q
            if N is None: N = len(z[f"{g}1"]); Kn = np.full((84, 4, N), np.nan)
            for j in range(4):
                if f"{g}{j}" in z: Kn[i, j] = z[f"{g}{j}"]; assert int(z[f"bits_{g}{j}"]) == b[i, j]
            if q == 0 and "qk2" not in z:
                a = Kn[i].mean(1); f = (np.log(b[i, 2]) - np.log(b[i, 0])) / (np.log(b[i, 1]) - np.log(b[i, 0])); Kn[i, 2] = Kn[i, 1] * a[0] * (a[1] / a[0]) ** f / a[1]; missing.append(i)
Sn = Kn.mean(2); t = dict(S1=al.optimize(Sn, b, cap, h))
if len(sys.argv) > 3: x, o = rob(score(Sn, np.load(sys.argv[2])["L"].reshape(84, -1).mean(1), np.load(sys.argv[3]).mean(1))); t = dict(S1=o["S1"], S3=o["S3"], S3ROB=x)
np.savez(OUT / "s1.npz", kl=Kn, size=b, levels=ok.sum(1), hand=h)
print("q+k top levels read on the line:", len(missing), "; to be made:", sorted({i // 3 for i in missing for v in t.values() if v[i] == 2}) or "none")
print("groups different from the stored tables:", {n: int((t[n] != T0[n]).sum()) for n in t})
