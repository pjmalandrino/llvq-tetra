"""On trained.npy (10 trained nets x 8 quadruplets a condition): (a) does selecting panels by |C| move R, (b) does X rank |D/F| and the size ratio quadruplet by quadruplet, (c) quadruplets that hold group 1 (MLP of block 0) or group 0."""
import numpy as np, random
R = np.load("trained.npy", allow_pickle=True).item(); r = lambda v: np.sqrt(np.mean(np.square(v))); rk = lambda v: np.argsort(np.argsort(v)).astype(float); sp = lambda a, b: np.corrcoef(rk(a), rk(b))[0, 1]
print(f"{'condition':22}{'R all':>7}{'R top 3/8 by |C|':>18}{'sp(X,|D/F| mean)':>18}{'sp(X, size ratio)':>18} | with group 1: n, sizeF, R size, R mean | without: sizeF, R size, R mean | r(F,GN) r(D,GN)")
for k, v in R.items():
    v = np.array(v); C = v[:, 2] + v[:, 3] + v[:, 4]; t = np.argsort(-abs(C))[:30]; f = lambda m: r(v[m, 4]) / r(v[m, 3]); g = lambda m: r(v[m, 7]) / r(v[m, 6]); X = v[:, 8] / v[:, 9]; a = np.arange(80); w = []
    for sd in range(10):
        rng = random.Random(sd); w += [1 in rng.sample(range(8), 4) for _ in range(8)]
    w = np.array(w)
    print(f"{k:22}{f(a):7.2f}{f(t):18.2f}{sp(X, abs(v[:, 4] / v[:, 3])):18.2f}{sp(X, v[:, 7] / v[:, 6]):18.2f} | {w.sum()} {r(v[w, 6]):.1e} {g(w):.2f} {f(w):.2f} | {r(v[~w, 6]):.1e} {g(~w):.2f} {f(~w):.2f} | {np.corrcoef(v[:, 3], v[:, 2])[0, 1]:+.2f} {np.corrcoef(v[:, 4], v[:, 2])[0, 1]:+.2f}")
