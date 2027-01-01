"""H9. Error of reading one position in s, taken from the KL by position of real cells (full/new/tmp/positions_*.npz), then put on the stored per-window prices.
A cell's error in a window is a vector over the levels (they share the positions), drawn among the windows, blocks and offsets seen for its kind."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from alloc_study import *
D = Path.home() / "llvq-sub1bit-runs/autoquant/sub1/s32/fast/full/new/tmp"; X = {0: [], 1: [], 2: []}
for f in sorted(D.glob("positions_*.npz")):
    z = np.load(f)
    for q, g in enumerate(("qk", "vo", "mlp")):
        a = [z[f"{g}{j}"] for j in range(4) if f"{g}{j}" in z]
        if a: X[q] += [(f.stem, np.stack(a)[:, w]) for w in range(a[0].shape[0])]
for q, v in X.items():
    for n, a in v: m = a.mean(1); print(f"{n} {('qk', 'vo', 'mlp')[q]}: spread of a position over its mean {np.round(a.std(1) / m, 1).tolist()}, neighbour correlation {np.corrcoef(a[1, :-1], a[1, 1:])[0, 1]:.2f}")
rng = np.random.default_rng(2)
for s in (2, 4, 8):
    E = {q: np.array([a[:, o::s].mean(1) / a.mean(1) - 1 for _, a in v for o in range(s)]) for q, v in X.items()}
    print(f"one position in {s}: relative error of a window, one sigma", {('qk', 'vo', 'mlp')[q]: round(float(e.std()), 3) for q, e in E.items()}, "over 16 windows", {('qk', 'vo', 'mlp')[q]: round(float(e.std() / 4), 4) for q, e in E.items()})
    T_ = []
    for _ in range(40):
        K = k.copy()
        for i in range(84): e = E[kind[i]][rng.integers(0, len(E[kind[i]]), 16)]; K[i, :e.shape[1]] *= 1 + e.T
        T_.append(tables(np.where(ok, np.nan_to_num(K).mean(2), np.nan)))
    report(f"   tables, 16 windows, one position in {s}, S1 cells only", T_)
