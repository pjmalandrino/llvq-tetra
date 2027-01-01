import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from alloc_study import *
V = np.load(M2 / "lr_16_4.npz")["ISO_LR_V"].reshape(84, 4).mean(1); W = l[:, :4].mean(1); big = W > .01 * np.median(W); r = V / W
print(f"slopes with 16 against 128 calibration windows, same 4 price windows: sums {V.sum():.3f} {W.sum():.3f}; gap median {np.median(np.abs(r[big] - 1)):.1%}, 90 % {np.percentile(np.abs(r[big] - 1), 90):.1%}; {big.sum()} groups above the floor; rank correlation {np.corrcoef(V.argsort().argsort(), W.argsort().argsort())[0, 1]:.4f}")
report("16 calibration windows: L of 16 price windows plus the shift seen on 4", [tables(S0, lw=l.mean(1) + V - W)])
rng = np.random.default_rng(0); report("for scale: L of the 16 price windows redrawn", [tables(S0, lw=l[:, rng.integers(0, 16, 16)].mean(1)) for _ in range(20)])
