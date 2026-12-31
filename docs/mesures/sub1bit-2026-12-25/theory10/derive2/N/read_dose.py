"""Sealed read-out of dose.py's arrays (tan.npz, fin.npz). usage: read_dose.py [folder]    or: read_dose.py synth (tests the verdict logic on arrays built from frozen/s1.npz, POST HOC, never a result)
Panel mean m = mean over windows, positions (nodes averaged first). Debiased rms = sqrt(mean over panels of (m^2 - SE^2)), SE over windows. Size = rms over panels, windows and positions. Coherence = debiased rms mean / size.
Brackets: 4,000 draws of quadruplets AND windows (and of the two isotropic seeds) together. Inside a draw 2 SE^2 is removed: a resampled mean carries the window noise twice."""
import sys, numpy as np
Q8 = ["q07s", "q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]; rng = np.random.default_rng(20261230); ND = 4000
def stat(w, s2, pi, wi=None):
    """w: draws x panels x windows of window means; s2: draws x panels mean square a token. pi: panels. returns debiased rms mean, size"""
    x = w[:, pi][:, :, wi] if wi is not None else w[:, pi]; W = w.shape[2]; se2 = w[:, pi].var(2, ddof=1) / W; m = x.mean(2); return np.sqrt(max(np.mean(m ** 2 - (1 if wi is None else 2) * se2), 1e-12)), np.sqrt(np.mean(s2[:, pi]))
def lines_tan(O, keep):
    """O: panels x nodes x windows x positions x cols (GN F D KL s0 s1 b0)"""
    Y = O.mean(1); w = Y.mean(2).transpose(2, 0, 1); s2 = (Y ** 2).mean((1, 2)).T                            # cols x panels x windows ; cols x panels
    def f(pi, wi=None, sd=(4, 5)):
        g = lambda c: stat(w[list(c)], s2[list(c)], pi, wi); F, D, R, B = g([1]), g([2]), g(sd), g([6]); return np.array([R[0] / D[0], R[1] / D[1], D[0] / F[0], R[0] / F[0], B[0] / D[0], B[1] / D[1], D[0] / D[1], R[0] / R[1], F[0] / F[1], D[0], R[0], B[0], F[0]])
    pt = f(keep); n = O.shape[2]; dr = np.array([f(rng.choice(keep, len(keep)), rng.integers(0, n, n), list(4 + rng.integers(0, 2, 2))) for _ in range(ND)]); return pt, np.percentile(dr, [2.5, 97.5], axis=0), w.mean(2)
NAME = ("rho_mean iso, D_r / D", "rho_size iso", "R mean real, D / F", "R mean at 90, D_r / F", "rho_mean band", "rho_size band", "coherence D", "coherence D_r", "coherence F", "mean D (1e-3)", "mean D_r iso (1e-3)", "mean D_r band (1e-3)", "mean F (1e-3)")
def verdict(p, b):
    if b[1, 0] < .5: s = "separated"
    elif b[0, 0] > .5: s = "separated on the other side"
    else: s = "NOT separated"
    if p[0] <= .5: return ("COHERENCE: the mean falls, the size stays" if p[1] >= .67 else "TOKEN-LEVEL ALIGNMENT: mean and size both fall") + f" ({s} from .5)"
    return ("KILLED: a random direction of equal norm gives the same direct term" if p[0] >= .7 else "UNRESOLVED") + f" ({s} from .5)"
def report_tan(O, ids=Q8):
    i7 = ids.index("q07s"); keep = np.array([i for i in range(len(ids)) if i != i7])
    for nm, k in (("PRIMARY, 7 panels without q07", keep), ("beside, 8 panels", np.arange(len(ids)))):
        p, b, m = lines_tan(O, k); print(nm)
        for j, n in enumerate(NAME): f = 1e3 if j >= 9 else 1; print(f"  {n:26}{f * p[j]:8.3f} [{f * b[0, j]:.3f}, {f * b[1, j]:.3f}]")
        print("  VERDICT", verdict(p, b))
    print("  panel   GN     F     D    D_s0   D_s1   D_b0  (1e-3)"); [print(" ", ids[i], (1e3 * m[[0, 1, 2, 4, 5, 6], i]).round(2)) for i in range(len(ids))]
def report_fin(z, O):
    K = z["K"]; fin = [eval(str(x)) for x in z["fin"]]; W = K.shape[3]; C = (K[:, :, 0] - K[:, :, 1] - K[:, :, 2] + K[:, :, 3]).mean(-1); T = O[:, :, :W].mean((1, 3)); keep = [i for i in range(len(Q8)) if Q8[i] != "q07s"]; n = W           # C: panels x settings x windows ; T: panels x windows x cols
    def f(x, pi, wi):
        a = np.radians(x[2]); s = 0. if x[0] == "off" else np.cos(a); P = (s - 1) * T[..., 2] + (np.sin(a) * T[..., 4 + int(x[1][1])] if x[0] == "FJ" else 0.); Y = C[:, fin.index(x)] - C[:, 0]; p, y = P[pi][:, wi].mean(1), Y[pi][:, wi].mean(1); return 1 - ((y - p) ** 2).sum() / (y ** 2).sum(), (p * y).sum() / (p ** 2).sum(), (p * y > 0).sum(), np.sqrt((y ** 2).mean()), np.sqrt((C[pi][:, fin.index(x)][:, wi].mean(1) ** 2).mean())
    g = T[..., :3].sum(-1).mean(1); print("closure, C of the four corners against GN + F + D of the nodes, 'real' (1e-3), a panel", (1e3 * C[:, 0].mean(1)).round(2).tolist(), (1e3 * g).round(2).tolist())
    print(f"contrast against the line (cos t - 1) D(0) + sin t D_r, first {W} windows, 7 panels without q07: R1, slope, signs of 7 | rms change of C, rms C (1e-3) | KL level over real")
    for x in fin[1:]:
        if x[0] == "FW": print(f"  {x}  rms C {1e3 * f(x, keep, np.arange(n))[4]:.2f}, KL level over real {(K[:, fin.index(x)].mean() / K[:, 0].mean()):.2f}"); continue
        p = f(x, keep, np.arange(n)); d = np.array([f(x, rng.choice(keep, len(keep)), rng.integers(0, n, n))[:2] for _ in range(ND)]); b = np.percentile(d, [2.5, 97.5], axis=0)
        print(f"  {str(x):18} R1 {p[0]:6.2f} [{b[0, 0]:.2f}, {b[1, 0]:.2f}]  slope {p[1]:5.2f} [{b[0, 1]:.2f}, {b[1, 1]:.2f}]  signs {p[2]} | {1e3 * p[3]:.2f}, {1e3 * p[4]:.2f} | {(K[:, fin.index(x)].mean() / K[:, 0].mean()):.2f}")
    Y = z["O"].mean(2); m = Y.mean((2, 3)); print("node cuts at 90 degrees, response dial, rms of panel means (1e-3): GN, F, D"); [print("  ", x, (1e3 * np.sqrt((m[keep][:, i, :3] ** 2).mean(0))).round(2)) for i, x in enumerate(z["fcut"])]
def synth():
    """three truths on real token noise: s1.npz, 8 small panels. A coherence destroyed (token signs drawn at random in blocks of 8 positions), B size also cut by 4, C nothing changed (panel means kept, other signs)"""
    d = np.load("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/frozen/s1.npz"); ids = [str(x) for x in d["ids"]]; A = d["O"][[ids.index(i) for i in Q8]]; g = np.random.default_rng(1); base = np.stack([A[..., 0], A[..., 2], A[..., 1] - A[..., 2], A[..., 0]], -1)
    def flip(): return np.repeat(g.choice([-1., 1.], (8, 1, 16, 32)), 8, -1)
    for nm, mk in (("A coherence destroyed", lambda: base[..., 2] * flip()), ("B size and coherence", lambda: .25 * base[..., 2] * flip()), ("C nothing changed", lambda: base[..., 2] * g.choice([-1., 1.], (8, 1, 1, 1)))):
        print("\n#### SYNTHETIC", nm); report_tan(np.concatenate([base] + [mk()[..., None] for _ in range(3)], -1))
    B = np.concatenate([base] + [(base[..., 2] * flip())[..., None] for _ in range(3)], -1); fin = [("real", None, 0), ("FJ", "s0", 45), ("FJ", "s1", 90), ("FJ", "s0", 180), ("off", None, 0), ("FW", "s0", 90)]; T8 = B[:, :, :8].mean(1); K = np.zeros((8, 6, 4, 8, 256))
    for i, x in enumerate(fin):
        a = np.radians(x[2]); c = 0. if x[0] == "off" else np.cos(a); K[:, i, 0] = T8[..., :3].sum(-1) + ((c - 1) * T8[..., 2] + (np.sin(a) * T8[..., 4 + int(x[1][1])] if x[0] == "FJ" else 0.)) * (1 if x[2] != 180 else -1)
    print("\n#### SYNTHETIC contrast: the line holds (R1 1, slope 1), but at 180 degrees its sign is reversed on purpose (slope -1)"); report_fin(dict(K=K, fin=[str(x) for x in fin], fcut=["x"], O=base[:, None, :, :8]), B)
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: synth(); sys.exit()
    p = sys.argv[1] if len(sys.argv) > 1 else "."; t = np.load(f"{p}/tan.npz"); report_tan(t["O"], [str(x) for x in t["ids"]])
    try: z = np.load(f"{p}/fin.npz")
    except FileNotFoundError: sys.exit()
    report_fin(z, t["O"])
