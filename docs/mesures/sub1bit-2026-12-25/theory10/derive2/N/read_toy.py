"""Read-out of dose_KIND.npy. Pooled = rms over quadruplets of the panel mean, floor removed only where said. Brackets leave one net out. Seeds of the rotation are kept as separate draws and pooled."""
import numpy as np, sys
r = lambda v: float(np.sqrt(np.mean(np.square(np.asarray(v, float))))); cs = lambda t: np.cos(np.radians(t)); sn = lambda t: np.sin(np.radians(t))
def load(kind): return list(np.load(f"dose_{kind}.npy", allow_pickle=True))
def br(f, R): n = sorted({x["net"] for x in R}); a = f(R); L = [f([x for x in R if x["net"] != i]) for i in n] if len(n) > 1 else [a]; return f"{a:7.2f} [{min(L):.2f}, {max(L):.2f}]"
def r1(p, t): p, t = np.asarray(p), np.asarray(t); return 1 - np.sum((t - p) ** 2) / np.sum(t ** 2)
for kind in sys.argv[1:] or ("sign", "lowrank", "mask", "noise"):
    R = load(kind); B = {(x["net"], x["q"]): x for x in R if x["dial"] == "base"}; sel = lambda d, t=None: [x for x in R if x["dial"] == d and (t is None or x["t"] == t)]; b = lambda x: B[x["net"], x["q"]]
    print(f"\n==== {kind}: {len(B)} quadruplets, {len({k[0] for k in B})} nets, coded context, eps 1. Units 1e-3 nat")
    print(f"{'state':16}{'mean GN':>9}{'mean F':>9}{'mean D':>9}{'size F':>9}{'size D':>9}{'coh F':>8}{'coh D':>8}{'R mean':>8}{'R size':>8}")
    for nm, X in (("real", list(B.values())), ("TJ 90", sel("TJ")), ("TS 90", sel("TS")), ("FJ 90", sel("FJ", 90)), ("FJ 180", [x for x in sel("FJ", 180)]), ("FW 90", sel("FW", 90))) + ((("TJ 90 band", sel("TB")),) if sel("TB") else ()):
        m = [r([x[k][j] for x in X]) for k in ("GN", "F", "D") for j in (0, 1)]; print(f"{nm:16}{1e3 * m[0]:9.2f}{1e3 * m[2]:9.2f}{1e3 * m[4]:9.2f}{1e3 * m[3]:9.1f}{1e3 * m[5]:9.1f}{m[2] / m[3]:8.3f}{m[4] / m[5]:8.3f}{m[4] / m[2]:8.2f}{m[5] / m[3]:8.2f}")
    q = lambda k, j: (lambda X: r([x[k][j] for x in X]) / r([b(x)[k][j] for x in X]))
    coh = lambda X: q("D", 0)(X) / q("D", 1)(X)
    for d, t in (("TJ", 90), ("TB", 90), ("TS", 90), ("FJ", 90), ("FW", 90)):
        X = sel(d, t)
        if X: print(f"{d} {t} against real: mean D {br(q('D', 0), X)}  size D {br(q('D', 1), X)}  coherence D {br(coh, X)} | mean F {br(q('F', 0), X)}  size F {br(q('F', 1), X)}  coherence F {br(lambda X: q('F', 0)(X) / q('F', 1)(X), X)} | panels with mean abs D below real {np.mean([abs(x['D'][0]) < abs(b(x)['D'][0]) for x in X]):.2f}")
    X = sel("FJ", 180); print("FJ 180: slope of D on -D(0)", br(lambda X: sum(-x["D"][0] * b(x)["D"][0] for x in X) / sum(b(x)["D"][0] ** 2 for x in X), X), "F change, rms over rms D(0)", br(lambda X: r([x["F"][0] - b(x)["F"][0] for x in X]) / r([b(x)["D"][0] for x in X]), X), "GN change", br(lambda X: r([x["GN"][0] - b(x)["GN"][0] for x in X]) / r([b(x)["D"][0] for x in X]), X))
    TJ = {(x["net"], x["q"], x["s"]): x["D"][0] for x in sel("TJ")}
    print("finite dose, response dial: C(t) - C(0) against the line (cos t - 1) D(0) + sin t D_r, no fit, D(0) and D_r tangent, at theta = 0")
    for t in (45, 90, 135, 180):
        X = sel("FJ", t); P = lambda x: (cs(t) - 1) * b(x)["D"][0] + sn(t) * TJ[x["net"], x["q"], x["s"]]; Y = lambda x: x["C"] - b(x)["C"]
        print(f"  t {t:3}: R1 {br(lambda X: r1([P(x) for x in X], [Y(x) for x in X]), X)}  slope {br(lambda X: sum(P(x) * Y(x) for x in X) / sum(P(x) ** 2 for x in X), X)}  sign kept {np.mean([P(x) * Y(x) > 0 for x in X]):.2f} | without D_r: R1 {br(lambda X: r1([(cs(t) - 1) * b(x)['D'][0] for x in X], [Y(x) for x in X]), X)} | rms C {1e3 * r([x['C'] for x in X]):.2f} (real {1e3 * r([b(x)['C'] for x in X]):.2f}); KL level over real {np.mean([x['KL'] / b(x)['KL'] for x in X]):.2f}")
    X = sel("off"); print("  response removed: C - C(0) against -D(0): R1", br(lambda X: r1([-b(x)["D"][0] for x in X], [x["C"] - b(x)["C"] for x in X]), X), f"rms C {1e3 * r([x['C'] for x in X]):.2f}")
    for t in (45, 90, 135, 180): X = sel("FW", t); X and print(f"  whole error, t {t:3}: rms C over real {br(lambda X: r([x['C'] for x in X]) / r([b(x)['C'] for x in X]), X)}; KL level over real {np.mean([x['KL'] / b(x)['KL'] for x in X]):.2f}")
