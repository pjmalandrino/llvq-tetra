"""S3ROB's rule on the extended menu. Run with python -I (imports agent 2's allocate.py, read before use). CPU.
usage: solve_menu.py OUTDIR [--cells DIR] [--placeholder] [--only qk168,qk120,vo840,... (a subset of the new levels)]
Old cells: prix-308.csv (S1, S3, REP). New cells: S1 = mean over the 16 price windows of DIR/blocks/*.npz; S3 and REP = the
group's S1 ratio to the hand level times the group's slope, as allocate.predict does. A new cell with no measure is left out of
the menu, or with --placeholder extrapolated (power law of KL minus c0 in the size, two nearest old levels): *estimated*."""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; SUB = H.parents[1]; RUNS = SUB.parents[1]
A2 = RUNS / "agent2-2026-12-31/AutoQuant-S3x-Claude/S3x-Claude"; sys.path[:0] = [str(H), str(A2)]
import menu as M
from allocate import optimize
from scipy.optimize import milp, Bounds, LinearConstraint
K = M.KINDS; rows = np.arange(84); NM = ("S1", "S3", "REP"); C0 = float(np.load(SUB / "prices/s1.npz")["c0"].mean())
SIZE = lambda g, x: x[0] if g == "qk" else x
TAG = {(g, x): f"{g}{SIZE(g, x)}" for g in K for x in M.NEW[g]}
def old():
    P = {}
    for r in csv.DictReader(open(A2 / "prix-308.csv")):
        x = json.loads(r["niveau"]); P[int(r["bloc"]), r["groupe"], tuple(x) if isinstance(x, list) else x] = [float(r[n]) for n in NM]
    assert len(P) == 308; return P
def extrapolate(P, L, g, x, near=None):
    """KL - c0 as a power of the size, through the two old levels nearest to x"""
    lv = near or sorted((y for y in M.LEVELS[g] if (L, g, y) in P and y not in M.NEW[g]), key=lambda y: abs(np.log(SIZE(g, y) / SIZE(g, x))))[:2]
    s, v = [np.log(SIZE(g, y)) for y in lv], [np.log(P[L, g, y][0] - C0) for y in lv]
    return float(np.exp(v[0] + (v[1] - v[0]) / (s[1] - s[0]) * (np.log(SIZE(g, x)) - s[0])) + C0)
def build(cells=None, placeholder=False, only=None, plan=False):
    """({name: price 84 x N}, bits 84 x N with -1 where absent, source 84 x N, hand 84)"""
    P = old(); N = max(map(len, M.LEVELS.values())); out = {n: np.full((84, N), np.nan) for n in NM}; b = np.full((84, N), -1, int); src = np.full((84, N), "", object)
    for L in range(28):
        z = {m: np.load(f) for m in ("attn", "mlp") if cells and (f := Path(cells) / f"blocks/{m}_{L:02d}.npz").exists()}
        for k, g in enumerate(K):
            i, hv = 3 * L + k, P[L, g, M.CA.HAND[g]]; t = z.get("mlp" if g == "mlp" else "attn")
            for j, x in enumerate(M.LEVELS[g]):
                key = f"{g}:{'/'.join(map(str, np.atleast_1d(x)))}"
                if x not in M.NEW[g]: v, w = P[L, g, x], "stored"
                elif only is not None and TAG[g, x] not in only or plan and L not in M.PLAN.get((g, x), []): continue
                elif t is not None and key in t.files:
                    assert int(t["bits:" + key]) == M.bits(L, g, x) and t[key].shape == (16,); s = float(t[key].mean()); v, w = [s] + [s / hv[0] * q for q in hv[1:]], "measured"
                elif placeholder: s = extrapolate(P, L, g, x); v, w = [s] + [s / hv[0] * q for q in hv[1:]], "estimated"
                else: continue
                b[i, j], src[i, j] = M.bits(L, g, x), w
                for n, q in zip(NM, v): out[n][i, j] = q
    return out, b, src, np.array([M.HAND[K[i % 3]] for i in rows])
def table(x): lv = lambda L, k: M.LEVELS[K[k]][x[3 * L + k]]; return [dict(q=lv(L, 0)[0], k=lv(L, 0)[1], c=lv(L, 1), n=lv(L, 2)) for L in range(28)]
def maxmin(P, b, h, den=None):
    """agent 2's robust.robust, same MILP and options, with two changes: the yardstick `den` may be given (default: each price's own
    optimum on this menu, as his), and the value is recomputed from the table, accepted within 1e-5 (his 2e-7 is under HiGHS's integrality tolerance)"""
    cap = M.CA.HAND_BITS - M.CA.FIXED; gain = {n: p[rows, h][:, None] - p for n, p in P.items()}
    own = {n: float(gain[n][rows, optimize(p, b, cap, h)].sum()) for n, p in P.items()}; den = den or own; G = {n: g / den[n] for n, g in gain.items()}
    i, j = np.where(b >= 0); n = len(i); one = np.c_[(rows[:, None] == i[None]).astype(float), np.zeros(84)]
    r = milp(np.r_[np.zeros(n), -1.], integrality=np.r_[np.ones(n), 0], bounds=Bounds(np.zeros(n + 1), np.r_[np.ones(n), np.inf]), options={"mip_rel_gap": 1e-7, "time_limit": 90.},
             constraints=[LinearConstraint(one, 1., 1.), LinearConstraint(np.r_[b[i, j], 0.], -np.inf, cap), LinearConstraint(np.vstack([np.r_[g[i, j], -1.] for g in G.values()]), 0., np.inf)])
    assert r.success, r.message
    m = r.x[:-1] > .5; assert np.array_equal(i[m], rows); x = j[m]; f = {k: float(g[rows, x].sum()) for k, g in G.items()}; v = min(f.values()); assert abs(v + r.fun) < 1e-5, (v, r.fun)
    return x, f, own, dict(min=v, bound=-r.mip_dual_bound)
def solve(P, b, h, den=None):
    x, f, own, d = maxmin(P, b, h, den); T = int(b[rows, x].sum()) + M.CA.FIXED; t = table(x)
    assert T == M.CA.total([dict(qk=(r["q"], r["k"]), vo=r["c"], mlp=r["n"]) for r in t]) <= M.CA.HAND_BITS; return x, t, T, f, own, d
def show(t):
    for n in "qkcn": print(f"  {n}", " ".join(f"{r[n]:>4d}" for r in t))
def report(P, b, src, h, den=None):
    x, t, T, f, own, d = solve(P, b, h, den); y = json.loads((SUB / "s3x/s3rob/S3_ROBUST.json").read_text())
    ox = np.array([M.LEVELS[g].index((r["q"], r["k"]) if g == "qk" else r["c"] if g == "vo" else r["n"]) for r in y for g in K])
    raw = lambda z: {n: float((p[rows, h] - p[rows, z]).sum()) for n, p in P.items()}; a, o = raw(x), raw(ox)
    print(f"bits {T:,} unused {M.CA.HAND_BITS - T:,}; max-min {d['min']:.5f} bound {d['bound']:.5f}; fractions", {n: round(v, 4) for n, v in f.items()})
    print("summed gain over HAND, new / S3ROB:", {n: f"{a[n]:.4f} / {o[n]:.4f} ({a[n] / o[n] - 1:+.1%})" for n in NM}, "worst", f"{min(a[n] / o[n] for n in NM) - 1:+.1%}")
    print("Mbit against S3ROB by kind:", {g: round(float((b[rows, x] - b[rows, ox])[i::3].sum()) / 1e6, 2) for i, g in enumerate(K)}, "groups changed", int((x != ox).sum()))
    for g, i in zip(K, range(3)): print("  counts", g, {str(M.LEVELS[g][j]): int((x[i::3] == j).sum()) for j in range(len(M.LEVELS[g]))})
    print("chosen new cells by source:", {s: int(((src[rows, x] == s)).sum()) for s in ("measured", "estimated")}); show(t); return x, t
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("out", type=Path); p.add_argument("--cells"); p.add_argument("--placeholder", action="store_true"); p.add_argument("--only"); p.add_argument("--plan", action="store_true", help="only the cells menu.PLAN prices"); a = p.parse_args(); t0 = time.time()
    P, b, src, h = build(only=[]); _, t, T, _, OLD_OWN, _ = solve(P, b, h); w = hashlib.sha256(json.dumps(t, indent=0).encode()).hexdigest()
    assert w == hashlib.sha256((SUB / "s3x/s3rob/S3_ROBUST.json").read_bytes()).hexdigest(), "the old menu no longer gives S3_ROBUST.json"; print("gate: the old menu gives S3_ROBUST.json byte for byte,", w[:16])
    P, b, src, h = build(a.cells, a.placeholder, a.only.split(",") if a.only is not None else None, a.plan); print("cells:", {s: int((src == s).sum()) for s in ("stored", "measured", "estimated")})
    if a.placeholder: print("*ESTIMATED*: this table contains extrapolated prices and must not be built")
    x, t = report(P, b, src, h); a.out.mkdir(parents=True, exist_ok=True); f = a.out / ("PLACEHOLDER.json" if (src == "estimated").any() else "S3MENU.json")
    f.write_text(json.dumps(t, indent=0)); print(f, hashlib.sha256(f.read_bytes()).hexdigest(), f"{time.time() - t0:.0f} s")
    print("\nvariant, the old menu's optima as yardstick (S3ROB scores .9512 there and stays feasible, so no price can lose):"); _, t2 = report(P, b, src, h, OLD_OWN); g = f.with_name(f.stem + "-OLDNORM.json"); g.write_text(json.dumps(t2, indent=0)); print(g, hashlib.sha256(g.read_bytes()).hexdigest())
