"""Tables from the OUT price. CPU, seconds. No validation file is opened.
usage: solve_s32.py PRICE.npz [OUTDIR]   writes OUT.json (OUT alone) and MM4.json (max-min over S1, S3, REP, OUT) and checks both with the builder's --account-only."""
import csv, json, subprocess, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
HERE = Path(__file__).resolve().parent; SUB = HERE.parents[1]; KIT = Path.home() / "llvq-sub1bit-runs/agent2-2026-12-31/AutoQuant-S3x-Claude/S3x-Claude/prix-308.csv"
O = json.loads((SUB / "design/options.json").read_text()); CAP, FIXED = O["cap_bits"], O["fixed_bits"]; KINDS = ("qk", "vo", "mlp")
SIZE = np.full((84, 4), -1, np.int64)
for i in range(84):
    for j, c in enumerate(O["levels"][KINDS[i % 3]]): SIZE[i, j] = c["bits_blocks_0_2" if i // 3 < 3 else "bits_blocks_3_27"]
OK = SIZE >= 0; I, J = np.where(OK); HAND = np.ones(84, int); rows = np.arange(84)
def old_prices():
    P = {n: np.full((84, 4), np.nan) for n in ("S1", "S3", "REP")}
    for r in csv.DictReader(open(KIT)):
        i = 3 * int(r["bloc"]) + KINDS.index(r["groupe"]); assert SIZE[i, int(r["indice"])] == int(r["bits"])
        for n in P: P[n][i, int(r["indice"])] = float(r[n])
    assert all(np.isfinite(p[OK]).all() for p in P.values()); return P
def solve(prices):
    """one price: least sum. Several: the largest smallest share G_j(x) / G_j*, G_j the gain over HAND (agent 2's rule)."""
    n = len(I); one = (rows[:, None] == I[None]).astype(float)
    def ip(c, extra=None):
        A = [LinearConstraint(np.column_stack((one, np.zeros(84))), 1, 1), LinearConstraint(np.r_[SIZE[I, J] / 1e6, 0], -np.inf, (CAP - FIXED) / 1e6)] + ([extra] if extra else [])
        r = milp(c, integrality=np.r_[np.ones(n), 0], bounds=Bounds(np.zeros(n + 1), np.ones(n + 1)), constraints=A, options=dict(mip_rel_gap=1e-7, time_limit=90)); assert r.success, r.message
        m = r.x[:-1] > .5; assert np.array_equal(I[m], rows); x = J[m]; assert SIZE[rows, x].sum() + FIXED <= CAP; return x
    G = {}; X = {}
    for k, p in prices.items():
        q = np.nan_to_num(p); X[k] = ip(np.r_[q[I, J] / np.abs(q).max(), 0]); g = p[:, 1:2] - p; d = g[rows, X[k]].sum(); assert d > 0, k; G[k] = g / d
    if len(prices) == 1: return X[k], {k: 1.}
    x = ip(np.r_[np.zeros(n), -1.], LinearConstraint(np.stack([np.r_[g[I, J], -1.] for g in G.values()]), 0, np.inf)); return x, {k: round(float(g[rows, x].sum()), 4) for k, g in G.items()}
def table(x):
    lv = lambda i: O["levels"][KINDS[i % 3]][x[i]]["level"]; return [dict(q=lv(i)[0], k=lv(i)[1], c=lv(i + 1), n=lv(i + 2)) for i in range(0, 84, 3)]
def levels_of(path):
    T = json.loads(Path(path).read_text()); f = lambda g, v: next(j for j, c in enumerate(O["levels"][g]) if c["level"] == v)
    return np.array([[f("qk", [r["q"], r["k"]]), f("vo", r["c"]), f("mlp", r["n"])] for r in T]).ravel()
def account(path):
    o = subprocess.run(["bash", "-c", f'. "{SUB}/build/lock.sh"; trap - EXIT; $PY $B/recipe_alloc.py --account-only --alloc "{path}" "${{OPTS[@]}}"'], capture_output=True, text=True)
    print(Path(path).name, "ACCOUNT", "PASS" if o.returncode == 0 else "FAIL", (o.stdout + o.stderr).strip().splitlines()[-1]); return o.returncode == 0
def show(n, x):
    y = x.reshape(28, 3); print(n, "bits", int(SIZE[rows, x].sum() + FIXED)); [print(f"  {k:4s}", *[(O['levels'][k][j]['level'][0] if k == 'qk' else O['levels'][k][j]['level']) for j in y[:, i]]) for i, k in enumerate(KINDS)]
def full(out, old):
    """groups the price run did not cover (NaN) take the S3 price scaled to OUT's sum on the covered groups: stated, never silent"""
    p = out.copy(); miss = np.isnan(p[:, 1]) | np.array([np.isnan(p[i][OK[i]]).any() for i in rows])
    if miss.any():
        ra = lambda q: np.nansum(np.nanmax(q[~miss], 1) - np.nanmin(q[~miss], 1)); s = ra(np.where(OK, p, np.nan)) / ra(np.where(OK, old["S3"], np.nan)); p[miss] = old["S3"][miss] * s; print("NOT COVERED by OUT, filled with S3 x %.3f:" % s, int(miss.sum()), "groups")
    return p
def tables(out, dest=None, tag="OUT"):
    old = old_prices(); p = full(out, old); R = {}
    R[tag], _ = solve({"OUT": p}); R["MM4"], sh = solve(old | {"OUT": p}); print("shares of MM4", sh)
    if dest:
        dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
        for n, x in R.items(): (dest / f"{n}.json").write_text(json.dumps(table(x), indent=0)); print(n, hashlib.sha256((dest / f"{n}.json").read_bytes()).hexdigest())
    return R
if __name__ == "__main__":
    if sys.argv[1] == "gates":                                       # the solver gives back S1, S3 and S3ROB
        old = old_prices(); ref = {"S1": SUB / "prices/alloc_S1.json", "S3": SUB / "prices/alloc_S3.json", "S3ROB": SUB / "s3x/s3rob/S3_ROBUST.json"}
        for n, ps in (("S1", {"S1": old["S1"]}), ("S3", {"S3": old["S3"]}), ("S3ROB", old)):
            x, sh = solve(ps); print(n, "groups that differ from the stored table:", int((x != levels_of(ref[n])).sum()), sh)
        raise SystemExit
    z = np.load(sys.argv[1]); d = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "tables"; R = tables(z["out"], d); s = levels_of(SUB / "s3x/s3rob/S3_ROBUST.json"); show("S3ROB", s)
    for n, x in R.items(): show(n, x); print("  differs from S3ROB on", int((x != s).sum())); assert account(d / f"{n}.json")
