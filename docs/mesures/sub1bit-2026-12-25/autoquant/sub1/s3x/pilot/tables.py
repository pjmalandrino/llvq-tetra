"""Allocations of the v+o pilot, by the sealed solver on this menu. CPU, stored arrays only.
usage: tables.py s2vo             S2vo's table, before any local price exists -> s2vo_table.json
       tables.py tables           after stage `prices`: tables/<name>.json, TABLES.sha256, tables.json, TABLES.md, and the verdict of the stop rule
       tables.py selftest         planted local.npz in a scratch directory; writes nothing here"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[_v] = "4"
import hashlib, json, subprocess, sys, tempfile, types, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; SUB = HERE.parents[1]; PR = SUB / "prices"
src = (PR / "solve.py").read_text(); S = types.ModuleType("solve"); S.__file__ = str(PR / "solve.py"); exec(compile(src[:src.rindex('{"gates": gates')], "solve.py", "exec"), S.__dict__)      # the sealed solver without its command line
VO = np.arange(28) * 3 + 1; H = S.HL; REST = np.setdiff1d(np.arange(84), VO); CAP = S.CAP - S.FIXED - int(S.SIZE[REST, H[REST]].sum()); LV = [360, 480, 600, 720]; r28 = np.arange(28); MIN_BLOCKS, MIN_NAT = 5, .010
def full(x): y = H.copy(); y[VO] = x; return y
def solve(p): return S.knap(np.asarray(p, float), S.SIZE[VO], S.NL[VO], CAP, H[VO])
def stored():
    K, _, R, L_ = S.load(); S1 = K.mean(2); P, _ = S.prices(S1, R, L_); a = full(np.zeros(28, int)); y = S.knap(np.nan_to_num(P["S2"], nan=0), S.SIZE, S.NL, S.CAP - S.FIXED, H)
    assert json.dumps(S.table(y), indent=0) == (PR / "alloc_S2.json").read_text(), "the sealed S2 table is not reproduced"
    return {n: P[n][VO] - P[n][VO, 1][:, None] for n in ("S2", "S1")}, R[VO]
def local(f, key=""):
    """price of a level = the block's error minus the same at 480; the one-token term enters before block 2, as in the builder's loss"""
    Z = np.load(f); assert list(Z["levels"]) == LV and int(Z["hand"]) == 1 and Z["err"].shape == (28, 4, 4, 16); e = Z["err" + key].mean(3) + np.where(np.arange(28) < int(Z["one_token_blocks"]), 1., 0.)[:, None, None] * Z["err1" + key]
    return {str(a): e[:, :, k] - e[:, 1:2, k] for k, a in enumerate(Z["arms"])}, Z
def account(f):
    c = [sys.executable, "-B", str(SUB / "build/recipe_alloc.py"), "--account-only", "--alloc", str(f), *"--channels --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --bpw 0.973 --product-word 48 --metric --ls-down --dose".split()]
    p = subprocess.run(c, capture_output=True, text=True); assert p.returncode == 0, p.stdout[-500:] + p.stderr[-500:]; return p.stdout.strip().splitlines()[-1]
def verdict(xp, xs, s2): d = int((xp != xs).sum()); g = float(s2[r28, xp].sum() - s2[r28, xs].sum()); return dict(blocks_that_differ=d, S2_price_gap_nat=g, builds_run=bool(d >= MIN_BLOCKS and g >= MIN_NAT), verdict="builds to run" if d >= MIN_BLOCKS and g >= MIN_NAT else "no testable disagreement")
def write(x, f): f.write_text(json.dumps(S.table(full(x)), indent=0)); return account(f)
def tables(npz, out, acc=True):
    P, _ = stored(); Q, Z = local(npz); N, _ = local(npz, "N"); allP = {"S2vo": P["S2"]} | {f"{a}vo": Q[a] for a in ("PAIR", "FROZEN", "ORIG", "SOLO")}; extra = {"S1vo": P["S1"], "PAIRvo, his normalisation": N["PAIR"]}
    X = {n: solve(p) for n, p in (allP | extra).items()}; (out / "tables").mkdir(exist_ok=True); A = {}
    for n in allP: t = out / f"tables/{n}.json"; a = write(X[n], t) if acc else ""; A[n] = dict(bits=S.used(full(X[n])), account=a, blocks_not_hand=int((X[n] != 1).sum()), blocks_not_S2vo=int((X[n] != X["S2vo"]).sum()), channels=[LV[j] for j in X[n]])
    # stability of PAIRvo: the 16 price windows resampled
    g = np.random.default_rng(0); e = Z["err"][:, :, 3]; one = np.where(np.arange(28) < int(Z["one_token_blocks"]), 1., 0.)[:, None] * Z["err1"][:, :, 3]; B = []
    for _ in range(100): q = e[:, :, g.integers(0, 16, 16)].mean(2) + one; B.append(int((solve(q - q[:, 1:2]) != X["PAIRvo"]).sum()))
    V = verdict(X["PAIRvo"], X["S2vo"], P["S2"]); ps = allP | extra; o = ["# Tables of the v+o pilot", "", "*Computed* (`tables.py`). q+k and MLP at the hand level in every block. Prices are differences against 480 channels: S1 and S2 in nat, the local ones in relative squared error of the block's output (SOLO: of the state after attention).", "", "| block | " + " | ".join(X) + " |", "|---" * (len(X) + 1) + "|"]
    o += [f"| {L} | " + " | ".join(str(LV[X[n][L]]) for n in X) + " |" for L in range(28)] + ["", "| table | bits | builder's `--account-only` | blocks not at 480 | blocks not as S2vo |", "|---|---|---|---|---|"] + [f"| {n} | {a['bits']:,} | {a['account']} | {a['blocks_not_hand']} | {a['blocks_not_S2vo']} |" for n, a in A.items()]
    o += ["", "Summed price of each allocation (row) under each price (column):", "", "| | " + " | ".join(ps) + " |", "|---" * (len(ps) + 1) + "|"] + [f"| {n} | " + " | ".join(f"{p[r28, x].sum():+.5f}" for p in ps.values()) + " |" for n, x in X.items()]
    c = [0, 2, 3]; sp = lambda a, b: f"{spearmanr(a, b)[0]:+.2f}"; o += ["", "Spearman between prices: over the 84 cells (28 blocks x 360, 600, 720), then over the 28 blocks at each level:", "", "| | cells | 360 | 600 | 720 |", "|---|---|---|---|---|"]
    names = list(ps); o += [f"| {a}, {b} | {sp(ps[a][:, c].ravel(), ps[b][:, c].ravel())} | " + " | ".join(sp(ps[a][:, j], ps[b][:, j]) for j in c) + " |" for i, a in enumerate(names) for b in names[i + 1:]]
    o += ["", f"Blocks of PAIRvo changed by resampling its 16 windows, 100 draws: least {min(B)}, median {np.median(B):.0f}, most {max(B)}.", "", f"**Stop rule: {V['verdict']}.** PAIRvo and S2vo differ on {V['blocks_that_differ']} blocks (at least {MIN_BLOCKS} wanted); under S2's own price PAIRvo is {V['S2_price_gap_nat']:.4f} nat above S2vo (at least {MIN_NAT:.3f} wanted)."]
    (out / "TABLES.md").write_text("\n".join(o) + "\n"); (out / "tables.json").write_text(json.dumps(dict(tables=A, resampling=B, stop=V, local_sha256=hashlib.sha256(Path(npz).read_bytes()).hexdigest()), indent=1))
    if acc: (out / "TABLES.sha256").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in [f"tables/{n}.json" for n in allP] + ["tables.json"]))
    return X, V, "\n".join(o)
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "s2vo":
        P, _ = stored(); x = solve(P["S2"]); a = write(x, HERE / "s2vo_table.json"); print("S2vo channels by block:", [LV[j] for j in x]); print(a, "| blocks not at 480:", int((x != 1).sum()), "| summed S2 price against hand:", round(float(P["S2"][r28, x].sum()), 5), "nat")
    if m == "tables":
        assert (HERE / "SEAL.sha256").exists() and not (HERE / "TABLES.sha256").exists(), "seal missing, or tables already written"; X, V, t = tables(HERE / "local.npz", HERE); print(t)
        assert (HERE / "s2vo_table.json").read_bytes() == (HERE / "tables/S2vo.json").read_bytes()
    if m == "selftest":
        P, _ = stored(); s2 = P["S2"]; T = Path(tempfile.mkdtemp())
        def plant(p, f): e = np.repeat((p + .5)[:, :, None, None], 4, 2).repeat(16, 3); np.savez(f, err=e, errN=e, err1=np.zeros((28, 4, 4)), err1N=np.zeros((28, 4, 4)), levels=LV, arms=["SOLO", "ORIG", "FROZEN", "PAIR"], hand=1, one_token_blocks=2)
        plant(s2, T / "a.npz"); X, V, _ = tables(T / "a.npz", T, False); assert V["blocks_that_differ"] == 0 and V["verdict"] == "no testable disagreement"
        plant(s2[::-1], T / "b.npz"); X, V, _ = tables(T / "b.npz", T, False); assert V["builds_run"], V; assert all(S.used(full(x)) <= S.CAP for x in X.values())
        plant(np.zeros((28, 4)), T / "c.npz"); X, V, _ = tables(T / "c.npz", T, False); assert (X["PAIRvo"] == 1).all()
        z = dict(np.load(T / "c.npz")); z["err1"][0, 0] = -1; z["err1"][2, 0] = -5; np.savez(T / "d.npz", **z); q, _ = local(T / "d.npz"); assert np.isclose(q["PAIR"][0, 0], -1) and q["PAIR"][2, 0] == 0          # the one-token term: blocks 0 and 1 only
        import itertools; g = np.random.default_rng(0); q = np.sort(g.exponential(1, (28, 4)), 1)[:, ::-1]; x = solve(q); best = q[r28, x].sum()                                                                           # no swap of two or one blocks improves the solution
        for i, j in itertools.combinations(range(28), 2):
            for a, b in itertools.product(range(4), repeat=2):
                y = x.copy(); y[i], y[j] = a, b
                if S.used(full(y)) <= S.CAP: assert q[r28, y].sum() >= best - 1e-12
        print("tables.py selftest PASS")
