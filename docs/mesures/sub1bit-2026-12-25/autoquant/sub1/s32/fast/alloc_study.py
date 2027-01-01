"""What cheaper prices do to the S1, S3 and S3ROB tables. Stored arrays only (train price windows). usage: python -I alloc_study.py"""
import sys, json, numpy as np
from pathlib import Path
R = Path.home() / "llvq-sub1bit-runs"; K = R / "agent2-2026-12-31/AutoQuant-S3x-Claude/S3x-Claude"; sys.path.insert(0, str(K)); sys.dont_write_bytecode = True
import robust as rb, allocate as al
cfg, k, l, b = al.read(R / "autoquant/sub1"); M2 = R / "theory10/derive2/M2"; cap = cfg["cap_bits"] - cfg["fixed_bits"]; h = np.ones(84, int); rows = np.arange(84)
rep = np.column_stack([np.load(M2 / f)["REP_LR_V"].reshape(84, 4) for f in ("lr_16_4.npz", "lr2.npz")]); kind = rows % 3; ok = b >= 0
def score(S, lw=l.mean(1), rw=rep.mean(1)): return {"S1": S, "S3": al.predict(S, lw)["S3"], "REP": al.predict(S, rw)["S3"]}
def rob(P):
    """robust.robust, with its last assertion at 1e-5 (HiGHS returns 1e-6 off on some redrawn prices and the kit then stops); the budget is still exact"""
    G, opt, _ = rb.normalize(P, b, cap, h); i, j = np.where(ok); n = len(i); LC, Bn = rb.LinearConstraint, rb.Bounds
    r = rb.milp(np.r_[np.zeros(n), -1.], integrality=np.r_[np.ones(n), 0], bounds=Bn(np.zeros(n + 1), np.ones(n + 1)), options=dict(mip_rel_gap=1e-7, time_limit=90.),
                constraints=[LC(np.column_stack(((rows[:, None] == i).astype(float), np.zeros(84))), 1., 1.), LC(np.r_[b[i, j], 0.], -np.inf, cap), LC(np.vstack([np.r_[g[i, j], -1.] for g in G.values()]), 0., np.inf)])
    assert r.success, r.message
    m = r.x[:-1] > .5; assert np.array_equal(i[m], rows); x = j[m]; assert b[rows, x].sum() <= cap and abs(-r.fun - min(rb.fractions(G, x).values())) < 1e-5
    return x, opt
def tables(S, **kw): x, opt = rob(score(S, **kw)); return dict(S1=opt["S1"], S3=opt["S3"], S3ROB=x)
S0 = k.mean(2); P0 = score(S0); T0 = tables(S0); G0 = rb.normalize(P0, b, cap, h)[0]
for n, f in (("S1", R / "autoquant/sub1/prices/alloc_S1.json"), ("S3", R / "autoquant/sub1/prices/alloc_S3.json"), ("S3ROB", K / "candidates/S3_ROBUST.json")): assert al.table(T0[n], cfg) == json.loads(f.read_text()), n
print("stored tables S1, S3, S3ROB reproduced from the stored prices")
val = dict(S1=lambda x: P0["S1"][rows, x].sum() / P0["S1"][rows, T0["S1"]].sum() - 1, S3=lambda x: P0["S3"][rows, x].sum() / P0["S3"][rows, T0["S3"]].sum() - 1,
           S3ROB=lambda x: min(rb.fractions(G0, T0["S3ROB"]).values()) - min(rb.fractions(G0, x).values()))
def report(name, sets):
    print(f"{name:58s}", end="")
    for n in T0:
        c = [int((t[n] != T0[n]).sum()) for t in sets]; v = [val[n](t[n]) for t in sets]
        print(f" | {n} {np.median(c):4.1f} [{min(c)}, {max(c)}] loss {np.median(v):.2%} max {max(v):.2%}", end="")
    print(flush=True)
if __name__ == "__main__":
    print("groups changed against the stored table: median [least, most]; loss under the stored 16-window prices: summed price for S1 and S3, points of the weakest gain fraction for S3ROB")
    rng = np.random.default_rng(0); N = 40
    report("16 windows redrawn with replacement, S1 cells only", [tables(np.where(ok, k[:, :, rng.integers(0, 16, 16)].mean(2), np.nan)) for _ in range(N)])
    for m in (12, 8, 4, 2): report(f"{m} of the 16 windows, S1 cells only", [tables(k[:, :, rng.choice(16, m, replace=False)].mean(2)) for _ in range(N)])
    report("the first 8 windows, S1 cells only", [tables(k[:, :, :8].mean(2))])
    # held out: tables chosen on 8 windows, against the tables chosen on the 8 others, both read on the 8 others
    d = []
    for _ in range(N):
        w = rng.permutation(16); A, B = (k[:, :, w[s]].mean(2) for s in (slice(8), slice(8, 16))); xa = al.optimize(A, b, cap, h); d.append((B[rows, h].sum() - B[rows, xa].sum()) / B[rows, h].sum())
    print(f"S1 gain over HAND read on the 8 windows not used: {np.median(d):.2%} [{min(d):.2%}, {max(d):.2%}]; chosen and read on all 16: {1 - P0['S1'][rows, T0['S1']].sum() / S0[rows, h].sum():.2%}")
    # fewer levels: the missing ones read on a line of log price against log bits (q+k has 3 levels, the others 4)
    lb, ls = np.log(np.where(ok, b, 1)), np.log(np.where(ok, S0, 1)); hi = np.where(kind == 0, 2, 3)
    def line(keep):
        S = np.where(ok, S0, np.nan)
        for i in range(84):
            kp = keep[kind[i]]
            for j in range(hi[i] + 1):
                if j not in kp:
                    n = sorted(kp, key=lambda a: abs(a - j)); n = sorted(kp)[:2] if len(kp) == 2 else sorted(n[:2]); f = (lb[i, j] - lb[i, n[0]]) / (lb[i, n[1]] - lb[i, n[0]]); S[i, j] = np.exp(ls[i, n[0]] + f * (ls[i, n[1]] - ls[i, n[0]]))
        e = np.abs(S / S0 - 1)[ok]; return S, f"error median {np.median(e[e > 1e-12]) if (e > 1e-12).any() else 0:.1%} max {e.max():.1%}"
    for name, keep in (("ends and hand (v+o, MLP lose level 2)", ((0, 1, 2), (0, 1, 3), (0, 1, 3))), ("ends only, hand read on the line", ((0, 2), (0, 3), (0, 3))), ("hand and top", ((1, 2), (1, 3), (1, 3))), ("hand and bottom", ((0, 1), (0, 1), (0, 1))), ("q+k hand and bottom, the rest whole", ((0, 1), (0, 1, 2, 3), (0, 1, 2, 3))), ("q+k hand and bottom, the rest ends and hand", ((0, 1), (0, 1, 3), (0, 1, 3)))):
        S, e = line(keep); report(f"{name}; {e}", [tables(S)])
    # one shape a kind: only the hand level is measured in every block, the ratios to it are the kind's median over a few blocks
    for bl in ((0, 5, 12, 20, 27), tuple(range(28))):
        S = np.where(ok, S0, np.nan)
        for q in range(3):
            i = [3 * L + q for L in bl]; r = np.median(S0[i] / S0[i, 1][:, None], 0); S[kind == q] = S0[kind == q, 1][:, None] * r
        e = np.abs(S / S0 - 1)[ok]; report(f"hand only, curve of the kind from {len(bl)} blocks; error median {np.median(e):.1%} max {e.max():.1%}", [tables(np.where(ok, S, np.nan))])
    print("levels used (counts 0..3)", {n: {q: np.bincount(T0[n][kind == i], minlength=4).tolist() for i, q in enumerate(("qk", "vo", "mlp"))} for n in T0})
