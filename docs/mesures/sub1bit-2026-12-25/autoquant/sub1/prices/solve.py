"""Prices from the measured arrays, exact knapsack, allocations. CPU. usage: solve.py gates | alloc | sens"""
import json, sys, csv, itertools, hashlib, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
P = Path(__file__).resolve().parent; SUB = P.parent; sys.path.insert(0, str(SUB / "design")); sys.dont_write_bytecode = True; import check_account as CA
O = json.loads((SUB / "design/options.json").read_text()); CAP, FIXED, UNIT = O["cap_bits"], O["fixed_bits"], O["unit_bits"]
KINDS = ("qk", "vo", "mlp"); G = [(L, g) for L in range(28) for g in KINDS]; NL = np.array([len(O["levels"][g]) for _, g in G]); HL = np.array([[c["hand"] for c in O["levels"][g]].index(True) for _, g in G])
SIZE = np.full((84, 4), -1, np.int64)
for i, (L, g) in enumerate(G):
    for j, c in enumerate(O["levels"][g]): SIZE[i, j] = c["bits_blocks_0_2" if L < 3 else "bits_blocks_3_27"]
def knap(price, size, nl, cap, home, unit=UNIT):
    """least summed price under sum(size) <= cap, exact; a second key, the summed distance in levels to `home`, breaks ties exactly. Returns the levels."""
    n = len(nl); lo = np.array([size[i, :nl[i]].min() for i in range(n)]); room = int(cap - lo.sum()); assert room >= 0
    d = [(size[i, :nl[i]] - lo[i]) for i in range(n)]; assert all((x % unit == 0).all() for x in d); d = [x // unit for x in d]; C = room // unit
    f = np.zeros(C + 1); t = np.zeros(C + 1, np.int32); pick = np.zeros((n, C + 1), np.int8)             # f[c]: best with at most c units
    for i in range(n):
        F = np.full(C + 1, np.inf); Tt = np.full(C + 1, 10**9, np.int32); pk = pick[i]
        for j in range(nl[i]):
            c = int(d[i][j])
            if c > C: continue
            a = np.full(C + 1, np.inf); b = np.full(C + 1, 10**9, np.int32); a[c:] = f[:C + 1 - c] + price[i, j]; b[c:] = t[:C + 1 - c] + abs(j - int(home[i]))
            w = (a < F) | ((a == F) & (b < Tt)); F[w], Tt[w], pk[w] = a[w], b[w], j
        f, t = F, Tt
    c, x = C, np.zeros(n, int)
    for i in range(n - 1, -1, -1): x[i] = pick[i, c]; c -= int(d[i][x[i]])
    return x
rows = np.arange(84); used = lambda x: int(SIZE[rows, x].sum()) + FIXED
def table(x):
    lv = lambda L, k: O["levels"][KINDS[k]][x[3 * L + k]]["level"]
    return [dict(q=lv(L, 0)[0], k=lv(L, 0)[1], c=lv(L, 1), n=lv(L, 2)) for L in range(28)]
def account(t): return CA.total([dict(qk=(r["q"], r["k"]), vo=r["c"], mlp=r["n"]) for r in t])
def gates():
    r = dict(hand_account=account(table(HL)), hand_used=used(HL)); assert r["hand_account"] == r["hand_used"] == CAP == 427198208
    x = knap(np.ones((84, 4)), SIZE, NL, CAP - FIXED, HL); r["equal_prices_levels_are_HAND"] = bool((x == HL).all()); r["equal_prices_account"] = account(table(x)); assert r["equal_prices_levels_are_HAND"] and r["equal_prices_account"] == CAP
    rng = np.random.default_rng(1); bad = 0
    for q in range(200):
        ix = np.sort(rng.choice(84, 6, replace=False)); pr = np.sort(rng.exponential(1, (6, 4)), 1)[:, ::-1]; pr = np.round(pr, 1) if q % 2 else pr      # odd draws have ties
        s, nl, h = SIZE[ix], NL[ix], HL[ix]; cap = int(s[np.arange(6), h].sum())
        best = min((round(sum(pr[i, c[i]] for i in range(6)), 9), sum(abs(c[i] - h[i]) for i in range(6))) for c in itertools.product(*[range(k) for k in nl]) if sum(s[i, c[i]] for i in range(6)) <= cap)
        x = knap(pr, s, nl, cap, h); got = round(float(pr[np.arange(6), x].sum()), 9); assert int(s[np.arange(6), x].sum()) <= cap
        bad += got != best[0] if q % 2 else (got, int(abs(x - h).sum())) != best
    r["toy_6_groups"] = dict(draws=200, disagreements=int(bad)); assert bad == 0; (P / "solver_gates.json").write_text(json.dumps(r, indent=1)); print(r)
def load():
    K = np.full((84, 4, 16), np.nan)
    for L in range(28):
        for m in ("attn", "mlp"):
            z = np.load(P / f"blocks/{m}_{L:02d}.npz")
            for i, (l, g) in enumerate(G):
                if l == L and (g == "mlp") == (m == "mlp"):
                    for j in range(NL[i]): K[i, j] = z[f"{g}{j}"]; assert int(z[f"bits_{g}{j}"]) == SIZE[i, j]
    a, b = (np.load(P / f"tmp/c0_{m}.npy") for m in ("attn", "mlp")); assert np.allclose(a, b, atol=1e-6)
    return K, a, np.load(P / "R.npz")["R"].mean(2).ravel(), np.load(P / "L.npz")["L"].mean(2).ravel()
def prices(S, R, L_):
    out, fl = dict(S1=S), {}
    for n, r in (("S2", R), ("S3", L_)):
        w = np.maximum(r, .01 * np.median(r)); fl[n] = [int((r <= 0).sum()), int((r < .01 * np.median(r)).sum())]; out[n] = S * (w / S[rows, HL])[:, None]
    return out, fl
def describe(x, p):
    own = float(p[rows, x].sum()); h = float(p[rows, HL].sum()); y = x.reshape(28, 3)
    return dict(bits=used(x), unused_bits=CAP - used(x), groups_moved=int((x != HL).sum()), moved_by_kind={k: int((y[:, i] != HL.reshape(28, 3)[:, i]).sum()) for i, k in enumerate(KINDS)}, predicted=own, predicted_hand=h, change=own / h - 1,
                qk=[O["levels"]["qk"][j]["level"] for j in y[:, 0]], vo=[O["levels"]["vo"][j]["level"] for j in y[:, 1]], mlp=[O["levels"]["mlp"][j]["level"] for j in y[:, 2]],
                Mbit_against_hand_by_7_blocks=[round(float(sum(SIZE[3 * L + k, y[L, k]] - SIZE[3 * L + k, HL[3 * L + k]] for L in range(a, a + 7) for k in range(3))) / 1e6, 2) for a in (0, 7, 14, 21)])
def control(x):
    rng = np.random.default_rng(0)
    for draw in range(1, 1000):                                                 # draw 1 is the sealed one; a later one only if it bills over the cap
        y = x.reshape(28, 3).copy()
        for k in range(3): y[:, k] = y[rng.permutation(28), k]
        if used(y.ravel()) <= CAP: return y.ravel(), draw
    rng = np.random.default_rng(0); y = x.reshape(28, 3).copy()                 # no draw fits: v+o permuted inside blocks 0-2 and inside 3-27, same bits exactly
    for k in (0, 2): y[:, k] = y[rng.permutation(28), k]
    y[:, 1] = y[np.r_[rng.permutation(3), 3 + rng.permutation(25)], 1]; return y.ravel(), "v+o within 0-2 and 3-27"
def alloc():
    K, c0, R, L_ = load(); S = K.mean(2); pr, fl = prices(S, R, L_); np.savez(P / "s1.npz", kl=K, c0=c0, size=SIZE, levels=NL, hand=HL)
    with open(P / "s1.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["block", "group", "level", "hand", "bits", "kl", "kl_se"]); [w.writerow([L, g, "/".join(map(str, np.atleast_1d(O["levels"][g][j]["level"]))), int(j == HL[i]), SIZE[i, j], f"{S[i, j]:.7f}", f"{K[i, j].std(ddof=1) / 4:.7f}"]) for i, (L, g) in enumerate(G) for j in range(NL[i])]
    X = {n: knap(np.nan_to_num(p, nan=0), SIZE, NL, CAP - FIXED, HL) for n, p in pr.items()}; X["X"], draw = control(X["S2"]); res = dict(floors=fl, control_draw=draw)
    for n, x in X.items():
        t = table(x); assert account(t) == used(x) <= CAP, (n, account(t), used(x))
        res[n] = describe(x, pr["S2" if n == "X" else n])
    viol = [(G[i], j) for i in range(84) for j in range(NL[i] - 1) if S[i, j + 1] >= S[i, j]]; h = S[rows, HL]; sp = lambda a, b: round(float(spearmanr(a, b)[0]), 3); kd = np.array([g for _, g in G])
    res |= dict(c0=float(c0.mean()), violations=[f"{L} {g} level {j}->{j + 1}" for (L, g), j in viol], diff={f"{a}/{b}": int((X[a] != X[b]).sum()) for a, b in itertools.combinations(X, 2)},
                rank=dict(R_vs_S1=sp(R, h), L_vs_R=sp(L_, R), L_vs_S1=sp(L_, h)) | {f"{n} inside {k}": sp(a[kd == k], b[kd == k]) for k in KINDS for n, a, b in (("R_vs_S1", R, h), ("L_vs_R", L_, R))},
                sums=dict(S1=float(h.sum()), R=float(R.sum()), L=float(L_.sum())), share_by_kind={n: {k: round(float(v[kd == k].sum() / v.sum()), 3) for k in KINDS} for n, v in (("S1", h), ("R", R), ("L", L_))})
    old = {}
    for n, r in ((1128, "crible/q06-bpw0.75"), (2280, "crible/q06-bpw1.5")):
        for tag in ("", "-first-restored"):
            f = P.parents[2] / (r + tag) / "map.csv"
            if f.exists():
                m = {int(x["block"]): (float(x["kl"]), int(x["kept"])) for x in csv.DictReader(open(f)) if x["group"] == "mlp" and x["candidate"] == "neurons" and x["kind"] == "coded"}
                j = [c["level"] for c in O["levels"]["mlp"]].index(n); b = sorted(m); assert all(m[l][1] == n for l in b); old[f"{n}{tag}"] = dict(blocks=len(b), rho=sp([m[l][0] for l in b], [S[3 * l + 2, j] for l in b]), ratio_of_sums=float(sum(S[3 * l + 2, j] for l in b) / sum(m[l][0] for l in b)))
    for n, x in X.items(): f = P / f"alloc_{n}.json"; assert not f.exists(), "allocations are written once"; f.write_text(json.dumps(table(x), indent=0))
    res["old_maps"] = old; (P / "summary.json").write_text(json.dumps(res, indent=1)); (P / "ALLOCATIONS.sha256").write_text("".join(f"{hashlib.sha256((P / f'alloc_{n}.json').read_bytes()).hexdigest()}  alloc_{n}.json\n" for n in X)); print(json.dumps(res, indent=1))
def sens():
    """what the constant part of the KL (the stored first position itself) does to the allocations. Reported only, never an arm."""
    K, c0, R, L_ = load(); a, _ = prices(K.mean(2), R, L_); b, _ = prices(K.mean(2) - c0.mean(), R, L_); q = lambda p: knap(np.nan_to_num(p), SIZE, NL, CAP - FIXED, HL); r = {}
    for n in a: x, y = q(a[n]), q(b[n]); r[n] = dict(groups_changed=int((x != y).sum()), own_score_of_sealed_under_other=float(b[n][rows, x].sum()), own_score_of_other=float(b[n][rows, y].sum()), hand=float(b[n][rows, HL].sum()))
    rng = np.random.default_rng(3); B = {n: [] for n in a}; Rw, Lw = (np.load(P / f"{m}.npz")[m].reshape(84, 16) for m in "RL"); base = {n: q(p) for n, p in a.items()}
    for _ in range(20):
        w = rng.integers(0, 16, 16); p, _ = prices(K[:, :, w].mean(2), Rw[:, w].mean(1), Lw[:, w].mean(1)); [B[n].append(int((q(p[n]) != base[n]).sum())) for n in p]
    r["groups_changed_by_resampling_the_16_windows"] = {n: [min(v), float(np.median(v)), max(v)] for n, v in B.items()}; (P / "sensitivity.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
{"gates": gates, "alloc": alloc, "sens": sens}[sys.argv[1]]()
