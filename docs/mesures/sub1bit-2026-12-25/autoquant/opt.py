"""The optimizer. It sees a table and nothing else: opaque rows, served bytes per option, measured price arrays, a mask of allowed options,
a byte budget. No file is read here, no name, no order, no shape. Row order is a seeded shuffle made by the caller."""
import numpy as np
INF = float("inf")

def solve(price, size, budget, ok, tol, force=None):
    """exact multiple-choice knapsack: one option a row, bytes in [budget - tol, budget], least total price. price, size, ok: rows x options."""
    n, m = price.shape; ok = ok.copy()
    if force is not None: r, o = force; keep = ok[r, o]; ok[r] = False; ok[r, o] = keep
    if not ok.any(1).all(): return None
    lo = np.where(ok, size, np.iinfo(np.int64).max).min(1); d = np.where(ok, size - lo[:, None], 0); u = int(np.gcd.reduce(d.ravel())) or 1; cap = int(budget - lo.sum())
    if cap < 0: return None
    cap //= u; d = d // u; f = np.full(cap + 1, INF); f[0] = 0.; pick = np.zeros((n, cap + 1), np.int8)
    for r in range(n):
        g = np.full(cap + 1, INF); p = np.zeros(cap + 1, np.int8)
        for o in range(m):
            if not ok[r, o] or d[r, o] > cap: continue
            c = d[r, o]; t = np.full(cap + 1, INF); t[c:] = f[:cap + 1 - c] + price[r, o]; b = t < g; g[b] = t[b]; p[b] = o
        f = g; pick[r] = p
    first = max(0, int(np.ceil((budget - tol - lo.sum()) / u))); c = first + int(np.argmin(f[first:])) if first <= cap else 0
    if first > cap or not np.isfinite(f[c]): return None
    v = float(f[c]); x = np.zeros(n, np.int64)
    for r in range(n - 1, -1, -1): x[r] = pick[r, c]; c -= d[r, x[r]]
    return dict(x=x, value=v)

def random_fill(size, budget, ok, tol, seed):
    """a random allocation inside the same byte window: random upgrades in random order"""
    rng = np.random.default_rng(seed); n, m = size.shape; lo = np.where(ok, size, np.iinfo(np.int64).max).argmin(1); a = np.arange(n)
    for _ in range(10000):
        x = lo.copy(); tot = int(size[a, x].sum()); al = [(r, o) for r in range(n) for o in range(m) if ok[r, o] and o != lo[r]]
        for j in rng.permutation(len(al)):
            r, o = al[j]; s = tot + int(size[r, o] - size[r, x[r]])
            if s <= budget and size[r, o] > size[r, x[r]]: x[r] = o; tot = s
        if tot >= budget - tol: return x
    raise ValueError("no random allocation in the byte window")

def forced(prices, size, budget, ok, tol):
    """prices: windows x rows x options. For every alternative option: V*(forced) - V*, its standard error over windows, and the forced allocation.
    Exact, by a forward table f[r][c] (best price of rows < r using c units) and a backward table g[r][c] (best price of rows >= r started at c units,
    ending inside the byte window)."""
    mean = prices.mean(0); base = solve(mean, size, budget, ok, tol); n, m = size.shape; a = np.arange(n); w = len(prices); out = []; vb = prices[:, a, base["x"]].sum(1)
    lo = np.where(ok, size, np.iinfo(np.int64).max).min(1); d = np.where(ok, size - lo[:, None], 0); u = int(np.gcd.reduce(d.ravel())) or 1; cap = int(budget - lo.sum()) // u; d = d // u; first = max(0, int(np.ceil((budget - tol - lo.sum()) / u)))
    f = np.full((n + 1, cap + 1), INF); f[0, 0] = 0.; pf = np.zeros((n, cap + 1), np.int8); g = np.full((n + 1, cap + 1), INF); g[n, first:] = 0.; pg = np.zeros((n, cap + 1), np.int8)
    def step(src, dst, pick, r, fwd):
        for o in range(m):
            c = d[r, o]
            if not ok[r, o] or c > cap: continue
            i, j = (slice(0, cap + 1 - c), slice(c, cap + 1)) if fwd else (slice(c, cap + 1), slice(0, cap + 1 - c)); t = src[i] + mean[r, o]; b = t < dst[j]; dst[j][b] = t[b]; pick[j][b] = o
    for r in range(n): step(f[r], f[r + 1], pf[r], r, True)
    for r in range(n - 1, -1, -1): step(g[r + 1], g[r], pg[r], r, False)
    for r in range(n):
        for o in range(m):
            if o == base["x"][r] or not ok[r, o]: continue
            c = d[r, o]; t = f[r, :cap + 1 - c] + g[r + 1, c:] if c <= cap else np.array([INF]); k = int(t.argmin())
            if not np.isfinite(t[k]): out.append(dict(row=r, option=o, delta=INF, se=0., x=None)); continue
            x = np.zeros(n, np.int64); x[r] = o; q = k
            for i in range(r - 1, -1, -1): x[i] = pf[i, q]; q -= d[i, x[i]]
            q = k + c
            for i in range(r + 1, n): x[i] = pg[i, q]; q += d[i, x[i]]
            dw = prices[:, a, x].sum(1) - vb; out.append(dict(row=r, option=o, delta=float(dw.mean()), se=float(dw.std(ddof=1) / np.sqrt(w)), x=x))
    return base, out

def ambiguous_forced(out, z, cap):
    """rule A: the forced re-solve costs less than z standard errors"""
    c = [e for e in out if e["x"] is not None and e["delta"] < z * e["se"]]; return sorted(c, key=lambda e: e["delta"] / max(e["se"], 1e-30))[:cap], len(c)

def ambiguous_multiplier(prices, size, base, ok, budget, z, cap, out):
    """rule B: one price of a byte lam, taken from the optimum by a small change of budget; gap of the penalised prices under z standard errors"""
    mean = prices.mean(0); x = base["x"]; a = np.arange(len(size)); up = [(mean[r, x[r]] - mean[r, o]) / (size[r, o] - size[r, x[r]]) for r in a for o in range(size.shape[1]) if ok[r, o] and size[r, o] > size[r, x[r]]]
    dn = [(mean[r, o] - mean[r, x[r]]) / (size[r, x[r]] - size[r, o]) for r in a for o in range(size.shape[1]) if ok[r, o] and size[r, o] < size[r, x[r]]]
    lam = max(0., (max(up, default=0.) + min(dn, default=0.)) / 2) if up and dn else 0.; ix = {(e["row"], e["option"]): e for e in out}; c = []
    for r in a:
        for o in range(size.shape[1]):
            if o == x[r] or not ok[r, o]: continue
            g = prices[:, r, o] - prices[:, r, x[r]]; gap = g.mean() + lam * float(size[r, o] - size[r, x[r]]); se = g.std(ddof=1) / np.sqrt(len(g))
            if abs(gap) < z * se and ix[(r, o)]["x"] is not None: c.append((abs(gap) / max(se, 1e-30), ix[(r, o)]))
    c.sort(key=lambda e: e[0]); return [e for _, e in c][:cap], len(c), lam

def corrected(prices, cand, residual):
    """prices with the candidates' non-additive residual (measured or predicted change minus the additive one) charged to the forced option"""
    p = prices.mean(0).copy()
    for e, r in zip(cand, residual): p[e["row"], e["option"]] += r
    return p
