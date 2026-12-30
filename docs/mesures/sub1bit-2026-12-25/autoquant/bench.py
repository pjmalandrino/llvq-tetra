"""GPU stages. usage: bench.py dev | price <draw> | decide <draw> | hand <draw> | pilot <draw>
dev: checks on 4 train windows, no evaluation text. price: S1, S2, S3 on SELECT. decide: allocations of every arm, hybrids on SELECT / CHECK, then hashed.
hand: the transposed hand-made pattern, read from HISTORICAL.md only once DECISIONS.json is hashed. pilot: every allocation on PILOT and on ARC questions."""
from harness import *
import account as A, opt
MODE, DR = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0; DEV = os.environ.get("DEV", "mps"); BS = 4; Z, CAP, NRAND = 2., 24, 8; RID = np.random.default_rng(20261230).permutation(M)      # opaque row -> matrix
BUD = json.loads((AQ / "budgets.json").read_text())["budgets"]; LED = D_ / f"ledger{DR}.json"; OUT = D_ / f"run{DR}"; OUT.mkdir(exist_ok=True)
if MODE in ("price", "decide", "hand", "pilot"):
    import re; st = (AQ / "SEAL.sha256").read_text()
    for f in ("LINES.md", "PREDICT.md", "harness.py", "account.py", "encode.py", "opt.py", "bench.py", "budgets.json", "lots.json"): assert sha(AQ / f) in st, f"{f} is not sealed"
    assert json.loads((AQ / "lots.json").read_text()) == json.loads(json.dumps(lot_record())), "lots changed"
sync = (lambda: torch.mps.synchronize()) if DEV == "mps" else (lambda: None); PEAK = [0.]
def mem():
    import resource; PEAK[0] = max(PEAK[0], (torch.mps.driver_allocated_memory() if DEV == "mps" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e9)
class clock:
    def __init__(s, k): s.k = k
    def __enter__(s): sync(); PEAK[0] = 0.; s.a = time.perf_counter()
    def __exit__(s, *e):
        sync(); mem(); L = json.loads(LED.read_text()) if LED.exists() else {}; L[s.k] = dict(seconds=time.perf_counter() - s.a, peak_GB=PEAK[0], date=date()); LED.write_text(json.dumps(L, indent=1)); say(s.k, L[s.k])
T_ = lambda X: torch.from_numpy(X).to(DEV)
def batches(X, bs=BS): return [(i, T_(X[i:i + bs])) for i in range(0, len(X), bs)]
def grp(k): return [MI[(k // 2, t)] for t in (("q", "k", "v", "o") if k % 2 == 0 else ("gate", "up", "down"))]
@torch.no_grad()
def clean(net, X):
    h = net.embed(X); H = [h]
    for k in range(2 * NL): h = h + net.group(k, h, net.W[k // 2]); H.append(h)
    return H, net.logp(h)
@torch.no_grad()
def measure(net, X, Ws, bs=BS):
    """assembled models, all blocks coded, nothing restored: models x windows x 3"""
    R = np.zeros((len(Ws), len(X), 3))
    for i, x in batches(X, bs):
        lp = net.logp(net.tail(net.embed(x), net.W))
        for j, W in enumerate(Ws): R[j, i:i + len(x)] = net.read(net.tail(net.embed(x), W() if callable(W) else W), lp, x).cpu().double().numpy()
        mem()
    return R
@torch.no_grad()
def singles(net, O, X, keys):
    """S1: the original with ONE matrix coded, restarted at its own group. keys x M x windows, KL"""
    R = np.zeros((len(keys), M, len(X)))
    for i, x in batches(X):
        H, lp = clean(net, x)
        for a, key in enumerate(keys):
            for m, (l, t) in enumerate(MATS):
                w = dict(net.W[l]); w[t] = O[key][l][t]; k = 2 * l + (t in ("gate", "up", "down")); h = H[k] + net.group(k, H[k], w)
                if k % 2 == 0: h = h + net.mlp(l, h, w)
                R[a, m, i:i + len(x)] = net.read(net.tail(h, net.W, l + 1), lp, x)[:, 0].cpu().double().numpy()
        mem(); say("singles, windows", i + len(x))
    return R
def slopes_anchor(net, O, X, keys):
    """S2: gradient at the assembled all-T model times (int4 - T), window by window: keys x M x windows"""
    R = np.zeros((len(keys), M, len(X))); W = [{t: O["T"][l][t].clone().requires_grad_(True) for t in TY} for l in range(NL)]; fl = [W[l][t] for l, t in MATS]
    for i, x in batches(X, 1):
        with torch.no_grad(): lp = net.logp(net.tail(net.embed(x), net.W))
        kl = net.read(net.tail(net.embed(x), W), lp, x)[0, 0]; g = torch.autograd.grad(kl, fl)
        with torch.no_grad():
            for a, key in enumerate(keys): R[a, :, i] = torch.stack([(g[m] * (O[key][l][t] - O["T"][l][t])).sum() for m, (l, t) in enumerate(MATS)]).cpu().double().numpy()
        mem(); del g, kl
    return R
@torch.no_grad()
def fitmaps(net, W, X):
    """clean map of every group: ridge of the coded group's clean error on the original's clean answer; position 0 left out"""
    G = [np.zeros((DM, DM)) for _ in range(2 * NL)]; E = [np.zeros((DM, DM)) for _ in range(2 * NL)]
    for i, x in batches(X):
        H, _ = clean(net, x)
        for k in range(2 * NL): g = (H[k + 1] - H[k])[:, 1:].reshape(-1, DM); e = net.group(k, H[k], W[k // 2])[:, 1:].reshape(-1, DM) - g; G[k] += (g.T @ g).cpu().double().numpy(); E[k] += (g.T @ e).cpu().double().numpy()
    return [T_(np.linalg.solve(G[k] + .01 * np.trace(G[k]) / DM * np.eye(DM), E[k]).astype(np.float32)) for k in range(2 * NL)]
def lost(dG, Ak): y = dG @ Ak; return torch.cat([torch.zeros_like(y[:, :1]), y[:, 1:]], 1)
def slopes_map(net, O, X, keys, Am):
    """S3: the same slopes at the coded model ESTIMATED from clean passes and the clean map; the coded model is never assembled"""
    R = np.zeros((len(keys), M, len(X)))
    for i, x in batches(X, 2):
        H, lp = clean(net, x); t = torch.zeros(len(keys), M, len(x), device=DEV, requires_grad=True); h = H[0]
        for k in range(2 * NL):
            l = k // 2; w0 = O["T"][l]
            with torch.no_grad():
                c0 = net.group(k, H[k], w0); D = [(a, m, net.group(k, H[k], {**w0, MATS[m][1]: O[key][l][MATS[m][1]]}) - c0) for a, key in enumerate(keys) for m in grp(k)]
            dG = net.group(k, h, net.W[l]) - (H[k + 1] - H[k]); y = c0 + dG + lost(dG, Am[k])
            for a, m, d in D: y = y + t[a, m].view(-1, 1, 1) * d
            h = h + y
        g = torch.autograd.grad(net.read(h, lp, x)[:, 0].sum(), t)[0]; R[:, :, i:i + len(x)] = g.cpu().double().numpy(); mem(); del g, h, H, D
    return R
@torch.no_grad()
def law(net, O, w, X, xs, Am):
    """S5: KL of whole allocations predicted by the clean-map propagation: allocations x windows"""
    R = np.zeros((len(xs), len(X)))
    for i, x in batches(X):
        H, lp = clean(net, x); cache = {}
        for j, al in enumerate(xs):
            h = H[0]
            for k in range(2 * NL):
                l = k // 2; key = (k, tuple(int(al[m]) for m in grp(k)))
                if key not in cache: cache[key] = net.group(k, H[k], {MATS[m][1]: (O["T"] if al[m] == 0 else O[w])[l][MATS[m][1]] for m in grp(k)})
                dG = net.group(k, h, net.W[l]) - (H[k + 1] - H[k]); h = h + cache[key] + dG + lost(dG, Am[k])
            R[j, i:i + len(x)] = net.read(h, lp, x)[:, 0].cpu().double().numpy()
        mem(); del cache, H
    return R
# ------------------------------------------------------------------ ARC, a secondary reading that selects nothing
def arc_prompts(n=300):
    from tokenizers import Tokenizer; import pyarrow.parquet as pq
    tok = Tokenizer.from_file(str(SN / "tokenizer.json")); L = [tok.encode(" " + c).ids for c in "ABCD"]; assert all(len(a) == 1 for a in L)
    rows = [r for r in pq.read_table(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/test-*.parquet"))[0]).to_pylist() if r["choices"]["label"] == ["A", "B", "C", "D"]]
    p = np.random.default_rng(20261229).permutation(len(rows))[:n]; return [a[0] for a in L], [(tok.encode("Question: " + rows[i]["question"] + "\n" + "\n".join(f"{c}. {s}" for c, s in zip("ABCD", rows[i]["choices"]["text"])) + "\nAnswer:").ids, "ABCD".index(rows[i]["answerKey"])) for i in p]
@torch.no_grad()
def arc(net, W, P, LET, bs=32):
    od = np.argsort([len(p[0]) for p in P], kind="stable"); R = np.zeros((len(P), 4))
    for i in range(0, len(P), bs):
        b = od[i:i + bs]; n = [len(P[j][0]) for j in b]; X = torch.zeros(len(b), max(n), dtype=torch.long)
        for r, j in enumerate(b): X[r, :n[r]] = torch.tensor(P[j][0])
        h = net.rms(net.tail(net.embed(X.to(DEV)), W), net.FN); R[b] = (h[torch.arange(len(b)), torch.tensor(n) - 1] @ net.E[LET].T).log_softmax(-1).cpu().double().numpy()
    return R
def arc_kl(z0, z): return (np.exp(z0) * (z0 - z)).sum(-1)
# ------------------------------------------------------------------ the optimizer's view of the problem
def view(P, w, cat): return P[w][:, RID], A.BYTES[RID], A.allowed(cat)[RID]          # windows x rows x options, bytes, mask
def back(x): y = np.zeros(M, np.int64); y[RID] = x; return y
def key(x, w): return hashlib.sha256(np.asarray(x, np.int8).tobytes() + (w.encode() if np.any(x) else b"")).hexdigest()[:16]
def hybrid(net, O, w, P, cat, B, tol, rule, how, Am, XS, XC, log):
    pr, size, ok = view(P, w, cat); base, fo = opt.forced(pr, size, B, ok, tol)
    if rule == "A": cand, nfl = opt.ambiguous_forced(fo, Z, CAP); lam = None
    else: cand, nfl, lam = opt.ambiguous_multiplier(pr, size, base, ok, B, Z, CAP, fo)
    xs = [back(base["x"])] + [back(e["x"]) for e in cand]; D = lambda X, L: law(net, O, w, X, L, Am) if how == "law" else measure(net, X, [(lambda y=y: assemble(O, y, w)) for y in L])[:, :, 0]
    if cand:
        R = D(XS, xs).mean(1); res = [R[1 + j] - R[0] - e["delta"] for j, e in enumerate(cand)]; new = opt.solve(opt.corrected(pr, cand, res), size, B, ok, tol); x1 = back(new["x"]); C = D(XC, [xs[0], x1]); d = C[1] - C[0]; se = d.std(ddof=1) / np.sqrt(len(d)); take = bool(d.mean() < 0)
    else: x1, res, d, se, take = xs[0], [], np.zeros(1), 0., False
    log[f"{cat}/{rule}/{how}"] = dict(flagged=nfl, evaluated=len(cand), lam=lam, rows=[e["row"] for e in cand], residual=[float(r) for r in res], changed=int((x1 != xs[0]).sum()), check_gain=float(d.mean()), check_se=float(se), accepted=take); return x1 if take else xs[0]
def main():
    net = Net(DEV); say(MODE, "device", DEV)
    with clock(f"load_options_{MODE}"): O = load_options(DR, DEV) if MODE != "dev" or optfile(0, NL - 1).exists() else None
    W0T = [{t: O["T"][l][t] for t in TY} for l in range(NL)]
    if MODE == "price":
        XS = lot("SELECT")
        with clock("S2_gradient"): s2 = slopes_anchor(net, O, XS, ("r", "g"))
        with clock("S3_fit"): Am = fitmaps(net, W0T, lot("FIT"))
        torch.save([a.cpu() for a in Am], OUT / "maps.pt")
        with clock("S3_pass"): s3 = slopes_map(net, O, XS, ("r", "g"), Am)
        with clock("S1_singles_T_and_round"): a = singles(net, O, XS, ("T", "r"))
        with clock("S1_singles_gptq"): b = singles(net, O, XS, ("g",))
        np.savez(OUT / "prices.npz", s1=np.concatenate([a, b]), s2=s2, s3=s3)
    if MODE == "decide":
        z = np.load(OUT / "prices.npz"); Am = [a.to(DEV) for a in torch.load(OUT / "maps.pt")]; XS, XC = lot("SELECT"), lot("CHECK"); AL = {}; log = {}; tab = lambda s: s.transpose(1, 0)
        P = {"S1": {w: np.stack([tab(z["s1"][0]), tab(z["s1"][1 + i])], -1) for i, w in enumerate("rg")}, "S2": {w: np.stack([0 * tab(z["s2"][i]), tab(z["s2"][i])], -1) for i, w in enumerate("rg")}, "S3": {w: np.stack([0 * tab(z["s3"][i]), tab(z["s3"][i])], -1) for i, w in enumerate("rg")}}
        def put(name, x, w): AL[name] = dict(x=[int(v) for v in x], writer=w, bytes=A.total(x), key=key(x, w))
        put("ref/allT", np.zeros(M, int), "r"); put("ref/all4", np.ones(M, int), "r"); put("ref/all4", np.ones(M, int), "r"); put("ref/all4g", np.ones(M, int), "g")
        for cat in BUD:
            for bn, B in BUD[cat].items():
                Bv = B - A.FIXED; tol = B // 1000
                for w in "rg":
                    with clock(f"solve_{cat}_{bn}_{w}"):
                        for s in ("S1", "S2", "S3"):
                            pr, size, ok = view(P[s], w, cat); base, fo = opt.forced(pr, size, Bv, ok, tol); put(f"{cat}/{bn}/{w}/{s}", back(base["x"]), w); cA, nA = opt.ambiguous_forced(fo, Z, M); cB, nB, lam = opt.ambiguous_multiplier(pr, size, base, ok, Bv, Z, M, fo); a, b = {e["row"] for e in cA}, {e["row"] for e in cB}
                            log[f"flags/{cat}/{bn}/{w}/{s}"] = dict(A=nA, B=nB, both=len(a & b), lam=lam, infeasible=sum(e["x"] is None for e in fo), alternatives=len(fo), upgraded=int(base["x"].sum()))
                        for r in range(NRAND): put(f"{cat}/{bn}/{w}/random{r}", back(opt.random_fill(size, Bv, ok, tol, 1000 + r)), w)
            for rule in "AB":
                for how in ("law", "measured"):
                    with clock(f"hybrid_{cat}_{rule}_{how}"): x = hybrid(net, O, "r", P["S3"], cat, BUD[cat]["mid"] - A.FIXED, BUD[cat]["mid"] // 1000, rule, how, Am, XS, XC, log)
                    put(f"{cat}/mid/r/S5{'' if how == 'law' else 'm'}{rule}", x, "r")
        for n, a in AL.items():
            p = n.split("/")
            if p[0] in BUD: B = BUD[p[0]][p[1]]; assert B - B // 1000 <= a["bytes"] <= B and A.allowed(p[0])[np.arange(M), a["x"]].all(), n
        (OUT / "DECISIONS.json").write_text(json.dumps(dict(alloc=AL, log=log), indent=1)); (OUT / "DECISIONS.sha256").write_text(f"{sha(OUT / 'DECISIONS.json')}  DECISIONS.json  {date()}\n"); say("decisions hashed", len(AL))
    if MODE == "hand":
        h, d = (OUT / "DECISIONS.sha256").read_text().split()[0], sha(OUT / "DECISIONS.json"); assert h == d
        row = next(l for l in (AQ / "HISTORICAL.md").read_text().splitlines() if l.startswith("| int4 g128 at encoding")).split("|")[2]; ts = [s.strip() for s in row.split(",")]; assert all(t in TY for t in ts); x = np.array([int(t in ts) for _, t in MATS])
        (OUT / "HAND.json").write_text(json.dumps({f"hand/mid/{w}": dict(x=x.tolist(), writer=w, bytes=A.total(x), key=key(x, w), types=ts) for w in "rg"})); (OUT / "HAND.sha256").write_text(f"{sha(OUT / 'HAND.json')}  HAND.json  {date()}\n"); say("transposed recipe", ts, A.total(x))
    if MODE == "pilot":
        for f in ("DECISIONS", "HAND"): assert (OUT / f"{f}.sha256").read_text().split()[0] == sha(OUT / f"{f}.json")
        AL = json.loads((OUT / "DECISIONS.json").read_text())["alloc"] | json.loads((OUT / "HAND.json").read_text()); uq = {}
        for n, a in AL.items(): uq.setdefault(a["key"], (a["x"], a["writer"]))
        ks = list(uq); say(len(AL), "allocations,", len(ks), "distinct"); (OUT / "clock.txt").open("a").write(f"{date()} pilot lot opened\n"); X = lot("PILOT")
        with clock("pilot_text"): R = measure(net, X, [(lambda k=k: assemble(O, *uq[k])) for k in ks])
        with torch.no_grad(): ce0 = np.concatenate([net.read(net.tail(net.embed(x), net.W), net.logp(net.tail(net.embed(x), net.W)), x).cpu().double().numpy() for _, x in batches(X)])
        np.savez(OUT / "pilot_text.npz", R=R, keys=ks, orig=ce0); LET, Q = arc_prompts(); z0 = arc(net, net.W, Q, LET); rk = [k for k in ks if any(a["key"] == k and not n.endswith(("random4", "random5", "random6", "random7")) for n, a in AL.items())]
        with clock("pilot_arc"): Zs = np.stack([arc(net, assemble(O, *uq[k]), Q, LET) for k in rk])
        np.savez(OUT / "pilot_arc.npz", z0=z0, z=Zs, keys=rk, ans=[a for _, a in Q])
    if MODE == "dev":
        X = lot("DEV"); r = np.random.default_rng(1).integers(0, 2, M); ck = {}
        d = singles(net, O, X[:2], ("T", "r")); ix = [0, 3, 5, 6, 100, 195]; full = []
        for m in ix:
            l, t = MATS[m]; W = [dict(w) for w in net.W]; W[l][t] = O["T"][l][t]; full.append(measure(net, X[:2], [W])[0, :, 0])
        ck["singles_vs_full"] = float(np.abs(d[0, ix] - np.array(full)).max())
        s2 = slopes_anchor(net, O, X, ("r", "g")); D = np.stack([O_ for O_ in s2]); e = .02; dirs = (r, 1 - r)
        def mix(e, r): return [{t: O["T"][l][t] + e * float(r[MI[(l, t)]]) * (O["g"][l][t] - O["T"][l][t]) for t in TY} for l in range(NL)]
        fd = [(measure(net, X, [mix(e, q)])[0, :, 0] - measure(net, X, [mix(-e, q)])[0, :, 0]).mean() / (2 * e) for q in dirs]; an = [float((s2[1] * q[:, None]).sum(0).mean()) for q in dirs]; ck["gradient_vs_difference"] = [fd, an]
        t = time.perf_counter(); Am = fitmaps(net, W0T, lot("FIT")[:8]); s3 = slopes_map(net, O, X, ("r", "g"), Am); ck["rank_S3_S2"] = [float(np.corrcoef(s3[a].mean(1).argsort().argsort(), s2[a].mean(1).argsort().argsort())[0, 1]) for a in (0, 1)]
        xs = [np.zeros(M, int), np.ones(M, int), r]; me = measure(net, X, [assemble(O, x, "r") for x in xs])[:, :, 0].mean(1); la = law(net, O, "r", X, xs, Am).mean(1); ck["measured"] = me.tolist(); ck["law"] = la.tolist(); print(json.dumps(ck, indent=1)); (AQ / "log/dev.json").write_text(json.dumps(ck, indent=1))
        assert ck["singles_vs_full"] < 1e-4 and all(abs(a - b) < .05 * abs(b) + 1e-3 for a, b in zip(fd, an)); print("DEV PASS", date())
if __name__ == "__main__": main()
