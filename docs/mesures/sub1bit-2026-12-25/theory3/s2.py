"""The prior family. H_a = (1-a) H_text + a H_g, both at trace one a dimension; g in merge order, uniform, identity, self-generated.
Everything here is block 0 only, from counts (corpora are shuffled): no KL, no forward pass of the rest."""
from t3 import *
import json
k = sys.argv[1]; m = load(k); t = m.model; mod = attn(t); W = {x: w.weight.double().clone() for x, w in mod.items()}; W0 = {x: w.weight.clone() for x, w in mod.items()}; N = V(k); t0 = time.time()
z = t.layers[0].input_layernorm(t.embed_tokens.weight[:N]).double(); cal = win(k, "wt_seen", 48); cn = lambda w: np.bincount(np.asarray(w)[:, 1:].ravel(), minlength=N)[:N].astype(float); nc = cn(cal); p = nc / nc.sum()
pz = 1 / (np.arange(N) + 10.); pz /= pz.sum(); g = np.random.default_rng(3); H = {"text": moments(t, cal), "merge": moments(t, g.choice(N, (48, B), p=pz)), "uniform": moments(t, g.integers(0, N, (48, B)))}; H["identity"] = {x: torch.eye(len(H["text"][x]), dtype=torch.float64) for x in "qo"}
if k == "q06": H["self"] = moments(t, np.load(R / "ideas2/usable/self_ids.npy"))
pr = {"merge": pz, "uniform": np.full(N, 1 / N)}
if k == "q06": pr["self"] = cn(np.load(R / "ideas2/usable/self_ids.npy")); pr["self"] /= pr["self"].sum()
sg = np.random.default_rng(1); sh = {d: sg.permutation(np.asarray(win(k, d, 5)).ravel()).reshape(-1, B) for d in ALL}; sh["merge"] = g.choice(N, (5, B), p=pz); cc = {d: cn(win(k, d, 5)) for d in ALL}; cap = {}; hk = mod["o"].register_forward_hook(lambda _, i, o: cap.__setitem__("o", o[0]))
ref = {}
for d, w in sh.items(): ref[d] = [(block0(t, x), cap["o"][1:].clone())[1] for x in w]
def group(G):
    for y in "qkvo": mod[y].weight.copy_(G[y].float())
    r = {}
    for d, w in sh.items():
        a = b = 0.
        for x, o in zip(w, ref[d]): block0(t, x); a += float((cap["o"][1:] - o).square().sum()); b += float((o + t.embed_tokens(T(x))[1:]).square().sum())
        r[d] = a / b
    for y in "qkvo": mod[y].weight.copy_(W0[y])
    return r
A = (0, .05, .1, .15, .2, .3, .4, .5, .7, 1.); D = {}
for f in [x for x in ("merge", "uniform", "identity", "self") if x in H]:
    for a in (A if f == "merge" else (.1, .2, .3, .5, 1.)): D[f, a] = group({x: cut(W[x], (1 - a) * H["text"]["o" if x == "o" else "q"] + a * H[f]["o" if x == "o" else "q"])[0] for x in "qkvo"}); print(f"{f:8s} {a:4.2f}", " ".join(f"{d} {v:.5f}" for d, v in D[f, a].items()), f"[{time.time()-t0:.0f} s]", flush=True)
own = {}
for d in ALL: Hd = moments(t, sh[d]); own[d] = group({x: cut(W[x], Hd["o" if x == "o" else "q"])[0] for x in "qkvo"})[d]
print("own      ---- " + " ".join(f"{d} {v:.5f}" for d, v in own.items()))
# weights with a formula
def em(c, q1, q2, loo=False):
    a = .5; s = c > 0
    for _ in range(500): u = (c[s] - 1) / (c.sum() - 1) if loo else q1[s]; r = a * q2[s] / ((1 - a) * u + a * q2[s]); a = float((c[s] * r).sum() / c.sum())
    return a, float((c[s] * np.log((1 - a) * u + a * q2[s])).sum() / c.sum())
print("held-out weights, likelihood of the target's counts:")
for f, q in pr.items(): print(f"  prior {f:8s} leave-one-out on the calibration a = {em(nc, None, q, True)[0]:.3f} |", " ".join(f"{d} {em(cc[d], p, q)[0]:.2f} ({em(cc[d], p, q)[1]:.2f})" for d in ALL))
ax = np.array(A); fine = np.linspace(0, 1, 1001); it = lambda d: np.interp(fine, ax, [D["merge", a][d] for a in A])
P, Q = it("val"), it("merge"); reg = np.maximum(P / P[0], Q / Q[-1]); print("minimax relative regret, merge prior, group error: a* =", fine[reg.argmin()], "regret", round(float(reg.min()), 3), "against", round(float(max(P[0] / P[0], Q[0] / Q[-1])), 3), "at a = 0")
print("argmin over a of the counts-only group error:", " ".join(f"{d} {fine[it(d).argmin()]:.2f}" for d in ALL))
json.dump({"D": {f"{f}|{a}": v for (f, a), v in D.items()}, "own": own}, open(HERE / f"s2_{k}.json", "w"), indent=1)
