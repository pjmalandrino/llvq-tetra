"""The token table. For each model: v_t = W x_t over the vocabulary, the cut under WikiText, the error of every corpus from its counts alone.
Then the same read on real text and on the same text with its tokens shuffled (counts only) for the group of four."""
from t3 import *
import json
k = sys.argv[1]; t0 = time.time(); m = load(k); t = m.model; mod = attn(t); W = {x: w.weight.double().clone() for x, w in mod.items()}; W0 = {x: w.weight.clone() for x, w in mod.items()}; N = V(k)
z = t.layers[0].input_layernorm(t.embed_tokens.weight[:N]).double(); cal = win(k, "wt_seen", 48); cn = lambda w: torch.from_numpy(np.bincount(np.asarray(w)[:, 1:].ravel(), minlength=N)[:N].astype(float))
H = moments(t, cal); p = cn(cal); p /= p.sum(); C = (z * p[:, None]).T @ z; print(k, "table second moment against the measured one, relative:", float((C / C.diagonal().mean() - H["q"]).norm() / H["q"].norm()))
G, out = {}, {"rank": {}, "lam": {}}
for x in "qkvo": G[x], ev = cut(W[x], H["o" if x == "o" else "q"]); r = rank(*W[x].shape); er = float(ev.sum() ** 2 / ev.square().sum()); print(f"{x} {tuple(W[x].shape)} rank {r}: tail under calibration {float(ev[r:].sum()/ev.sum()):.5f} effective rank {er:.1f} lambda_r+1 share {float(ev[r]/ev.sum()):.2e}"); out["rank"][x] = r
e, n = {}, {}
for x in "qkv": d = z @ (W[x] - G[x]).T; e[x], n[x] = d.square().sum(1), (z @ W[x].T).square().sum(1)
for x in "qkv":
    lam = float(torch.linalg.eigvalsh(((z * p[:, None]).T @ z @ (W[x] - G[x]).T).T @ torch.linalg.pinv((W[x]-G[x]).T, rcond=1e-9).T if 0 else (W[x]-G[x]) @ C @ (W[x]-G[x]).T)[-1])
    s = p > 0; print(f"P2 bound {x}: residual top eigenvalue {lam:.3e}; max over seen tokens of p e / lambda = {float((p*e[x])[s].max()/lam):.3f}; rel error median: unseen {float((e[x]/n[x])[~s].median()):.3f}; seen once {float((e[x]/n[x])[(p*p.numel()>0)&(p<1.5/98256)].median()) if s.any() else 0:.3f}; top 100 {float((e[x]/n[x])[p.argsort(descending=True)[:100]].median()):.3f}")
def text(ws, G):
    """relative output error of v, o alone (o on the true input) and of the whole attention with all four cut, position 0 left out"""
    acc = {}; cap = {}
    hk = [mod["o"].register_forward_hook(lambda _, i, o: cap.__setitem__("o", (i[0][0], o[0])))]
    for x in ws:
        for y in "qkvo": mod[y].weight.copy_(W0[y])
        block0(t, x); zi, oo = cap["o"]; d = zi[1:] @ (W0["o"] - G["o"].float()).T; add = lambda q, a, b: acc.__setitem__(q, acc.get(q, 0) + np.array([float(a.square().sum()), float(b.square().sum())]))
        add("o", d, oo[1:]); st = t.embed_tokens(T(x))[1:]; add("stream", oo[1:], st + oo[1:])
        for y in "qkvo": mod[y].weight.copy_(G[y].float())
        block0(t, x); add("all", cap["o"][1][1:] - oo[1:], oo[1:]); add("all_stream", cap["o"][1][1:] - oo[1:], st + oo[1:])
        add("ov", zi[1:] * 0, oo[1:])
        for y in "qkvo": mod[y].weight.copy_(W0[y])
        mod["v"].weight.copy_(G["v"].float()); block0(t, x); add("v_out", cap["o"][1][1:] - oo[1:], oo[1:]); mod["v"].weight.copy_(W0["v"])
    for h in hk: h.remove()
    return {q: a / b for q, (a, b) in acc.items()}
res = {}
for d in ["wt_seen"] + ALL:
    w = win(k, d, 5); full = cn(win(k, d, 1000, 5)) if d != "wt_seen" else cn(w); c = cn(w); g = np.random.default_rng(1); sh = g.permutation(np.asarray(w).ravel()).reshape(np.asarray(w).shape)
    r = {f"{x}_5w": float((c * e[x]).sum() / (c * n[x]).sum()) for x in "qkv"} | {f"{x}_rest": float((full * e[x]).sum() / (full * n[x]).sum()) for x in "qkv"}
    r["unseen"] = float(c[p == 0].sum() / c.sum()); a, b = text(w, G), text(sh, G); r |= {f"{q}_text": v for q, v in a.items()} | {f"{q}_shuf": v for q, v in b.items()}; res[d] = r
    print(f"{d:8s} unseen {r['unseen']:.3f} | v counts(5w) {r['v_5w']:.4f} counts(rest of corpus) {r['v_rest']:.4f} | q {r['q_5w']:.4f} k {r['k_5w']:.4f} | o text {r['o_text']:.4f} shuffled {r['o_shuf']:.4f} | v through o text {r['v_out_text']:.4f} shuf {r['v_out_shuf']:.4f} | all four text {r['all_text']:.4f} shuf {r['all_shuf']:.4f} | over stream text {r['all_stream_text']:.4f} shuf {r['all_stream_shuf']:.4f} | attn/stream {r['stream_text']:.3f} [{time.time()-t0:.0f} s]", flush=True)
json.dump(res, open(HERE / f"s1_{k}.json", "w"), indent=1)
np.savez(HERE / f"cache/table_{k}.npz", p=p.numpy(), **{f"e_{x}": e[x].numpy() for x in e}, **{f"n_{x}": n[x].numpy() for x in n})
