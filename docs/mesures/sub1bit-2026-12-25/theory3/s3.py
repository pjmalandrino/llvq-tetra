"""KL of block 0's attention cut, CPU, xmodel.py's protocol. s3.py model arm[,arm] corpora n
arms: text | <family>:<weight> | own | rk:<D target> | t:<amplitude> | noise0 | noise:<block> (white, relative energy of the cut at block 0)"""
from t3 import *
k, arms, doms, nw = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4]); m = load(k); t = m.model; head = m.get_output_embeddings().weight; mod = attn(t); W = {x: w.weight.double().clone() for x, w in mod.items()}; W0 = {x: w.weight.clone() for x, w in mod.items()}; N = V(k); t0 = time.time()
ev = {d: win(k, d, 5)[:nw] for d in doms}; g = np.random.default_rng(3); draws = {}
H = {"text": moments(t, win(k, "wt_seen", 48))}
def prior(f):
    if f in H: return H[f]
    pz = 1 / (np.arange(N) + 10.)
    H[f] = {x: torch.eye(len(H["text"][x]), dtype=torch.float64) for x in "qo"} if f == "identity" else moments(t, np.load(R / "ideas2/usable/self_ids.npy") if f == "self" else np.random.default_rng(3).choice(N, (48, B), p=pz / pz.sum()) if f == "merge" else np.random.default_rng(3).integers(0, N, (48, B))); return H[f]
state = {"on": False}
def tea(d, i):
    f = HERE / f"cache/ht_{k}_{d}_{i}.pt"
    if not f.exists(): torch.save(hid(t, ev[d][i]), f)
    return torch.load(f)
ht = {d: [tea(d, i) for i in range(len(ev[d]))] for d in doms}; print(k, "teacher", f"[{time.time()-t0:.0f} s]", flush=True)
for x in "qkvo": mod[x].register_forward_hook(lambda _, i, o, x=x: torch.cat([F.linear(i[0][:, :1], W0[x]), o[:, 1:]], 1) if state["on"] else None)
def setw(G):
    for x in "qkvo": mod[x].weight.copy_(G[x].float())
def cutall(H1, f=1.0): return {x: cut(W[x], H1["o" if x == "o" else "q"], max(2, int(f * rank(*W[x].shape))))[0] for x in "qkvo"}
def outs(x):
    c = {}; h = mod["o"].register_forward_hook(lambda _, i, o: c.__setitem__(0, o[0])); block0(t, x); h.remove(); return c[0]
def D(G, ws):
    a = b = 0.
    for x in ws: setw(W0); state["on"] = False; o = outs(x); setw(G); state["on"] = True; e = outs(x) - o; a += float(e[1:].square().sum()); b += float((o + t.embed_tokens(T(x)))[1:].square().sum())
    setw(W0); state["on"] = False; return a / b
extra = []
for arm in arms:
    n, _, a = arm.partition(":"); G = cutall(H["text"]) if n in ("text", "t", "noise0", "noise") else None; r = {}
    if n in ("merge", "uniform", "identity", "self"): G = cutall({x: (1 - float(a)) * H["text"][x] + float(a) * prior(n)[x] for x in "qo"})
    if n == "rk":
        lo, hi = 0.01, 2.0
        for _ in range(9):
            f = (lo * hi) ** .5; G = cutall(H["text"], f); q = D(G, win(k, "val", 5)[:2]); lo, hi = (f, hi) if q > float(a) else (lo, f)
        print("  rank factor", round(f, 3), {x: int(f * rank(*W[x].shape)) for x in W}, "D on validation", round(q, 4))
    for d in doms:
        if n == "own": G = cutall(moments(t, win(k, d, 1000, 5)[:48]))
        s = []
        for i, x in enumerate(ev[d]):
            hooks = []
            if n in ("t", "noise0", "noise"):
                state["on"] = False; setw(W0); o = outs(x); setw(G); state["on"] = True; e = outs(x) - o; state["on"] = False; setw(W0); st = o + t.embed_tokens(T(x)); gt = torch.Generator().manual_seed(i)
                L = int(a) if n == "noise" else 0; O = t.layers[L].self_attn.o_proj
                if n == "t": add = lambda _, i_, o_, e=e: o_ + float(a) * e[None]
                elif n == "noise0": z = torch.randn(e.shape, generator=gt); z = z / z.norm(dim=1, keepdim=True) * e.norm(dim=1, keepdim=True); add = lambda _, i_, o_, z=z: o_ + z[None]
                else:
                    rel = (e.norm(dim=1) / o.norm(dim=1).clamp_min(1e-9))[:, None]; z = torch.randn(e.shape, generator=gt); z = z / z.norm(dim=1, keepdim=True); add = lambda _, i_, o_, z=z, rel=rel: o_ + (z * rel * o_[0].norm(dim=1, keepdim=True))[None]
                hooks.append(O.register_forward_hook(add))
            else: setw(G); state["on"] = True
            s.append(kl(ht[d][i], hid(t, x), head).double().mean().item())
            for h in hooks: h.remove()
            setw(W0); state["on"] = False
        r[d] = (np.mean(s), np.std(s, ddof=1) / len(s) ** .5 if len(s) > 1 else 0)
    print(f"{k} {arm:14s}", " ".join(f"{d} {u:.4g}+-{v:.1g}" for d, (u, v) in r.items()), f"[{time.time()-t0:.0f} s]", flush=True)
