"""usage: rl.py R | L. R: in-place gradient at the assembled HAND seed 0. L: the same product at the state Lost Response predicts from the original stream."""
from common import *
from safetensors.torch import load_file
empty = lambda: torch.mps.empty_cache() if DEV == "mps" else None; MODE = sys.argv[1]; cal, pr, ids = windows(); org = load(); head = org.embed_tokens.weight; pe = org.rotary_emb(org.embed_tokens.weight[None, :1], torch.arange(T, device=DEV)[None])
X = torch.from_numpy(pr).to(DEV); emb = org.embed_tokens; back = 0
with torch.no_grad(): REF = finals_of(org, pe, emb(X), 0)
fids = np.random.default_rng([SEED, 2]).choice(ids, 2048); pe1 = org.rotary_emb(org.embed_tokens.weight[None, :1], torch.zeros(1, 1, dtype=torch.long, device=DEV))
C = sk.constants(org, fids, pe1)                     # before anything is installed: the original's constants
class Put:
    """weights (and the stored value) in place of a block's own, for the time of a with"""
    def __init__(s, b, w): s.b, s.w = b, w
    def __enter__(s):
        s.o = {t: s.b.get_submodule(PATHS[t]).weight.data for t in s.w if t in PATHS}
        for t in s.o: s.b.get_submodule(PATHS[t]).weight.data = s.w[t]
        if s.w.get("sink_v") is not None: s.v = s.b.sink.v; s.b.sink.v = s.w["sink_v"]
    def __exit__(s, *_):
        for t, x in s.o.items(): s.b.get_submodule(PATHS[t]).weight.data = x
        if s.w.get("sink_v") is not None: s.b.sink.v = s.v
att = lambda b, h: b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0]
mlp = lambda b, h: b.mlp(b.post_attention_layernorm(h))
W0 = [{t: b.get_submodule(p).weight.data for t, p in PATHS.items()} for b in org.layers]
R = np.zeros((NB, 3, len(X))); GR = {"qk": "qk", "vo": "vo", "mlp": ("gate", "up", "down")}

if MODE == "R":
    hm = load(); cnt = Count(hm); sk.load_sink(hm, HAND / "sink"); n = sb.load_recon(hm, HAND / "recon"); say("HAND parameters loaded", n); assert n == 358
    for p in hm.parameters(): p.requires_grad_(False)
    for L in range(START, NB): assert torch.equal(hm.layers[L].sink.k, C[L][0]) and torch.equal(hm.layers[L].sink.h, C[L][2]), L     # same constants as the build
    own = {t: x for t, x in dict(org.named_parameters()).items() if "_proj" not in t}; cur = dict(hm.named_parameters())
    assert all(torch.equal(x, cur[t]) for t, x in own.items()); say("every parameter outside the projections is the original's")
    orig = [dict(W0[L], sink_v=C[L][1] if L >= START else None) for L in range(NB)]
    pick = lambda L, g: {t: orig[L][t] for t in GR[g]} | ({"sink_v": orig[L]["sink_v"]} if g == "vo" else {})
    KH = kl_read(REF, {"h": finals_of(hm, pe, emb(X), 0)}, head)["h"]; say("HAND, KL to the original on the 16 price windows", KH.mean())
    for i in range(len(X)):
        cap = {}
        with torch.enable_grad():
            x = emb(X[i:i + 1]).detach().requires_grad_(True); ys = []; ins = []
            for b in hm.layers:
                h = x; a = att(b, h); mid = h + a; m = mlp(b, mid); x = mid + m
                x = sk.first(x, b.sink.h) if getattr(b, "sink", None) is not None else x; ys += [a, m]; ins += [h.detach(), mid.detach()]
            y = hm.norm(x)[0]
        k, g = gt.kl_grad(y.detach()[:-1], REF[i, :-1], head, True); g = torch.cat([g, torch.zeros_like(g[:1])])
        if i == 0: assert abs(k - KH[0]) < 1e-4 * max(1, k), (k, KH[0])
        G = torch.autograd.grad(y, ys, g); back += 1
        with torch.no_grad():
            for L, b in enumerate(hm.layers):
                for q, gr in enumerate(KINDS):
                    s = 2 * L + (gr == "mlp")
                    with Put(b, pick(L, gr)): o = (mlp if gr == "mlp" else att)(b, ins[s])
                    R[L, q, i] = float((G[s] * (ys[s].detach() - o)).sum(-1).cpu().double().sum())
        del G, ys, ins, y, x; empty()
    say("R done; sum", R.mean(2).sum(), "by kind", R.mean(2).sum(0)); D = {}
    for L, g in ((5, "qk"), (12, "vo"), (20, "mlp")):                      # three groups put back for real, chosen before any reading
        with Put(hm.layers[L], pick(L, g)): D[L, g] = KH - kl_read(REF, {"r": finals_of(hm, pe, emb(X), 0)}, head)["r"]
        r = R[L, KINDS.index(g)].mean(); say("check block", L, g, "R", r, "true fall", D[L, g].mean(), "ratio R / fall", r / D[L, g].mean())
    np.savez(P / "R.npz", R=R, KH=KH, check=np.array([[L, KINDS.index(g), R[L, KINDS.index(g)].mean(), d.mean()] for (L, g), d in D.items()]))
    json.dump(dict(forward_passes=cnt.passes(), backward_passes=back, seconds=time.perf_counter() - T0), open(P / "tmp/cost_R.json", "w"))

if MODE == "L":
    cnt = Count(org)
    for L, b in enumerate(org.layers):
        if L >= START - 1: b.sink = sk.Store(C[L][0] if L >= START else None, C[L][1] if L >= START else None, C[L][2]); sk.install(b)
    W1 = [{k: x.to(DEV) for f in ("attn", "mlp") for k, x in load_file(str(P / f"cells/{f}_{L:02d}.safetensors")).items()} for L in range(NB)]
    qk = lambda L: {t: W1[L][t] for t in "qk"}; vo = lambda L: {t: W1[L][t] for t in "vo"} | {"sink_v": W1[L].get("sink_v")}; ml_ = lambda L: {t: W1[L][t] for t in GR["mlp"]}
    st = lambda b, x: sk.first(x, b.sink.h) if getattr(b, "sink", None) is not None else x
    @torch.no_grad()
    def clean(L, h):
        """original stream at block L: clean answers, errors of the isolated codes (attention joint, q+k, v+o; MLP), next state"""
        b = org.layers[L]; a = att(b, h)
        with Put(b, qk(L) | vo(L)): a11 = att(b, h)
        with Put(b, vo(L)): a01 = att(b, h)
        with Put(b, qk(L)): a10 = att(b, h)
        mid = h + a; m = mlp(b, mid)
        with Put(b, ml_(L)): em = mlp(b, mid) - m
        return a, dict(att=a11 - a, qk=a11 - a01, vo=a11 - a10), m, em, st(b, mid + m)
    D_ = 1024; GG = {(L, s): np.zeros((D_, D_)) for L in range(NB) for s in "am"}; GE = {(L, k): np.zeros((D_, D_)) for L in range(NB) for k in ("att", "qk", "vo", "mlp")}; bs = 4
    for i in range(0, len(cal), bs):
        h = emb(torch.from_numpy(cal[i:i + bs]).to(DEV)); acc = lambda A, B: (A[:, 1:].reshape(-1, D_).T @ B[:, 1:].reshape(-1, D_)).cpu().double().numpy()
        for L in range(NB):
            a, E, m, em, h = clean(L, h); GG[L, "a"] += acc(a, a); GG[L, "m"] += acc(m, m); GE[L, "mlp"] += acc(m, em)
            for k, e in E.items(): GE[L, k] += acc(a, e)
        empty()
    A = {(L, k): torch.from_numpy(np.linalg.solve(GG[L, s] + .01 * np.trace(GG[L, s]) / D_ * np.eye(D_), GE[L, k]).astype(np.float32)).to(DEV) for (L, k) in GE for s in ("m" if k == "mlp" else "a")}
    say("maps fitted on", len(cal), "calibration windows"); torch.save({k: x.cpu() for k, x in A.items()}, P / "tmp/maps.pt"); fitp = cnt.passes()
    def lost(dG, M): y = dG @ M; return torch.cat([torch.zeros_like(y[:, :1]), y[:, 1:]], 1)
    KP = np.zeros(len(X))
    for i in range(len(X)):
        H = emb(X[i:i + 1]); ys, De = [], []
        with torch.enable_grad():
            h = H.detach().requires_grad_(True)
            for L, b in enumerate(org.layers):
                a, E, m, em, H2 = clean(L, H)
                dG = att(b, h) - a; y = a + dG + E["att"] + lost(dG, A[L, "att"]); mid = h + y; d0 = dG.detach(); De.append([(E[k] + lost(d0, A[L, k])) for k in ("qk", "vo")])
                dM = mlp(b, mid) - m; z = m + dM + em + lost(dM, A[L, "mlp"]); De[-1].append(em + lost(dM.detach(), A[L, "mlp"])); h = st(b, mid + z); ys += [y, z]; H = H2
            f = org.norm(h)[0]
        KP[i], g = gt.kl_grad(f.detach()[:-1], REF[i, :-1], head, True); g = torch.cat([g, torch.zeros_like(g[:1])]); G = torch.autograd.grad(f, ys, g); back += 1
        for L in range(NB):
            for q in range(3): R[L, q, i] = float((G[2 * L + (q == 2)] * De[L][q]).sum(-1).cpu().double().sum())
        del G, ys, De, f, h; empty()
    say("L done; predicted KL of the assembled model", KP.mean(), "sum L", R.mean(2).sum(), "by kind", R.mean(2).sum(0)); np.savez(P / "L.npz", L=R, KP=KP)
    json.dump(dict(forward_passes=cnt.passes(), fit_forward_passes=fitp, backward_passes=back, seconds=time.perf_counter() - T0), open(P / "tmp/cost_L.json", "w"))
