"""Calibration sensitivity of every block, 0.6B, second moments of the original model only. One pass a corpus; CPU."""
from t3 import *
t0 = time.time(); m = load("q06"); t = m.model; Ls = t.layers; ML = [3, 14, 20]; S, cur = {}, [None]; hk = []
def add(key, x): x = x[0, 1:]; S[cur[0], key] = S.get((cur[0], key), 0) + (x.T @ x).double() / len(x)
for l, b in enumerate(Ls):
    hk.append(b.self_attn.v_proj.register_forward_pre_hook(lambda _, i, l=l: add(("v", l), i[0])))
    if l in ML: hk.append(b.mlp.down_proj.register_forward_pre_hook(lambda _, i, l=l: add(("z", l), i[0])))
for c in ("wt", "python", "french", "c4"):
    for part, w in (("fit", win("q06", "wt_seen", 12) if c == "wt" else win("q06", c, 12, 5)), ("ev", win("q06", "val" if c == "wt" else c, 4))):
        cur[0] = (c, part)
        for x in w: hid(t, x)
    print(c, f"[{time.time()-t0:.0f} s]", flush=True)
def res(w, G, h): d = w - G; return float(((d @ h) * d).sum() / ((w @ h) * w).sum())
n1 = lambda h: h / h.diagonal().mean(); tab = {}
for l, b in enumerate(Ls):
    w = b.self_attn.v_proj.weight.double(); G = {c: cut(w, n1(S[(c, "fit"), ("v", l)]))[0] for c in ("wt", "python", "french", "c4")}
    tab[l] = [f(c) for c in ("python", "french", "c4") for f in (lambda c: res(w, G["wt"], S[(c, "ev"), ("v", l)]), lambda c: res(w, G[c], S[(c, "ev"), ("v", l)]))]
    print("v block", l, " ".join(f"{c} {tab[l][2*i]:.3f}/{tab[l][2*i+1]:.3f}={tab[l][2*i]/tab[l][2*i+1]:.2f}" for i, c in enumerate(("python", "french", "c4"))))
r = np.array([[tab[l][2*i] / tab[l][2*i+1] for i in range(3)] for l in tab]); print("S at block 0", r[0].round(2), "median blocks 4 to 24", np.median(r[4:25], 0).round(2), "max elsewhere", r[1:].max(0).round(2), "at", r[1:].argmax(0) + 1)
for l in ML:
    D = Ls[l].mlp.down_proj.weight.double(); e2 = D.square().sum(0)
    def fit(sel, c):
        h = S[(c, "fit"), ("z", l)]; a = h[sel][:, sel]; return torch.linalg.solve(a + 1e-2 * a.diagonal().mean() * torch.eye(len(sel), dtype=a.dtype), h[sel] @ D.T).T
    sel = {c: (S[(c, "fit"), ("z", l)].diagonal() * e2).topk(1488).indices for c in ("wt", "python", "french")}
    for q in ("python", "french"):
        o = {}
        for s in ("wt", q):
            for f in ("wt", q): G = torch.zeros_like(D); G[:, sel[s]] = fit(sel[s], f); o[s, f] = res(D, G, S[(q, "ev"), ("z", l)])
        gap = o["wt", "wt"] - o[q, q]; print(f"MLP block {l} on {q}: neurons/refit wt/wt {o['wt','wt']:.3f} wt/{q} {o['wt',q]:.3f} {q}/wt {o[q,'wt']:.3f} {q}/{q} {o[q,q]:.3f} | gap closed by the refit {(o['wt','wt']-o['wt',q])/gap:.2f}, by the neurons {(o['wt','wt']-o[q,'wt'])/gap:.2f} | kept in common {len(set(sel['wt'].tolist())&set(sel[q].tolist()))/1488:.2f}")
