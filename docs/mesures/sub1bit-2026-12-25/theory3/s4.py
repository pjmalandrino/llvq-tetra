"""Table-only checks: X4 (vocabulary), the share of the damage by token, the coverage bound, where the fast fall of SmolLM2's spectrum comes from,
and the state error after block 0 of the trained model against the same error on shuffled text."""
from t3 import *
from scipy.stats import spearmanr
k = sys.argv[1]; m = load(k); t = m.model; mod = attn(t); W = {x: w.weight.double().clone() for x, w in mod.items()}; N = V(k); z = t.layers[0].input_layernorm(t.embed_tokens.weight[:N]).double()
cn = lambda w: torch.from_numpy(np.bincount(np.asarray(w)[:, 1:].ravel(), minlength=N)[:N].astype(float)); c = cn(win(k, "wt_seen", 48)); p = c / c.sum(); C = (z * p[:, None]).T @ z; mu = p @ z
print(k, "share of the block-0 input energy in its mean:", round(float(mu @ mu / C.trace()), 3)); nr = lambda h: h / h.diagonal().mean()
def tail(w, h): ev = torch.linalg.eigvalsh(w @ h @ w.T).flip(0); r = rank(*w.shape); return float(ev[r:].sum() / ev.sum())
Q = torch.linalg.qr(torch.randn(W["v"].shape[1], W["v"].shape[1], generator=torch.Generator().manual_seed(0), dtype=torch.float64))[0]; Cc = C - torch.outer(mu, mu); I = torch.eye(len(C), dtype=torch.float64)
for x in "qkv": print(f"  {x}: tail share dropped {tail(W[x], C):.4f}; mean removed {tail(W[x], Cc):.4f}; white input (weights only) {tail(W[x], I):.4f}; random matrix on the true input {tail(torch.linalg.qr(torch.randn(W[x].shape[1], W[x].shape[0], generator=torch.Generator().manual_seed(1), dtype=torch.float64))[0].T, C):.4f}; W rotated against the input {tail(W[x] @ Q, C):.4f}")
H = nr(C)
for x in "qkv":
    w = W[x]; r = rank(*w.shape); G, _ = cut(w, H); d = z @ (w - G).T; e, n = d.square().sum(1), (z @ w.T).square().sum(1); lam = float(torch.linalg.eigvalsh((w - G) @ C @ (w - G).T)[-1]); s = c > 0; bound = torch.minimum(n, lam / p.clamp_min(1e-300))
    f = [f"{d_} {float((q*e).sum()/(q*n).sum()):.3f}<={float((q*bound).sum()/(q*n).sum()):.3f}" for d_ in ALL for q in [cn(win(k, d_, 5))]]
    print(f"  {x}: certificate from counts and one eigenvalue (error<=bound):", " ".join(f), "| occurrences in", int(c.sum()), "tokens that guarantee 10 % error on the median token:", round(float((lam / (.1 * n.median())) * c.sum()), 1)); w_ = float((e / n).max()); print("   worst case over all texts", round(w_, 3), "median rel error by count 0/1-9/10-99/100+:", [round(float((e / n)[(c >= a) & (c < b)].median()), 3) for a, b in ((0, 1), (1, 10), (10, 100), (100, 1e9))])
if k == "q06":
    K = 49152; pr = p[:K] / p[:K].sum(); Cr = (z[:K] * pr[:, None]).T @ z[:K]
    for x in "qkv": print("  X4", x, "tail, all ids", round(tail(W[x], C), 4), "ids under 49152 only", round(tail(W[x], Cr), 4))
    for a in ("python", "french", "val"):
        y = np.load(R / f"ideas2/usable/tok_CN_s0_g2048_{a}.npz"); i, q = y["ids"][:, :-1], y["kl"].astype(float); lo = i < K; print("  X4 trained model,", a, "input ids under 49152:", round(lo.mean(), 3), "of tokens,", round(q[lo].sum() / q.sum(), 3), "of the KL; KL per token", round(q[lo].mean(), 3), round(q[~lo].mean(), 3))
