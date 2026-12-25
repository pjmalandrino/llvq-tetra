"""Bits a number against numbers kept, at equal bits, on the MLP. Imports carto.py, edits nothing.
floor.py <bpw> <blocks> <arms or all>   |   floor.py gate"""
import os, sys, time, csv, math
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto as ca, numpy as np, torch
sb, fd, mt, ch = ca.sb, ca.fd, ca.mt, ca.ch
HERE = Path(os.environ.get("LLVQ_FLOOR_DIR", Path.home() / "llvq-sub1bit-runs/ideas2/floor"))    # streams and maps, outside the repository
LAT = {"tetra": 48, "leech1c12": 48, "tetrak3": 23, "tetrak7": 35}
CONST = {"tetra": 32, "leech1c12": 32, "tetrak3": 16, "tetrak7": 16}
SCAL = {"s1": 2, "s1.6": 3, "s2": 4, "s3": 8, "s4": 16}                 # levels
STEP = {2: 1.596, 3: 1.224, 4: .9957, 8: .586, 16: .3352}               # best uniform step for a unit Gaussian
GRID = (.8, .9, 1., 1.1, 1.2, 1.35, 1.5)
ORDER = ["tetra", "s2", "s3", "s4", "s1", "s1.6", "leech1c12", "tetrak3", "tetrak7", "f16"]
M, N = 1024, 3072


def row_bits(arm, m):
    if arm == "f16": return 16 * m
    if arm in LAT: return -(-m // 24) * LAT[arm] + 16
    n = SCAL[arm]
    return (-(-m // 5) * 8 if n == 3 else m * round(math.log2(n))) + 16


def total(arm, k):
    return 2 * k * row_bits(arm, M) + M * row_bits(arm, k) + (12 * k if k < N else 0) + 3 * CONST.get(arm, 0)


def count(arm, cap):
    if arm == "s2": return count("tetra", cap)
    st = 24 if arm in LAT else 1
    return max(k for k in range(st, N + 1, st) if total(arm, k) <= cap)


def quant(x, n):
    """x in steps: the nearest of n uniform symmetric levels."""
    if n % 2: return np.clip(np.rint(x), -(n // 2), n // 2)
    return np.clip(np.floor(x), -(n // 2), n // 2 - 1) + .5


def scalar(W, H, n, name, feedback=True, rotated=True, bs=64):
    """W (p, m). Error |(W - Q) L|^2 with H damped = L L^T; columns from the last to the first, each one absorbing what the
    columns after it left. Rows are independent, so every step of GRID runs and each row keeps its best."""
    W = np.asarray(W, dtype=np.float64); p, m = W.shape
    R = fd.Rotation(m, fd.rng_for(name, "floor")) if rotated else None
    Hd = fd.damped(H, fd.DAMP)
    if rotated: W, Hd = R.fwd(W), R.conj(Hd)
    Hd = (Hd + Hd.T) / 2
    L = np.linalg.cholesky(Hd).astype(np.float32); d = np.diag(L).copy()
    X, WH = W.astype(np.float32), W @ Hd
    rms = np.sqrt((W ** 2).mean(1)); best, out = np.full(p, np.inf), np.zeros_like(W); pick = np.zeros(p)
    for g in GRID:
        st = (STEP[n] * g * rms).astype(np.float32)[:, None]
        Q, D = np.empty_like(X), np.empty_like(X)
        for b in range(m, 0, -bs):
            a = max(0, b - bs)
            S = D[:, b:] @ L[b:, a:b] if feedback and b < m else np.zeros((p, b - a), np.float32)
            for j in range(b - 1, a - 1, -1):
                t = X[:, j] + S[:, j - a] / d[j] if feedback else X[:, j]
                Q[:, j] = quant(t[:, None] / st, n)[:, 0] * st[:, 0]
                D[:, j] = X[:, j] - Q[:, j]
                if feedback and j > a: S[:, :j - a] += D[:, j, None] * L[j, a:j]
        q = Q.astype(np.float64); qh = q @ Hd
        s = np.where((h := (q * qh).sum(1)) > 0, (WH * q).sum(1) / np.where(h > 0, h, 1), 1.)
        s = (s * st[:, 0]).astype(np.float16) / st[:, 0].astype(np.float64)            # the stored scale is an f16
        err = (WH * W).sum(1) - 2 * s * (WH * q).sum(1) + s * s * h
        u = err < best
        best[u], out[u], pick[u] = err[u], s[u, None] * q[u], g
    return (R.back(out) if rotated else out), pick


class Floor(ca.Map):
    def code(self, arm, name, W, H, L):
        """(coded matrix, bits)"""
        if arm == "f16": return W.astype(np.float16).astype(np.float64), 16 * W.size
        if arm in SCAL: return scalar(W, H, SCAL[arm], name)[0], len(W) * row_bits(arm, W.shape[1])
        s = sb.Stage({name: W}, H, (0, f"L{L}", "x"), self.tmp, 4, 0)
        got, side = s.matquant(arm, {f"{name}.K": sb.pad_input(W, H)})[f"{name}.K"]
        assert side["bits"]["tail_f16"] == 0
        return got[:, :W.shape[1]].astype(np.float64), sb.mq_bits(side)["total"]

    def streams(self, blocks):
        """Inputs of the asked blocks, computed once."""
        f = HERE / "stream.pt"
        if not f.exists():
            S = [self.model.embed_tokens(torch.from_numpy(w)[None]) for w in self.W]
            V = [self.model.embed_tokens(torch.from_numpy(w)[None]) for w in self.V]
            keep = {}
            for l in range(len(self.model.layers)):
                if l in (3, 9, 20, 26): keep[l] = (S, V)
                if l < 26: S = [self.block(l, h) for h in S]
                V = [self.block(l, h) for h in V]
            keep["final"] = [self.model.norm(h)[0] for h in V]
            torch.save(keep, f); self.say("streams written")
        return torch.load(f, mmap=True)

    def go(self, blocks, arms):
        k0 = self.streams(blocks)
        for L in blocks:
            done = {(r["candidate"]) for r in ca.read_map(self.out / "map.csv") if int(r["block"]) == L}
            cap = sum(ca.product_bits(self.a.bpw, *s)[1] for s in ((N, M), (N, M), (M, N)))
            todo = [x for x in arms if x not in done]
            cuts = sorted({count(x, cap) for x in arms if x != "f16"} - {N} - {int(c[3:]) for c in done if c.startswith("cut")})
            if not todo and not cuts: continue
            S, V = k0[L]; Ys, Yv = [self.block(L, h) for h in S], [self.block(L, h) for h in V]
            block = self.model.layers[L]
            W0 = {t: block.get_submodule(ch.PATHS[t]).weight.double().numpy() for t in ("gate", "up", "down")}
            Y, H, e = [], 0, 0
            for h, y in zip(S, Ys):                                     # as carto.Map.mlp
                mid = h + block.self_attn(hidden_states=block.input_layernorm(h), attention_mask=None, position_embeddings=self.pe)[0]
                x = block.post_attention_layernorm(mid)[0]; s = y[0].square().sum(-1, keepdim=True).rsqrt()
                H = H + x.T @ x / len(x); e = e + (self.last_input(block, "mlp", x, {}) * s)[1:].square().mean(0)
                Y.append((x, y[0] - mid[0], s))
            H = mt.sym(H.double() / len(S)).numpy(); e = e.double().numpy() * np.square(W0["down"]).sum(0)
            order = np.argsort(-e, kind="stable"); self.say(f"block {L} cap {cap}: " + ", ".join(f"{x} {count(x, cap)}" for x in arms))
            built = {}
            for x in todo + [f"cut{k}" for k in cuts]:
                t0 = time.perf_counter(); cut = x.startswith("cut"); k = int(x[3:]) if cut else count(x, cap)
                I = np.sort(order[:k]); J = np.setdiff1d(np.arange(N), I); new, bits = {}, 0
                for t in ("gate", "up"):
                    new[t] = np.zeros_like(W0[t])
                    new[t][I], b = (W0[t][I], 0) if cut else self.code(x, f"L{L}.{t}", W0[t][I], H, L)
                    bits += b
                C, D = self.moments(L, Y, W0, new, "mlp")
                Cd = fd.damped(C, fd.DAMP); G = C[np.ix_(I, I)]
                if len(J): X = D[:, I] + D[:, J] @ np.linalg.solve(Cd[np.ix_(I, I)], Cd[np.ix_(I, J)]).T
                else: X = D
                q, b = (X, 0) if cut else self.code(x, f"L{L}.down", X, G, L)
                rel = np.sum(((q - X) @ G) * (q - X)) / np.sum((X @ G) * X)
                bits += b + (0 if cut or k == N else 12 * k); new["down"] = np.zeros_like(D); new["down"][:, I] = q
                assert cut or (bits == total(x, k) and bits <= cap), (x, bits, total(x, k), cap)
                self.say(f"  L{L} {x} kept {k} energy {e[I].sum() / e.sum():.4f} down code error {rel:.4f} {time.perf_counter() - t0:.0f} s")
                built[x, "float" if cut else "coded"] = (new, bits, {"rank": 0, "kept": k}, time.perf_counter() - t0)
                if len(built) == 5: self.read(L, "mlp", V, Yv, k0["final"], built); built = {}
            if built: self.read(L, "mlp", V, Yv, k0["final"], built)


def box(bpw):
    a = ca.parse_args(["--model", "Qwen/Qwen3-0.6B-Base", "--revision", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "--out", str(HERE),
                       "--threads", "4", "--groups", "mlp", "--bpw", str(bpw), "--tag", f"b{bpw}"])
    torch.set_num_threads(4); return Floor(a)


def gate(m, L=20):
    """One matrix (gate of block 20, its first 1,488 neurons in order), one H: error of every coder."""
    k0 = m.streams([L]); block = m.model.layers[L]; H = 0
    for h in k0[L][0]:
        x = block.post_attention_layernorm(h + block.self_attn(hidden_states=block.input_layernorm(h), attention_mask=None, position_embeddings=m.pe)[0])[0]
        H = H + x.T @ x / len(x)
    H = mt.sym(H.double() / 32).numpy(); W = block.mlp.gate_proj.weight.double().numpy()[:1488]
    Hd = fd.damped(H, fd.DAMP)
    err = lambda Q, G: float((((W - Q) @ G) * (W - Q)).sum() / ((W @ G) * W).sum())
    def show(n, Q, b, t0):
        s = ((W @ Hd) * Q).sum(1) / ((Q @ Hd) * Q).sum(1)
        print(f"{n:28s} {b / W.size:.3f} b/entry  error H {err(Q, H):.5f}  damped H {err(Q, Hd):.5f}  after row refit {err(s[:, None] * Q, H):.5f}  "
              f"plain {np.sqrt(((W - Q) ** 2).sum() / (W ** 2).sum()):.4f}  {time.perf_counter() - t0:.0f} s", flush=True)
    for arm in ("tetra", "leech1c12", "tetrak3", "tetrak7", "s1", "s1.6", "s2", "s3", "s4"):
        t0 = time.perf_counter(); Q, b = m.code(arm, "L20.gate", W, H, L); show(arm, Q, b, t0)
    for arm in ("gptq2g64", "gptq2g192", "gptq3g64"):
        t0 = time.perf_counter(); s = sb.Stage({"x": W}, H, (0, "x"), m.tmp, 4, 0)
        Q, side = s.matquant(arm, {"L20.gate.K": (W, H)})["L20.gate.K"]; show(arm + " (Rust)", Q.astype(float), side["bits"]["total"], t0)
    for n in (4, 8):
        for kw in ({"feedback": False}, {"rotated": False}):
            t0 = time.perf_counter(); Q, p = scalar(W, H, n, "L20.gate", **kw); show(f"scalar {n} {kw}", Q, 0, t0)


if __name__ == "__main__":
    with torch.no_grad():
        if sys.argv[1] == "gate": m = box(1.0)
        else: m = box(float(sys.argv[1]))
        try:
            if sys.argv[1] == "gate": gate(m)
            else: m.go([int(x) for x in sys.argv[2].split(",")], ORDER if sys.argv[3] == "all" else sys.argv[3].split(","))
        finally:
            import shutil; shutil.rmtree(m.tmp, ignore_errors=True)
