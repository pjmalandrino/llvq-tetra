"""CPU. usage: encode.py hess <draw> | enc <draw>      option cache of the independent world: every matrix under T, int4 rounded, int4 GPTQ"""
from harness import *
torch.set_num_threads(6)
GRP = (("qkv", ("q", "k", "v")), ("o", ("o",)), ("gu", ("gate", "up")), ("down", ("down",)))
def pack4(q):
    q = q.to(torch.uint8).reshape(q.shape[0], -1, 2); return (q[..., 0] | (q[..., 1] << 4)).numpy().reshape(-1)
def grid(W):
    """served grid: embedquant::quantize_affine(4, 128)"""
    do, di = W.shape; x = W.half().float().view(do, di // 128, 128); mn, mx = x.amin(-1), x.amax(-1); s = ((mx - mn) / 15.).half().float(); s = torch.where(s > 0, s, torch.ones_like(s)); return s, mn.half().float()
def rnd(x, s, b): z = (x - b) / s; f = z.floor(); return (f + (z - f >= .5)).clamp(0, 15)
def rec(q, s, b): return pack4(q), s.reshape(-1).numpy().astype(np.float16), b.reshape(-1).numpy().astype(np.float16)
def w_round(W):
    s, b = grid(W); do, di = W.shape; q = rnd(W.half().float().view(do, di // 128, 128), s[..., None], b[..., None]).view(do, di); return rec(q, s, b)
def factor(H, damp=.01):
    H = H.clone(); d = torch.diagonal(H).clone(); dead = d == 0; H[dead, dead] = 1; perm = torch.argsort(torch.diagonal(H), descending=True); H = H[perm][:, perm]; n = len(H); H[range(n), range(n)] += damp * float(torch.diagonal(H).mean())
    return perm, torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
def w_gptq(W, Fa, bs=128):
    """GPTQ whose codes live on the SERVED grid: f16 step and f16 bias fixed on the original weights"""
    perm, U = Fa; s, b = grid(W); g = torch.arange(W.shape[1]) // 128; X = W.T.contiguous().clone()[perm]; S = s.T[g][perm]; B = b.T[g][perm]; Q = torch.empty_like(X); c = len(X)
    for a in range(0, c, bs):
        e = min(a + bs, c); X1 = X[a:e].clone(); U1 = U[a:e, a:e]; Er = torch.empty_like(X1)
        for i in range(e - a):
            q = rnd(X1[i], S[a + i], B[a + i]); Q[a + i] = q; er = (X1[i] - (q * S[a + i] + B[a + i])) / U1[i, i]; Er[i] = er
            if i + 1 < e - a: X1[i + 1:].addr_(U1[i, i + 1:], er, alpha=-1)
        if e < c: X[e:].addmm_(U[a:e, e:].T, Er, alpha=-1)
    O = torch.empty_like(Q); O[perm] = Q; return rec(O.T.contiguous(), s, b)
def matquant(pairs, stem):
    pin, pout = D_ / f"{stem}.in.safetensors", D_ / f"{stem}.out.safetensors"; t = {}
    for n, (w, h) in pairs.items(): t[f"{n}.weight"] = np.ascontiguousarray(w, np.float32); t[f"{n}.hessian"] = np.array(h, np.float64)
    nsave(t, str(pin)); r = subprocess.run([str(MQ), "--arm", "tetra", "--in", str(pin), "--out", str(pout), "--seed", "0"], env=dict(os.environ, LLVQ_THREADS="6"), capture_output=True, text=True); assert r.returncode == 0, r.stderr
    o = nload(str(pout)); side = json.loads(Path(str(pout) + ".json").read_text()); [os.unlink(p) for p in (pin, pout, str(pout) + ".json")]; return {n: o[f"{n}.weight"] for n in pairs}, side
def main():
    MODE, DR = sys.argv[1], int(sys.argv[2]); HP = D_ / f"H{DR}"; HP.mkdir(exist_ok=True); (D_ / f"opt{DR}").mkdir(exist_ok=True)
    assert sha(MQ) == MQSHA; clk = {}
    def tick(k, a): clk[k] = clk.get(k, 0) + time.time() - a
    if MODE == "hess":
        X = torch.from_numpy(dclm(DR)); net = Net("cpu"); a = time.time()
        with torch.no_grad():
            h = net.embed(X)
            for l in range(NL):
                H = {k: 0. for k, _ in GRP}
                for i in range(0, len(X), 4):
                    g = {}; y = h[i:i + 4]; y = y + net.attn(l, y, net.W[l], g); y = y + net.mlp(l, y, net.W[l], g); h[i:i + 4] = y
                    for k in H: z = g[k].reshape(-1, g[k].shape[-1]); H[k] = H[k] + (z.T @ z).double()
                nsave({k: (v / X.numel()).numpy() for k, v in H.items()}, str(HP / f"{l:02d}.safetensors")); say("block", l)
        clk["hessians"] = time.time() - a
    else:
        net = Net("cpu")
        for l in range(NL):
            if optfile(DR, l).exists(): continue
            H = nload(str(HP / f"{l:02d}.safetensors")); out = {}; sd = []
            for k, ts in GRP:
                a = time.time(); got, side = matquant({t: (net.W[l][t].numpy(), H[k]) for t in ts}, f"mq{DR}"); tick("tetra", a); out |= {f"T.{t}": got[t] for t in ts}; sd.append(side)
                a = time.time(); R4 = {t: w_round(net.W[l][t]) for t in ts}; tick("int4_round", a); a = time.time(); Fa = factor(torch.from_numpy(H[k])); G4 = {t: w_gptq(net.W[l][t], Fa) for t in ts}; tick("int4_gptq", a)
                for w, d in (("r", R4), ("g", G4)):
                    for t in ts: out[f"{w}.{t}.packed"], out[f"{w}.{t}.scales"], out[f"{w}.{t}.biases"] = d[t]
            nsave(out, str(optfile(DR, l)) + ".part"); os.rename(str(optfile(DR, l)) + ".part", optfile(DR, l)); say("block", l, {k: round(v, 1) for k, v in clk.items()})
            if l == 0: (D_ / "sidecar_example.json").write_text(json.dumps(sd, indent=1))
    import resource; clk["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9; clk["date"] = date(); clk["threads"] = 6
    (D_ / f"clock_{MODE}{DR}.json").write_text(json.dumps(clk)); say("DONE", clk)
if __name__ == "__main__": main()
