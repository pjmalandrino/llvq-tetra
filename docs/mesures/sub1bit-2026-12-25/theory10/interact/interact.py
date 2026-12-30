"""LINES.md: does the clean-map propagation predict the interaction contrast of four equal-byte allocations, and its change with context?
usage: interact.py lots | design | check A|B | fit A|B | noise A|B | predict A|B | evaluate A|B | report
A = Qwen3-0.6B-Base with the .5 b/w container in 55 groups (theory10/e1/keep/q_n0.5), B = the same model at independent GPTQ 3 bits (shuffle/w/q_g3i0).
Groups are numbered 1..55: k even = attention of block k/2 (blocks 1..27), k odd = MLP of block (k-1)/2 (blocks 0..27); block 0's attention is never coded (bench).
Bench convention as theory10/choice2: windows of 1,024, positions 1, 5, ... scored (256 a window), position 0 of the stream restored after every group.
Loaders and measure() copied from theory10/choice2/choice2.py and theory10/choice3q/choice3q.py (read only there)."""
import os, sys, json, hashlib, subprocess, re
os.environ.setdefault("DEV", "mps"); os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from lib import *            # torch, np, F, start, pe_, DEV, sb, MODELS, R, load_file, say, Path, time
torch.set_num_threads(2)
MODE = sys.argv[1]; ANC = sys.argv[2] if len(sys.argv) > 2 else "-"
TOP = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/interact"); RR = Path("/Users/pjmalandrino/llvq-sub1bit-runs")
T = 1024; NPOS = 256; N = 56; NM = 55; BS = 4; EPS = .05; PC = 8; MAPS = ("K0", "SC", "CM")
MLP = list(range(1, 56, 2)); ATT = list(range(2, 55, 2)); XY = ("ab", "ac", "bd", "cd")
SEALED = ("LINES.md", "PREDICT.md", "interact.py", "lots.json", "panels.json", "PREDICTIONS-A.csv", "PREDICTIONS-B.csv")
if MODE in ("evaluate", "report"):
    st = (TOP / "SEAL.sha256").read_text()
    for f in SEALED: assert hashlib.sha256((TOP / f).read_bytes()).hexdigest() in st, f"{f} not sealed"


def ids(split):
    assert split in ("train", "validation"), "the test split is closed"
    rev = MODELS["q"][1]; f = f"ids_{rev[:12]}_{split}.npy"
    for d in (R / "cache", R / "duel/cache"):
        if (d / f).exists(): return np.load(d / f)
    raise SystemExit("no cached token ids for " + split)


def lots():
    cal = sb.grid(ids("train"), 2048); va = sb.grid(ids("validation"), 2048)
    p11 = np.random.default_rng(11).permutation(len(cal)); p0 = np.random.default_rng(0).permutation(len(cal))
    used = set(p11[:240].tolist()) | set(p0[:32].tolist()) | set(p0[-2:].tolist())     # as theory10/refpoint: bench 0-31, GPTQ calibration 32-95, pilots' lots 0-239, the containers' calibration
    free = [int(c) for c in p11 if int(c) not in used]                                   # refpoint took free[0:34]
    ch_ = dict(FIT=np.array(free[34:50]), PRED=np.array(free[50:66]), EVAL=np.arange(64, 96))
    L = {k: (va if k == "EVAL" else cal)[v][:, :T].astype(np.int64) for k, v in ch_.items()}
    rec = {k: dict(split="validation" if k == "EVAL" else "train", chunks=[int(x) for x in v], sha256=hashlib.sha256(L[k].tobytes()).hexdigest()) for k, v in ch_.items()}
    f = TOP / "lots.json"
    if f.exists(): assert json.loads(f.read_text()) == rec, "lots changed"
    else: f.write_text(json.dumps(rec, indent=1))
    L["CHECK"] = va[0:32][:, :T].astype(np.int64); L["DRY"] = cal[np.array(free[66:68])][:, :T].astype(np.int64); return L


LOTS = lots()
if MODE == "lots": sys.exit(0)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clock(msg):
    with open(TOP / "clock.txt", "a") as f: f.write(f"{ANC} {subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {msg}\n")
def pack(r): return torch.stack(r[:3], -1).cpu().double().numpy()


# ---------------------------------------------------------------------------------------------------------- design
def served_bytes():
    """served bytes of each coded group (1..55) under each anchor, and of the original (bf16, 2 bytes a weight)"""
    shp = {"q": (2048, 1024), "k": (1024, 1024), "v": (1024, 1024), "o": (1024, 2048), "gate": (3072, 1024), "up": (3072, 1024), "down": (1024, 3072)}
    par = lambda k: sum(shp[t][0] * shp[t][1] for t in (("q", "k", "v", "o") if k % 2 == 0 else ("gate", "up", "down")))
    orig = {k: 2 * par(k) for k in range(1, N)}
    bits = {}
    for ln in (RR / "theory10/mask/log/build_q_n0.5.log").read_text().splitlines():
        m = re.search(r"saved (\d+) (mlp|attn) \[\('(\w+)', (\d+),", ln)
        if m: bits[2 * int(m.group(1)) + (1 if m.group(2) == "mlp" else 0)] = int(m.group(4))
    cA = {k: bits[k] / 8 for k in range(1, N)}
    WD = RR / "shuffle/w/q_g3i0"; cB = {}; lev = 0; PATHS = {t: t for t in shp}
    for l in range(28):
        x = load_file(str(WD / f"{l:02d}.safetensors"))
        for k, ts in ((2 * l, ("q", "k", "v", "o")), (2 * l + 1, ("gate", "up", "down"))):
            if k == 0: continue
            b_ = 0
            for t in ts:
                W = x[t].float(); r, c = W.shape; assert (r, c) == shp[t], (l, t, W.shape); X = W.view(r, c // 128, 128).sort(-1).values
                nl = int(((X[..., 1:] != X[..., :-1]).sum(-1) + 1).max()); lev = max(lev, nl); assert nl <= 8, (l, t, nl)
                b_ += r * c * 3 / 8 + r * (c // 128) * 4                                 # 3-bit codes; an fp16 step and an fp16 zero point a row and 128 columns (conservative: the zero point needs 3 bits)
            cB[k] = b_
    return dict(orig=orig, A=cA, B=cB, max_levels_B=lev)


if MODE == "design":
    assert not (TOP / "panels.json").exists()
    rng = np.random.default_rng(20261229); quads = []
    for menu in ("M1", "M2", "NOISE"):
        seen = set(); want = 8 if menu != "NOISE" else 2
        while sum(q["menu"] == menu for q in quads) < want:
            if menu == "M1" or (menu == "NOISE" and not any(q["menu"] == "NOISE" for q in quads)): a, b, c, d = (int(x) for x in rng.choice(MLP, 4, replace=False))
            else: a, d = (int(x) for x in rng.choice(ATT, 2, replace=False)); b, c = (int(x) for x in rng.choice(MLP, 2, replace=False))
            if frozenset((a, b, c, d)) in seen: continue
            seen.add(frozenset((a, b, c, d))); rest = [g for g in range(1, N) if g not in (a, b, c, d)]
            Ts = sorted(int(x) for x in rng.choice(rest, 3, replace=False)); rest2 = [g for g in rest if g not in Ts]; Th = sorted(Ts + [int(x) for x in rng.choice(rest2, 24, replace=False)])
            quads.append(dict(menu=menu, q=dict(a=a, b=b, c=c, d=d), T=dict(small=Ts, half=Th)))
    SB = served_bytes(); panels = []; allocs = {"A": [], "B": []}
    for qi, Q in enumerate(quads):
        g = Q["q"]
        for anc in ("A", "B"):
            inc = {x: SB["orig"][g[x]] - SB[anc][g[x]] for x in "abcd"}; assert inc["a"] == inc["d"] and inc["b"] == inc["c"], (qi, anc, inc)
        for ctx in ("small", "half"):
            al = {xy: sorted(Q["T"][ctx] + [g[xy[0]], g[xy[1]]]) for xy in XY}
            for anc in ("A", "B"):
                tot = {xy: sum(SB["orig"][k] - SB[anc][k] for k in al[xy]) for xy in XY}; assert len(set(tot.values())) == 1, (qi, ctx, anc, tot)
            panels.append(dict(id=f"q{qi:02d}{ctx[0]}", quad=qi, menu=Q["menu"], ctx=ctx, q=g, alloc=al, inc_bytes={anc: {xy: sum(SB["orig"][k] - SB[anc][k] for k in al[xy]) for xy in XY} for anc in ("A", "B")}))
    J = dict(seed=20261229, quads=quads, panels=panels, bytes=dict(orig={str(k): v for k, v in SB["orig"].items()}, A={str(k): v for k, v in SB["A"].items()}, B={str(k): v for k, v in SB["B"].items()}, max_levels_B=SB["max_levels_B"]))
    (TOP / "panels.json").write_text(json.dumps(J, indent=1)); clock(f"panels.json written {sha(TOP / 'panels.json')[:16]}")
    inc = lambda anc, k: SB["orig"][k] - SB[anc][k]
    say("increment of served bytes on restoring a group: A attention", inc("A", 2), "MLP", inc("A", 1), "| B attention", inc("B", 2), "MLP", inc("B", 1), "| distinct values A", len({inc("A", k) for k in range(1, N)}), "B", len({inc("B", k) for k in range(1, N)}), "| max levels a row-group in B", SB["max_levels_B"])
    for Q in quads: say(Q["menu"], Q["q"], "small", Q["T"]["small"], "half", len(Q["T"]["half"]))
    sys.exit(0)

PAN = json.loads((TOP / "panels.json").read_text()); PANELS = [p for p in PAN["panels"] if p["menu"] != "NOISE"]; NOISEP = [p for p in PAN["panels"] if p["menu"] == "NOISE"]
QUADS = sorted({p["quad"] for p in PANELS})


# ---------------------------------------------------------------------------------------------------------- models
if MODE in ("check", "fit", "noise", "predict", "evaluate"):
    assert ANC in ("A", "B")
    org = start("q"); cod = start("q"); PATHS = {t: f"self_attn.{t}_proj" for t in ("q", "k", "v", "o")} | {t: f"mlp.{t}_proj" for t in ("gate", "up", "down")}
    for M_ in (org, cod):
        for p_ in M_.parameters(): p_.requires_grad_(False)
    n = len(org.layers); assert 2 * n == N
    if ANC == "A":
        WD = TOP / "w/q_n0.5"
        for l in range(n):
            for nm in ([] if l == 0 else ["attn.product"]) + ["mlp.neurons"]:
                for t_, v in load_file(str(WD / f"{l:02d}.{nm}.safetensors")).items():
                    w_ = cod.layers[l].get_submodule(PATHS[t_]).weight; assert w_.shape == v.shape, (l, nm, t_); w_.data = v.float().to(DEV)
    else:
        WD = RR / "shuffle/w/q_g3i0"
        for l in range(n):
            x_ = load_file(str(WD / f"{l:02d}.safetensors")); assert len(x_) == (3 if l == 0 else 7), (l, list(x_))
            for t_, v in x_.items():
                w_ = cod.layers[l].get_submodule(PATHS[t_]).weight; assert w_.shape == v.shape, (l, t_); w_.data = v.float().to(DEV)
    E = (org.lm_head.weight if hasattr(org, "lm_head") else org.embed_tokens.weight).data; D = E.shape[1]; P = pe_(org, T); ix = torch.arange(1, T - 1, 4, device=DEV); assert len(ix) == NPOS

    def raw(M, k, h):
        b = M.layers[k // 2]; return b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=P)[0] if k % 2 == 0 else b.mlp(b.post_attention_layernorm(h))
    def fix0(h, c): return torch.cat([c[:, None], h[:, 1:]], 1)
    def readout(h, f, nxt):
        lq = (org.norm(h)[:, ix] @ E.T).log_softmax(-1); lp = (f @ E.T).log_softmax(-1); p = lp.exp()
        return (p * (lp - lq)).sum(-1), (lq.argmax(-1) == lp.argmax(-1)).float(), -lq.gather(-1, nxt[..., None])[..., 0]
    def empty():
        if DEV == "mps": torch.mps.empty_cache()

    @torch.no_grad()
    def clean_pass(Xb):
        h = org.embed_tokens(Xb); H = [h]
        for k in range(N): h = h + raw(org, k, h); H.append(h)
        return dict(H=H, c0=[x[:, 0] for x in H], f=org.norm(h)[:, ix])

    @torch.no_grad()
    def measure(name, sets, coded_base=True, nw=None):
        """REAL: coded_base: the anchor, a set = groups RESTORED to the original. else: the original, a set = groups CODED. returns sets x window x position x 3 (KL, top-1, CE), and the base's readout"""
        X = torch.from_numpy(LOTS[name]).to(DEV)[:nw]; out = np.zeros((len(sets), len(X), NPOS, 3)); anc = []
        for i in range(0, len(X), BS):
            Xb = X[i:i + BS]; c = clean_pass(Xb); H, c0 = c["H"], c["c0"]; nxt = Xb[:, ix + 1]
            if coded_base:
                A = [H[0], H[1]]; h = H[1]
                for k in range(1, N): h = fix0(h + raw(cod, k, h), c0[k + 1]); A.append(h)
            else: A = H
            a_ = pack(readout(A[N], c["f"], nxt)); anc.append(a_)
            for si, S in enumerate(sets):
                if not S: out[si, i:i + len(Xb)] = a_; continue
                S = set(S); k0 = min(S); h = A[k0]
                for k in range(k0, N): M = (org if k in S else cod) if coded_base else (cod if k in S else org); h = fix0(h + raw(M, k, h), c0[k + 1])
                out[si, i:i + len(Xb)] = pack(readout(h, c["f"], nxt))
            del A, H, c; empty()
        return out, np.concatenate(anc)

    @torch.no_grad()
    def prep(Xb):
        c = clean_pass(Xb); H = c["H"]
        c["cH"] = [None] + [raw(cod, k, H[k]) for k in range(1, N)]; c["oH"] = [None] + [H[k + 1] - H[k] for k in range(1, N)]; return c

    @torch.no_grad()
    def fitmaps(name):
        """the clean map of choice2: A = (G'G + .01 tr(G'G)/D I)^-1 G'E on the ORIGINAL stream, tokens 1 on; and its scalar cut s = tr(G'E)/tr(G'G) (no penalty)"""
        X = torch.from_numpy(LOTS[name]).to(DEV); GG = [np.zeros((D, D)) for _ in range(NM)]; GE = [np.zeros((D, D)) for _ in range(NM)]
        for i in range(0, len(X), BS):
            c = clean_pass(X[i:i + BS]); H = c["H"]
            for k in range(1, N):
                g_ = (H[k + 1] - H[k])[:, 1:].reshape(-1, D); e_ = raw(cod, k, H[k])[:, 1:].reshape(-1, D) - g_; GG[k - 1] += (g_.T @ g_).cpu().double().numpy(); GE[k - 1] += (g_.T @ e_).cpu().double().numpy()
            del c; empty()
        A = torch.stack([torch.from_numpy(np.linalg.solve(GG[m] + .01 * np.trace(GG[m]) / D * np.eye(D), GE[m])).float() for m in range(NM)])
        s = torch.tensor([np.trace(GE[m]) / np.trace(GG[m]) for m in range(NM)]).float(); return A, s

    @torch.no_grad()
    def propagate(c, Xb, sets, A, s, maps=MAPS):
        """PREDICTED, no assembled model: the coded group k answers a stream h by coded(H_k) + [orig(h) - orig(H_k)] M_k, M = I (K0), (1 + s_k) I (SC), I + A_k (CM);
        a restored group answers orig(h). The three maps ride in one batch. returns sets x maps x window (mean KL over positions)"""
        B = len(Xb); nm = len(maps); H, c0, cH, oH = c["H"], c["c0"], c["cH"], c["oH"]; nxt = Xb[:, ix + 1].repeat(nm, 1); f = c["f"].repeat(nm, 1, 1)
        def step(k, h, restored):
            o = raw(org, k, h); cc = c0[k + 1].repeat(nm, 1)
            if restored: return fix0(h + o, cc)
            dG = o - oH[k].repeat(nm, 1, 1); parts = []
            for j, m in enumerate(maps):
                d_ = dG[j * B:(j + 1) * B]; parts.append(d_ if m == "K0" else d_ * (1 + s[k - 1]) if m == "SC" else d_ + d_ @ A[k - 1])
            return fix0(h + cH[k].repeat(nm, 1, 1) + torch.cat(parts), cc)
        base = [None] * (N + 1); h = H[1].repeat(nm, 1, 1); k0s = {min(S) for S in sets}
        for k in range(1, N):
            if k in k0s: base[k] = h
            h = step(k, h, False)
        out = np.zeros((len(sets), nm, B))
        for si, S in enumerate(sets):
            S = set(S); k0 = min(S); h = base[k0]
            for k in range(k0, N): h = step(k, h, k in S)
            out[si] = readout(h, f, nxt)[0].mean(-1).view(nm, B).cpu().double().numpy()
        del base, h; return out

    @torch.no_grad()
    def pairs_pass(c, Xb, pairs, A):
        """PREDICTED (P5): KL at the ORIGINAL with only the groups of U coded, each coded group answered by the clean map as in propagate(). returns pairs x window"""
        B = len(Xb); H, c0, cH, oH = c["H"], c["c0"], c["cH"], c["oH"]; nxt = Xb[:, ix + 1]; out = np.zeros((len(pairs), B))
        for pi, U in enumerate(pairs):
            k0 = min(U); h = H[k0]
            for k in range(k0, N):
                o = raw(org, k, h)
                if k in U: dG = o - oH[k]; h = fix0(h + cH[k] + dG + dG @ A[k - 1], c0[k + 1])
                else: h = fix0(h + o, c0[k + 1])
            out[pi] = readout(h, c["f"], nxt)[0].mean(-1).cpu().double().numpy()
        return out

    @torch.no_grad()
    def gram(c, Xb, groups=range(1, N), eps=EPS):
        """PREDICTED (P4): J_ij = 1/2 mean over positions of v_i' F v_j; v_i = d logits / d t_i at t = 0, the gate t_i moving group i of the ORIGINAL toward its coded weights
        (output orig + t (coded - orig) at the original's stream), propagated by the original; F = diag(p) - p p' at the original's logits.
        v_i by a central difference of the final normed state at t = +-eps, then through the unembedding. returns window x 55 x 55 (zeros outside groups)"""
        B = len(Xb); H, c0, cH, oH = c["H"], c["c0"], c["cH"], c["oH"]; dF = torch.zeros(NM, B, NPOS, D, device=DEV)
        for i in groups:
            e = cH[i] - oH[i]; h = torch.cat([fix0(H[i] + oH[i] + eps * e, c0[i + 1]), fix0(H[i] + oH[i] - eps * e, c0[i + 1])])
            for k in range(i + 1, N): h = fix0(h + raw(org, k, h), c0[k + 1].repeat(2, 1))
            fn = org.norm(h)[:, ix]; dF[i - 1] = (fn[:B] - fn[B:]) / (2 * eps)
        Jw = torch.zeros(B, NM, NM, dtype=torch.float64)
        for w in range(B):
            acc = torch.zeros(NM, NM, device=DEV)
            for p0 in range(0, NPOS, PC):
                p = (c["f"][w, p0:p0 + PC] @ E.T).softmax(-1); V = dF[:, w, p0:p0 + PC].permute(1, 0, 2) @ E.T     # PC x 55 x vocab
                m = (V * p[:, None]).sum(-1); acc += (torch.bmm(V * p[:, None], V.transpose(1, 2)) - m[:, :, None] * m[:, None, :]).sum(0)
            Jw[w] = acc.cpu().double() / NPOS / 2
        del dF; return Jw.numpy()


# ---------------------------------------------------------------------------------------------------------- stages
if MODE == "check":
    torch.manual_seed(0); t0_ = time.perf_counter(); _, anc = measure("CHECK", [])
    ref = (np.load(RR / "theory10/mask/windows/run_q_n0.5.npz")["joint"][:, 0] if ANC == "A" else np.load(RR / "unify3/F-threebits/gpu/windows/f3_q_g3i0.npz")["joint"])
    gap = np.abs(anc.mean(1)[:, 0] - ref).max(); say(f"{ANC}: anchor's joint KL on the bench's 32 validation windows {anc.mean((0, 1))[0]:.4f}, stored {ref.mean():.4f}, largest window gap {gap:.5f}, seconds {time.perf_counter() - t0_:.0f}"); assert gap < 2e-3, "joint KL does not reproduce"
    X = torch.from_numpy(LOTS["DRY"]).to(DEV); c = prep(X); A_, s_ = fitmaps("DRY"); A_ = A_.to(DEV); s_ = s_.to(DEV)
    allr = list(range(1, N)); t0_ = time.perf_counter(); o = propagate(c, X, [allr, [g for g in allr if g != 9], [g for g in allr if g != 30]], A_, s_); say("all restored -> KL (K0, SC, CM)", o[0].mean(1).round(6).tolist(), "| seconds for 3 sets x 3 maps x 2 windows", round(time.perf_counter() - t0_, 1)); assert o[0].max() < 1e-3
    ex, _ = measure("DRY", [[9], [30]], coded_base=False); say("one coded group (9, 30) by propagation", o[1:].mean(2).round(5).tolist(), "exact singles", ex[:, :, :, 0].mean((1, 2)).round(5).tolist()); assert np.abs(o[1:].mean(2) - ex[:, :, :, 0].mean((1, 2))[:, None]).max() < 1e-3 * max(1, ex[:, :, :, 0].mean())
    t0_ = time.perf_counter(); real, _ = measure("DRY", [[3, 9, 20, 30, 41], sorted(set(range(1, 30, 2)) | {9, 20})]); t1_ = time.perf_counter(); pr = propagate(c, X, [[3, 9, 20, 30, 41], sorted(set(range(1, 30, 2)) | {9, 20})], A_, s_); t2_ = time.perf_counter()
    say("two allocations, real KL", real[:, :, :, 0].mean((1, 2)).round(4).tolist(), "predicted (K0, SC, CM; maps fitted on these 2 windows)", pr.mean(2).round(4).tolist(), f"| seconds real {t1_ - t0_:.1f}, predicted {t2_ - t1_:.1f}")
    t0_ = time.perf_counter(); J5 = gram(c, X, groups=(9, 30, 31)); J2 = gram(c, X, groups=(9, 30, 31), eps=.02); t1_ = time.perf_counter(); sel = [8, 29, 30]
    say("Gram entries (9, 30, 31) eps .05", J5.mean(0)[np.ix_(sel, sel)].round(6).tolist(), "eps .02", J2.mean(0)[np.ix_(sel, sel)].round(6).tolist(), f"seconds {t1_ - t0_:.1f}"); assert np.abs(J5.mean(0)[np.ix_(sel, sel)] - J2.mean(0)[np.ix_(sel, sel)]).max() < .02 * np.abs(J5.mean(0)[np.ix_(sel, sel)]).max()
    for i in (9, 30):
        tt = .05; H, c0 = c["H"], c["c0"]; kl = 0.
        for sg in (1, -1):
            h = fix0(H[i] + c["oH"][i] + sg * tt * (c["cH"][i] - c["oH"][i]), c0[i + 1])
            for k in range(i + 1, N): h = fix0(h + raw(org, k, h), c0[k + 1])
            kl += float(readout(h, c["f"], X[:, ix + 1])[0].mean()) / 2
        q = tt * tt * float(J5.mean(0)[i - 1, i - 1]); say(f"group {i}: KL at gates +-{tt} (mean) {kl:.3e}, t^2 J_ii {q:.3e}, ratio {kl / q:.4f}"); assert abs(kl / q - 1) < .05
    say("CODE CHECK PASS", ANC, "peak GB", round(torch.mps.driver_allocated_memory() / 2 ** 30, 1) if DEV == "mps" else "")

if MODE == "fit":
    t0_ = time.perf_counter(); A_, s_ = fitmaps("FIT"); torch.save(dict(A=A_, s=s_), TOP / f"maps-{ANC}.pt"); say(ANC, "clean maps on FIT, seconds", round(time.perf_counter() - t0_, 1), "| scalar cut s by group:", s_.numpy().round(3).tolist())
    clock(f"maps-{ANC}.pt written {sha(TOP / f'maps-{ANC}.pt')[:16]}, {time.perf_counter() - t0_:.0f} s")

if MODE == "noise":
    """resolution before the seal: REAL C of the two NOISE quadruplets (not panels) on FIT, both contexts, window bootstrap"""
    assert not (TOP / f"noise-{ANC}.npz").exists(); t0_ = time.perf_counter(); sets = [p["alloc"][xy] for p in NOISEP for xy in XY]
    ms, anc = measure("FIT", sets); kl = ms[:, :, :, 0].mean(2).reshape(len(NOISEP), 4, -1); np.savez(TOP / f"noise-{ANC}.npz", kl=kl, anchor=anc[:, :, 0].mean(1))
    Cw = kl[:, 0] - kl[:, 1] - kl[:, 2] + kl[:, 3]; rng = np.random.default_rng(5); bs = np.array([Cw[:, rng.integers(0, Cw.shape[1], Cw.shape[1])].mean(1) for _ in range(2000)])
    for i, p in enumerate(NOISEP): say(ANC, p["id"], p["ctx"], f"C {Cw[i].mean():+.5f} window-bootstrap SE {bs[:, i].std():.5f} on 16 FIT windows (about {bs[:, i].std() / 2 ** .5:.5f} on 32); brackets {(kl[i, 0] - kl[i, 1]).mean():+.5f} {(kl[i, 2] - kl[i, 3]).mean():+.5f}; mean D {kl[i].mean():.4f}")
    clock(f"noise-{ANC}.npz written {sha(TOP / f'noise-{ANC}.npz')[:16]}, {time.perf_counter() - t0_:.0f} s")

if MODE == "predict":
    assert not (TOP / f"pred-{ANC}.npz").exists(); mp = torch.load(TOP / f"maps-{ANC}.pt"); A_, s_ = mp["A"].to(DEV), mp["s"].to(DEV)
    sets = [p["alloc"][xy] for p in PANELS for xy in XY]; pairs = [sorted((p["q"][x], p["q"][y])) for qi in QUADS for p in [next(p for p in PANELS if p["quad"] == qi)] for x, y in (("a", "b"), ("c", "d"), ("a", "c"), ("b", "d"))]
    X = torch.from_numpy(LOTS["PRED"]).to(DEV); W = len(X); PD = np.zeros((len(sets), 3, W)); PP = np.zeros((len(pairs), W)); JW = np.zeros((W, NM, NM)); sec = dict(prep=0., gram=0., prop=0., pairs=0.)
    for i in range(0, W, BS):
        Xb = X[i:i + BS]; t0_ = time.perf_counter(); c = prep(Xb); t1_ = time.perf_counter(); JW[i:i + BS] = gram(c, Xb); empty(); t2_ = time.perf_counter()
        PP[:, i:i + BS] = pairs_pass(c, Xb, pairs, A_); t3_ = time.perf_counter(); PD[:, :, i:i + BS] = propagate(c, Xb, sets, A_, s_); t4_ = time.perf_counter()
        for k_, v in zip(("prep", "gram", "pairs", "prop"), (t1_ - t0_, t2_ - t1_, t3_ - t2_, t4_ - t3_)): sec[k_] += v
        say(ANC, "PRED windows", i + len(Xb), "of", W, {k_: round(v) for k_, v in sec.items()}); del c; empty()
    np.savez(TOP / f"pred-{ANC}.npz", PD=PD, PP=PP, JW=JW, sec=np.array([sec[k_] for k_ in ("prep", "gram", "pairs", "prop")]))
    # the hashed table of predicted contrasts, every predictor, every panel
    J = JW.mean(0); rows = ["panel,quad,menu,ctx,a,b,c,d,P0,P1_K0,P2_SC,P3_CM,P4_Gram,P5_pairsCM," + ",".join(f"{m}_D_{xy}" for m in ("P1", "P2", "P3", "P4") for xy in XY)]
    for pi, p in enumerate(PANELS):
        g = p["q"]; d3 = PD[4 * pi:4 * pi + 4].mean(-1); Cm = d3[0] - d3[1] - d3[2] + d3[3]; G = lambda x, y: J[g[x] - 1, g[y] - 1]
        qi = QUADS.index(p["quad"]); pp = PP[4 * qi:4 * qi + 4].mean(-1); C5 = pp[0] + pp[1] - pp[2] - pp[3]; C4 = 2 * (G("a", "b") + G("c", "d") - G("a", "c") - G("b", "d"))
        dg = [float(u @ J @ u) for u in [np.array([0. if k in p["alloc"][xy] else 1. for k in range(1, N)]) for xy in XY]]
        cells = [p["id"], p["quad"], p["menu"], p["ctx"], g["a"], g["b"], g["c"], g["d"]] + [f"{v:.7f}" for v in [0., *Cm, C4, C5]] + [f"{d3[xi, j]:.6f}" for j in range(3) for xi in range(4)] + [f"{v:.6f}" for v in dg]
        rows.append(",".join(str(x) for x in cells))
    (TOP / f"PREDICTIONS-{ANC}.csv").write_text("\n".join(rows) + "\n"); clock(f"pred-{ANC}.npz {sha(TOP / f'pred-{ANC}.npz')[:16]}; PREDICTIONS-{ANC}.csv {sha(TOP / f'PREDICTIONS-{ANC}.csv')}; seconds {sec}")
    say(ANC, "PREDICT DONE, seconds", sec, "| Gram's level 1'J1", round(float(J.sum()), 4))

if MODE == "evaluate":
    assert not (TOP / f"eval-{ANC}.npz").exists(); clock("EVALUATE opened"); t0_ = time.perf_counter(); sets = [p["alloc"][xy] for p in PANELS for xy in XY]
    ms, anc = measure("EVAL", sets); np.savez(TOP / f"eval-{ANC}.npz", D=ms.mean(2).astype(np.float64), anchor=anc.mean(1)); clock(f"eval-{ANC}.npz written {sha(TOP / f'eval-{ANC}.npz')[:16]}, {time.perf_counter() - t0_:.0f} s")
    say(ANC, "EVALUATE anchor", anc.mean((0, 1)).round(4).tolist(), len(sets), "allocations, seconds", round(time.perf_counter() - t0_, 1), "EVALUATE DONE")
