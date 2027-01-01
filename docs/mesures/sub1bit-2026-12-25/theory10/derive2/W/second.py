"""The fixed-source and structure networks of ../S/ and ../V/ on a second object: the .970 b/w container of the hand recipe, untrained. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_w.sh):  second.py ref    (the container's own forward on the build's 128 calibration windows against the 28 stream errors the build logged; writes ref.json, relative gaps only)
                                               second.py gate   (after ref; 1 train window outside every lot: loader against the recipe's own loader, identities, sizes, times, never a loss, a distance nor J)
                                               second.py run    (after the seal: the 16 train windows of ../V/lot2.json, writes second.npz)
      (CPU, already done once)                 second.py manifest   (hashes of the container's files, writes container.json)
../S/structure.py, ../H/derived.py and what they import are used unchanged; nothing is written in their folders, nor in the container's."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
import json, subprocess, time, copy, hashlib, types
from pathlib import Path
WD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/W"); D2 = WD.parent; SD, VD = D2 / "S", D2 / "V"; sys.path[:0] = [str(WD), str(SD)]
CON = Path("/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/build/gate/uniform28"); RECIPE = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
import numpy as np, torch, structure as st, derived as dv, gain, fixed; from structure import answer, standin, recon, Road; from derived import members, real, CONF; from fixed import sha; from gain import no_term, logq, metrics
HERE = ("LINES.md", "SPEC.md", "second.py", "read_second.py", "run_w.sh", "container.json", "ref.json", "gate.pass"); OUTSIDE = (VD / "lot2.json", VD / "confirm.npz", SD / "structure.py", SD / "struct.npz") + st.CHAIN
CODE = lambda: "".join(sha(p) for p in (WD / "second.py", WD / "container.json", VD / "lot2.json", SD / "structure.py") + st.CHAIN)
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (WD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (WD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [WD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == WD else str(f)
        if not f.exists() or seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent, absent from SEAL.sha256, or changed")
    if json.loads((WD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the networks. Group kinds: 0 = F original, 1 = Q coded, 2 = CUT
NETS = ("REAL", "FS", "CUT", "RECON", "NORESP"); TOL = 1e-5; TOLR = 1e-4; NEUR, CHAN, RANK = 1464, 480, dict(q=336, k=240); S0 = 3       # nat; sizes a block; first block that reads a stored first position. TOLR: relative, on the logged stream errors
def noresp(net, H, src, on):
    """no group answers the damage: h_{k+1} = fix[ H_{k+1} + sum over the coded groups i <= k of E_i(h*_i) ], the a = -1 network of ../T/ on `full`. In a partial set the original groups do not answer either"""
    s = torch.zeros_like(H[1])
    for k in range(1, net.N): s = s + net.zero(src[k]) if k in on else s
    return H[net.N] + s
def nets(net, H, src, val, on, see=None):
    """the last streams, in the order of NETS. REAL and FS are the functions of ../H/derived.py, CUT and RECON those of ../S/structure.py"""
    yield real(net, H, on, see); yield dv.forward(net, H, src, no_term, on); yield answer(net, H, *standin(net, val, 2), on); yield answer(net, H, *recon(net, val), on); yield noresp(net, H, src, on)
CHK = ("R = Q - REAL", "R = F - FS", "plain coded forward of F/fixed.py - REAL", "fixed sources of F/fixed.py - FS", "R = 0 in every group - NORESP")
def second_routes(net, H, src, val, on, see=None):
    """the same five networks by other programs, in the order of CHK, with the index in NETS of what each must give"""
    md = lambda q: ["o"] + [q if k in on else "o" for k in range(1, net.N)]; every = frozenset(range(1, net.N)); zero = {k: val[1 if k in on else 0][k] for k in val[0]}
    yield 0, answer(net, H, *standin(net, val, 1), on); yield 1, answer(net, H, *standin(net, val, 0), on, see); yield 0, fixed.forward(net, H, md("r"), src); yield 1, fixed.forward(net, H, md("f"), src); yield 4, answer(net, H, lambda k, h: torch.zeros_like(h), zero, every)
def solo(net, c, k): return fixed.metrics(net, c, fixed.forward(net, c["H"], fixed.only(k, "r", net.N), None, k0=k))[0]        # group k coded alone, plain coded forward. Before k the stream is the clean one

# ---- the container
def files():
    f = [CON / "result.json"] + [CON / d / f"{d_}_{l:02d}.{e}" for d, d_, e, a in (("recon", "block", "safetensors", 0), ("channels", "channels", "npz", 0), ("sink", "sink", "npz", S0 - 1)) for l in range(a, 28)]; assert all(x.exists() for x in f); return f
def manifest():
    out = WD / "container.json"; assert not out.exists(), f"{out} exists"; out.write_text(json.dumps({str(f.relative_to(CON)): sha(f) for f in files()}, indent=1)); print(len(files()), "files hashed")
def read_container():
    """-> block -> dict of its coded matrices, stored k, v, h, its value channels and T. Every file against container.json"""
    from safetensors.torch import load_file; j = json.loads((WD / "container.json").read_text()); assert len(j) == 1 + 28 + 28 + 26 and all(sha(CON / f) == h for f, h in j.items()), "the container changed"; P = {}
    for l in range(28):
        r = {k[len(f"layers.{l}."):]: v for k, v in load_file(str(CON / f"recon/block_{l:02d}.safetensors")).items()}; z = np.load(CON / f"channels/channels_{l:02d}.npz"); p = dict(w={t: r.pop(L.PATHS[t] + ".weight") for t in "qkvo"} | {t: r.pop(L.PATHS[t] + ".weight") for t in ("gate", "up", "down")}, rows=z["rows"], T=z["T"], h=None, k0=None, v0=None)
        if l >= S0 - 1: s = np.load(CON / f"sink/sink_{l:02d}.npz"); p["h"] = torch.from_numpy(s["h"])
        if l >= S0: p["k0"], p["v0"] = (torch.from_numpy(s[t]) * r.pop(f"sink.{t}_norm.weight") for t in "kv")            # sink.py: the stored vector times its scale (1 here, nothing is trained)
        for n, x in r.items(): assert torch.equal(x, L.org.layers[l].get_parameter(n).cpu()), f"block {l}: {n} is not the original's"          # only the two norms of the block, and those of q and k, are left
        P[l] = p
    return P
def hook(M, l, k0, v0):
    """from block S0 on the key and the value of the first position are stored vectors: what the projection computes there is replaced"""
    for t, c in (("k_proj", k0), ("v_proj", v0)): getattr(M.layers[l].self_attn, t).register_forward_hook(lambda _m, _a, o, c=c.to(L.DEV): torch.cat([c.expand(len(o), 1, -1), o[:, 1:]], 1))
def span(W, r):
    """orthonormal basis of the column span of W, of rank r: W times a Gaussian block of r + 24 columns, its first r left singular vectors. numpy, because torch.linalg.svd of this machine does not converge on 16 of the 56 matrices. -> basis, singular value r + 1 over value r"""
    X = W.cpu().double(); u, s, _ = np.linalg.svd((X @ torch.randn(X.shape[1], r + 24, generator=torch.Generator().manual_seed(0), dtype=X.dtype)).numpy(), full_matrices=False); assert np.isfinite(u).all() and np.isfinite(s).all(); return torch.from_numpy(u[:, :r].copy()), float(s[r] / s[r - 1])
def turned(l, p, keep=None):
    """T v and o T^-1 of the ORIGINAL block, restricted to the value channels `keep` (default: the coder's). In the container's own coordinates, where the stored v0 lives"""
    o = lambda t: L.org.layers[l].get_submodule(L.PATHS[t]).weight.data.cpu().double(); T = torch.from_numpy(p["T"]).double(); g, d = T.shape[:2]; V, O = o("v"), o("o"); v = torch.einsum("gij,gjb->gib", T, V.view(g, d, -1)).reshape(V.shape); u = torch.einsum("aghi,gij->aghj", O.view(len(O), g, -1, d), torch.linalg.inv(T)); m = torch.zeros(g * d, dtype=torch.float64); m[torch.as_tensor(p["rows"] if keep is None else keep)] = 1
    return v * m[:, None], (u * m.view(g, 1, d)).reshape(O.shape)
def attach(P):
    """L.cod <- the container (block 0's attention too, for ref and gate: no network runs group 0). CUT: the original's blocks with the weights the coder's structure keeps"""
    global CUT, INFO; CUT = types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)); INFO = dict(ratio=np.zeros((28, 2)), back=np.zeros((28, 2))); put = lambda M, l, t, x: setattr(M.layers[l].get_submodule(L.PATHS[t]).weight, "data", x.float().to(L.DEV))
    for l, p in P.items():
        for t, x in p["w"].items(): put(L.cod, l, t, x)
        I = (p["w"]["gate"] != 0).any(1)
        for t in ("gate", "up", "down"): x = L.org.layers[l].get_submodule(L.PATHS[t]).weight.data.cpu(); put(CUT, l, t, x * (I[:, None] if t != "down" else I))
        for i, t in enumerate("qk"):
            Q, INFO["ratio"][l, i] = span(p["w"][t], RANK[t]); w = p["w"][t].double(); INFO["back"][l, i] = float((Q @ (Q.T @ w) - w).norm() / w.norm())
            if l: put(CUT, l, t, Q @ (Q.T @ L.org.layers[l].get_submodule(L.PATHS[t]).weight.data.cpu().double()))
        if l: v, o = turned(l, p); put(CUT, l, "v", v); put(CUT, l, "o", o)
        if l >= S0: hook(L.cod, l, p["k0"], p["v0"]); hook(CUT, l, p["k0"], p["v0"])
def container(P, h, pe):
    """the container's OWN forward, with the pieces used here: all 28 blocks coded, block 0's attention included, the first position free until it is stored (exit of block S0 - 1). Yields the stream after every block"""
    for l, p in P.items():
        b = L.cod.layers[l]; h = h + b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0]; h = h + b.mlp(b.post_attention_layernorm(h))
        if p["h"] is not None: h = torch.cat([p["h"].to(h.device).expand(len(h), 1, -1), h[:, 1:]], 1)
        yield h
def recipe(P):
    """the recipe's own loader and hooks, as its evaluator calls them (eval_lots.py: load_sink, then load_recon)"""
    sys.path.insert(0, str(RECIPE)); import sandbox as sb, sink; m = copy.deepcopy(L.org); sink.load_sink(m, CON / "sink"); n = sb.load_recon(m, CON / "recon"); assert n == 358, f"{n} tensors loaded, 358 expected"; return m
def against_recipe(P, X):
    """-> largest relative gap over the 28 exits and the positions between container() and the recipe's model on the tokens X"""
    m = recipe(P); out = []; hs = [b.register_forward_hook(lambda _m, _a, o: out.append(o.detach().clone())) for b in m.layers]; m(input_ids=X, use_cache=False); assert len(out) == 28
    return max(float(((a - b).norm(dim=-1) / b.norm(dim=-1)).max()) for a, b in zip(container(P, m.embed_tokens(X), L.pe_(m, X.shape[1])), out))

# ---- the real model
def load():
    global L; L = st.load(); st.L = L; return L
def note(m):
    with open(WD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def empty():
    if L.DEV == "mps": L.empty()
def setup(X):
    c, net, src, oH = gain.setup(X); H = c["H"]; net.M = (L.org, L.cod, CUT); return c, net, src, {0: oH} | {j: {k: net.raw(j, k, H[k]) for k in range(1, net.N)} for j in (1, 2)}
def lot2_windows():
    rec = json.loads((VD / "lot2.json").read_text()); assert rec["split"] == "train" and len(set(rec["chunks"])) == 16 and not set(rec["chunks"]) & set(json.loads((CON / "result.json").read_text())["calib_window_indices"]), "a window of lot2 calibrated the container"
    x = L.sb.grid(L.ids("train"), 2048)[np.array(rec["chunks"])][:, :L.T].astype(np.int64); assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"], "lot2 changed"; return x
def firsts(P, r):
    """the original's constants of the first position (key, value, leaving state of every block), formed again by the recipe's own sink.constants on the build's own draw of one-token sequences. The files hold k and h as they are, but v only turned and cut to the kept channels, so the original v0 has to be formed again. -> constants, worst relative gap to the files"""
    sys.path.insert(0, str(RECIPE)); import sink; a = r["args"]; assert a["firsts"] == 2048 and not a["firsts_vocab"]; ids = np.random.default_rng([a["seed"], 2]).choice(L.ids("train"), a["firsts"]); C = sink.constants(L.org, ids, L.pe_(L.org, 1)); rel = lambda x, y: float((x.cpu().double() - y.double()).norm() / y.double().norm()); g = []
    for l, p in P.items():
        if l >= S0 - 1: g.append(rel(C[l][2], p["h"]))
        if l >= S0: T = torch.from_numpy(p["T"]).double(); v = torch.einsum("gij,gj->gi", T, C[l][1].cpu().double().view(len(T), -1)).reshape(-1); m = torch.zeros_like(v); m[torch.as_tensor(p["rows"])] = 1; g += [rel(C[l][0], p["k0"]), rel(v * m, p["v0"])]
    return C, max(g)
def teacher(C):
    """the build's TEACHER: the original weights read through the hooks sink.py installs before the first block is coded. The stored key and value (the original's) from block S0 on, and the stored leaving state at the exit of blocks S0 - 1 and later"""
    M = types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)); [hook(M, l, C[l][0], C[l][1]) for l in range(S0, 28)]; return M
def do_ref(P):
    """Sandbox.step_train logs, after each block, |student - teacher|^2 / |teacher|^2 pooled over its 128 calibration windows of 2,048 train tokens, first position included. BOTH streams run through the model that carries sink.py's hooks: from the exit of block 2 on their first position is the same stored vector. Only relative gaps are printed and saved. Second row: the plain original as teacher, not what the build logs, kept to show what the first position weighs"""
    out = WD / "ref.json"; assert not out.exists(), f"{out} exists"; t0 = time.perf_counter(); r = json.loads((CON / "result.json").read_text()); assert r["args"]["seq_len"] == 2048 and len(r["calib_window_indices"]) == 128 and len(r["drift"]) == 28; X = L.sb.grid(L.ids("train"), 2048)[np.array(r["calib_window_indices"])].astype(np.int64); pe = L.pe_(L.org, 2048); S = np.zeros((2, 28, 2))
    C, cg = firsts(P, r); L.say(f"constants of the first position formed again, against the files, worst relative gap {cg:.1e} (tolerance {TOLR:.0e})"); M = teacher(C); step = lambda b, y: (lambda o: o[0] if isinstance(o, tuple) else o)(b(y, attention_mask=None, position_embeddings=pe))
    for w, x in enumerate(X):
        h = y = z = L.org.embed_tokens(torch.from_numpy(x[None]).to(L.DEV)); acc = []
        for l, h in enumerate(container(P, h, pe)):
            y, z = step(M.layers[l], y), step(L.org.layers[l], z)
            if l >= S0 - 1: y = torch.cat([C[l][2].expand(len(y), 1, -1), y[:, 1:]], 1)
            acc.append(torch.stack([torch.stack([(h - q).square().sum(), q.square().sum()]) for q in (y, z)], 0))
        S += torch.stack(acc, 1).cpu().double().numpy()
        if w % 32 == 31: L.say("ref window", w + 1, f"{time.perf_counter() - t0:.0f} s"); empty()
    G = S[..., 0] / S[..., 1] / np.array(r["drift"]) - 1; gap = np.abs(G[0]); ok = bool(gap.max() < TOLR and cg < TOLR)
    for n, g in zip(("the build's teacher (stored first position)", "the plain original as teacher"), G): L.say(f"signed relative gap to the logged number, blocks 0 to 27, {n}: " + " ".join(f"{x:+.1e}" for x in g))
    L.say("REF", "PASS" if ok else "FAIL", f"stream errors logged by the build against this loader, 28 blocks, worst relative gap {gap.max():.1e} (tolerance {TOLR:.0e}), at block {int(gap.argmax())}")
    if not ok: raise SystemExit(1)
    if L.DEV == "mps": out.write_text(json.dumps(dict(container=sha(WD / "container.json"), code=CODE(), gap=gap.tolist(), gap_plain_teacher=G[1].tolist(), constants_gap=cg, seconds=round(time.perf_counter() - t0)), indent=1))
def sizes():
    """what the two models in use keep. -> 2 x 28 x 6: neurons (-1: gate, up and down disagree), value rows, output columns (-1: not those of the channels file), rank of q and of k as given by the ratio test (block 0 of CUT: not coded, nan)"""
    w = lambda M, l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data; n = np.full((2, 28, 5), np.nan)
    for i, M in enumerate((L.cod, CUT)):
        for l, p in PARTS.items():
            a, b, d = (w(M, l, "gate") != 0).any(1), (w(M, l, "up") != 0).any(1), (w(M, l, "down") != 0).any(0); n[i, l, 0] = int(a.sum()) if bool((a == b).all() and (a == d).all()) else -1
            if i and not l: continue
            g, z = p["T"].shape[:2]; m = np.zeros(g * z, bool); m[p["rows"]] = True; v, o = ((w(M, l, t) != 0).any(x).cpu().numpy() for t, x in (("v", 1), ("o", 0))); full = np.repeat(m.reshape(g, 1, z), len(o) // (g * z), 1).ravel(); n[i, l, 1:3] = [v.sum() if (v == m).all() else -1, o.sum() if (o == full).all() else -1]
            for a, t in enumerate("qk"): n[i, l, 3 + a] = RANK[t] if span(w(M, l, t), RANK[t])[1] < 1e-2 else -1
    return n
def size_ok(n): return bool((n[:, :, 0] == NEUR).all() and (n[0, :, 1:] == [CHAN, 2 * CHAN, RANK["q"], RANK["k"]]).all() and (n[1, 1:, 1:] == n[0, 1:, 1:]).all())
def structure(P):
    G = {}; w = lambda M, l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data.cpu().double(); rel = lambda a, b: float((a - b).norm() / b.norm()); n = sizes(); L.say("sizes, container: neurons, value rows, output columns, rank q, rank k", sorted({tuple(int(x) for x in r) for r in n[0]}), "; CUT, blocks 1 to 27", sorted({tuple(int(x) for x in r) for r in n[1, 1:]}))
    G["sizes: container and CUT keep 1,464 neurons, 480 value channels (those of the channels file), ranks 336 and 240 (0 = yes)"] = (float(not size_ok(n)), .5); G["q and k of the container: singular value r + 1 over value r, worst of 56"] = (float(INFO["ratio"].max()), 1e-3); G["route (a): the basis gives the coded matrix back, relative, worst of 56"] = (float(INFO["back"].max()), 1e-4)
    a, z, e, f, c = [], [], [], [], []
    for l, p in P.items():
        I = (p["w"]["gate"] != 0).any(1)
        for t in ("gate", "up", "down"): x, y = ((w(M, l, t) if t != "down" else w(M, l, t).T) for M in (CUT, L.org)); a.append(float((x[I] - y[I]).abs().max())); z.append(float(x[~I].abs().max()))
        if not l: continue
        g, d = p["T"].shape[:2]; V, O = turned(l, p, np.arange(g * d)); V, O = V.view(g, d, -1), O.view(len(O), g, -1, d); V0, O0 = w(L.org, l, "v").view(g, d, -1), w(L.org, l, "o").view(len(O), g, -1, d); e.append(max(rel(O[:, i, j] @ V[i], O0[:, i, j] @ V0[i]) for i in range(g) for j in range(O.shape[2])))
        V, O = w(CUT, l, "v").view(g, d, -1), w(CUT, l, "o").view(len(O0), g, -1, d); T = torch.from_numpy(p["T"]).double(); m = torch.zeros(g * d, dtype=torch.float64); m[torch.as_tensor(p["rows"])] = 1; f.append(max(rel(O[:, i, 0] @ V[i], O0[:, i, 0] @ (torch.linalg.solve(T[i], (m.view(g, d)[i][:, None] * T[i]) @ V0[i]))) for i in range(g) if m.view(g, d)[i].any())); c.append(float((V.flatten() @ p["w"]["v"].double().flatten()) / V.norm() / p["w"]["v"].double().norm()))
    G["MLP: kept weights of CUT against the original's, largest difference"] = (max(a), 1e-30); G["MLP: removed weights of CUT, largest value"] = (max(z), 1e-30); G["v and o: all 1,024 channels kept, T v and o T^-1 give the original product, head by head, relative, worst"] = (max(e), 1e-4); G["v and o of CUT: the product against o T^-1 mask T v formed in the original coordinates, relative, worst"] = (max(f), 1e-4); G["v: the container's v lies in the coordinates T, 1 - cosine with v of CUT, worst block"] = (1 - min(c), .5); return G
def gate(X, P):
    """gaps between two routes to one number, never the number. Every network is computed, none of its losses, distances or J is printed or saved. -> checks, notes"""
    say = L.say; t0 = time.perf_counter(); G = structure(P); say("structure", f"{time.perf_counter() - t0:.0f} s"); G["loader against the recipe's own model (load_sink, load_recon), 28 block exits, worst position, relative"] = (against_recipe(P, X), 1e-3); empty(); say("recipe", f"{time.perf_counter() - t0:.0f} s"); c, net, src, val = setup(X); H = c["H"]; N = net.N; m = lambda h: fixed.metrics(net, c, h)[0].mean(); on = {v: members(v, N) for v in CONF}; R = []
    for v in CONF:
        r = [m(h) for h in nets(net, H, src, val, on[v])]
        for (a, h), nm in zip(second_routes(net, H, src, val, on[v]), CHK): G[f"{v}: {nm}, nat"] = (abs(m(h) - r[a]), 1e-6 if a < 4 else TOL)
    k = (1, 6, 55); G[f"groups {k} coded alone: from the clean stream at k against the whole forward, worst, nat"] = (max(abs(solo(net, c, i).mean() - m(fixed.forward(net, H, fixed.only(i, "r", N), src))) for i in k), 1e-6); G["the same against REAL of a set of one group, worst, nat"] = (max(abs(solo(net, c, i).mean() - m(real(net, H, frozenset([i])))) for i in k), 1e-6)
    d = torch.stack([(net.raw(j, 6, H[6]) - net.raw(j, 6, torch.cat([H[6][:, :1] * 1.5, H[6][:, 1:]], 1)))[:, 1:].abs().max() for j in (0, 1, 2)]).cpu().numpy(); G["block 3: the attention of the container and of CUT does not read the first position's state (stored): largest change, over the original's"] = (float(d[1:].max() / d[0]), 1e-3)
    Pn = copy.copy(net); Pn.raw = lambda w, k, h: L.raw((L.org, CUT, CUT)[w], k, h); pv = dict(val) | {1: val[2]}; ps = {k: val[2][k] - val[0][k] for k in val[2]}; e = []
    for v in CONF: q = [m(h) for h in nets(Pn, H, ps, pv, on[v])]; e.append(max(abs(q[2] - q[0]), abs(q[3] - q[1]), abs((q[2] - q[0]) - (q[1] - q[3]))))
    G["planted, coded = CUT: CUT against REAL, RECON against FS, J against 0, five sets, worst, nat"] = (max(e), TOL); del Pn, pv, ps, q; empty(); L.sync(); t = time.perf_counter()
    for v in CONF:
        see = Road(net, H), Road(net, H); fin = [bool(torch.isfinite(dv.metrics_t(net, c, h)).all()) for h in nets(net, H, src, val, on[v], see[0])]; assert len(fin) == len(NETS); answer(net, H, *standin(net, val, 0), on[v], see[1]); G[f"{v}: REAL and FS run to the end, outputs and stream sizes finite (0 = yes)"] = (float(not (all(fin[:2]) and all(np.isfinite(s.size).all() for s in see))), .5); R.append(f"note {v}: run to the end; " + ", ".join(f"{n} {'finite' if x else 'NOT finite'}" for n, x in zip(NETS, fin)))
    L.sync(); say("time, the 25 networks and 5 roads", f"{time.perf_counter() - t:.1f} s"); t = time.perf_counter(); fin = all(np.isfinite(solo(net, c, k)).all() for k in range(1, N)); L.sync(); say("time, the 55 groups coded alone", f"{time.perf_counter() - t:.1f} s"); G["the 55 groups coded alone: finite (0 = yes)"] = (float(not fin), .5); say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G, R
def run(X):
    out = WD / "second.npz"; assert not out.exists(), f"{out} exists"; t0 = time.perf_counter(); W = len(X); n = sizes(); R = np.zeros((W, len(CONF), len(NETS), 5, L.NPOS)); chk = np.zeros((W, len(CONF), len(CHK))); SO = np.zeros((W, 56, L.NPOS)); size = np.zeros((W, len(CONF), 2, 56, 2))
    for w in range(W):
        c, net, src, val = setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]
        for i, v in enumerate(CONF):
            on = members(v, net.N); lr = None; see = Road(net, H), Road(net, H)
            for a, h in enumerate(nets(net, H, src, val, on, see[0])): lq = logq(net, h); lr = lq if a == 0 else lr; R[w, i, a] = metrics(c, lq, lr); del h, lq
            for a, (b, h) in enumerate(second_routes(net, H, src, val, on, see[1])): chk[w, i, a] = abs(fixed.metrics(net, c, h)[0].mean() - R[w, i, b, 0].mean()); del h
            size[w, i] = see[0].size, see[1].size
            if not (chk[w, i] < TOL).all(): raise SystemExit(f"window {w}, {v}: an identity is off, gaps {chk[w, i]}. Nothing is written")
        for k in range(1, net.N): SO[w, k] = solo(net, c, k)
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, largest identity gap {chk[w].max():.1e} nat, finite {bool(np.isfinite(R[w]).all() and np.isfinite(SO[w]).all())}"); del c, net, src, val, H, lr, see; empty()
    ref = json.loads((WD / "ref.json").read_text()); np.savez(out, conf=CONF, nets=NETS, **{x: R[:, :, :, a] for a, x in enumerate(("kl", "top1", "ce", "klR", "top1R"))}, solo=SO, size=size, chk=chk, chk_names=CHK, sizes=n, size_ok=size_ok(n), ref_gap=ref["gap"], code=CODE(), ref_sha=sha(WD / "ref.json"), lot_sha=sha(VD / "lot2.json")); note(f"second.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def main(s):
    global PARTS
    if s not in ("manifest", "ref", "gate", "run"): raise SystemExit(__doc__)
    if s == "manifest": return manifest()
    if s == "run": check_seal()
    if s != "ref":
        if not (WD / "ref.json").exists(): raise SystemExit("ref.json is missing: run the stage ref first")
        assert json.loads((WD / "ref.json").read_text())["code"] == CODE(), "the code changed since the stage ref"
    load(); PARTS = read_container(); attach(PARTS); note(f"{s} opened on {L.DEV}")
    if s == "ref": return do_ref(PARTS)
    if s == "run": return run(lot2_windows())
    X = dv.gate_windows()[0]; w = json.loads((L.IT / "lots.json").read_text())["FIT"]["chunks"][:2]; assert not set(w) & set(json.loads((VD / "lot2.json").read_text())["chunks"]); G, R = gate(X, PARTS); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()] + R
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (WD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
