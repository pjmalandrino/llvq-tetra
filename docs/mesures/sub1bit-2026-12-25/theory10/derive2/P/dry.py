"""CPU dry check of cut24.py and swap.py on a TINY RANDOM Qwen3 (28 layers, D 32, vocabulary 211) and random tokens. No real weights, no text. A fake 'lib' stands in for theory5/lib.py (as N/dry.py), so curv.py, frozen.py, cut24.py and swap.py run unchanged.
usage: dry.py cut | swap | exact | split | main"""
import os, sys, types, time, copy; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=32, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa")
base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (1. if "o_proj" not in n and "down" not in n else 1.6))
    base.embed_tokens.weight.normal_(0, .35)
L = types.ModuleType("lib"); t_ = time.perf_counter(); L.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time,
    pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)); sys.modules["lib"] = L
MODE = sys.argv[1]; sys.path.insert(0, str(Path(__file__).parent)); import cut24, swap, pcommon, curv as _cv, frozen; from swap import *; from cut24 import cut, corner, con
torch.set_num_threads(4); EPS_ = .1
def code(kind):
    """'sign': every coded matrix moved toward its sign code. 'writer': only the last matrix, (I + M) W, so that J_E = A J_F exactly with A = M'"""
    out = torch.zeros(55, D, D); g = torch.Generator().manual_seed(3)
    for l in range(28):
        for t, pth in PATHS.items():
            if l == 0 and t in "qkvo": continue
            w = cod.layers[l].get_submodule(pth).weight; o = org.layers[l].get_submodule(pth).weight.data
            if kind == "sign": w.data = (1 - EPS_) * o + EPS_ * o.sign() * o.abs().mean()
            elif t in ("o", "down"): M = torch.randn(D, D, generator=g) * .05 - .1 * torch.eye(D); w.data = o + M @ o; out[(2 * l if t == "o" else 2 * l + 1) - 1] = M.T
    return out
def fit(X):
    """interact.py's fitmaps, same formula"""
    c = clean_pass(X); H = c["H"]; A = []; s = []
    for k in range(1, N): g = (H[k + 1] - H[k])[:, 1:].reshape(-1, D).double(); e = raw(cod, k, H[k])[:, 1:].reshape(-1, D).double() - g; GG = g.T @ g; A.append(torch.linalg.solve(GG + .01 * GG.trace() / D * torch.eye(D).double(), g.T @ e).float()); s.append((g * e).sum() / GG.trace())
    return torch.stack(A), torch.stack(s).float()
for m_ in (_cv, frozen, cut24, swap): m_.empty = lambda: None
empty = lambda: None; X = torch.randint(0, 211, (4, T)); EXA = code("writer" if MODE == "exact" else "sign"); FITX = torch.randint(0, 211, (4, T)); A, s = fit(FITX); fl = lambda x: (1e6 * np.asarray(x)).round(2).tolist()
if MODE == "cut":
    c = with_maps(clean_pass(X), A)
    for id_, kd in (("q13s", "real"), ("q13s", "map"), ("q07s", "real")):
        p = PP[id_]; q, T_ = p["q"], ctx(p); P = Panel(c, q, T_, kd); o = cut(P, HH := .2); r = split_panel(c, q, T_, kd)[0]; say(id_, kd, "largest gap a position against frozen.split_panel: GN, NL, FIXED", [f"{np.abs(o[..., j] - r[..., j]).max():.1e}" for j in range(3)])
        m = o.mean((0, 2)); C = con(corner(P)); say("  windows (1e-6): GN", fl(m[:, 0]), "FIXED", fl(m[:, 2]), "DIRECT", fl(m[:, 1] - m[:, 2]), "C", fl(C), "closure GN + NL - C", fl(m[:, 0] + m[:, 1] - C))
        q2 = q | {"b": q["c"], "c": q["b"]}; say("  planted bug, b and c exchanged at the corners: closure becomes", fl(m[:, 0] + m[:, 1] - con(corner(Panel(c, q2, T_, kd)))))
        h1 = cut(P, .1).mean((0, 2)); say("  h = .1 minus h = .2, DIRECT (1e-6)", fl(h1[:, 1] - h1[:, 2] - m[:, 1] + m[:, 2]))
if MODE in ("swap", "exact"):
    c = clean_pass(X); id_ = "q13s"; p = PP[id_]; q, T_ = p["q"], ctx(p); u, v = NODES[1]
    if MODE == "exact":
        nd = Node(c, q, T_, u, v, EXA); ops = operators(q.values(), EXA, s); Y = signed(pair_rows(nd, ops, ETA)[0]); Y2 = signed(pair_rows(nd, ops, ETA, True)[0]); say("PLANTED TRUTH, writer-only errors, J_E = A J_F exactly: DIRECT (1e-6)", fl(Y[:, 0]), "swap 1", fl(Y[:, 1]), "swap 2", fl(Y2[:, 1]), "relative gap swap 1", f"{np.abs(Y[:, 1] - Y[:, 0]).max() / np.abs(Y[:, 0]).max():.1e}", "swap 2", f"{np.abs(Y2[:, 1] - Y[:, 0]).max() / np.abs(Y[:, 0]).max():.1e}")
        say("  SC, An, and the means of |AS|, |ES|, |GS| over 8 seeds (1e-6)", fl(Y[:, 2]), fl(Y[:, 3]), [fl(np.abs(Y[:, 4 + 8 * i:12 + 8 * i]).mean(1)) for i in range(3)])
        nf = Node(c, q, T_, u, v, A); y = signed(pair_rows(nf, operators(q.values(), A, s), ETA)[0]); say("  the FITTED A on the same planted model (ridge .01, other tokens): swap 1", fl(y[:, 1])); sys.exit()
    G, mt = gate(c, id_, A, s); nd = Node(c, q, T_, u, v); ops = operators(q.values(), A, s); Y, M = pair_rows(nd, ops, ETA); S = signed(Y)
    for _ in (0,):                                                                                         # planted bugs
        bad = np.array([1., 1., 1., 1.]); say("planted bug, pair signs dropped: DIRECT moves by", f"{np.abs(np.tensordot(bad, Y, (0, 0))[:, 0] - S[:, 0]).max() / np.sqrt((S[:, 0] ** 2).mean()):.2f} of its rms")
        class Bad(Node):
            def responses(s_, j, ks, eta, two=False): f = globals()["fix0"]; swap.fix0 = lambda h, c0: h; o = super().responses(j, ks, eta, two); swap.fix0 = f; return o
        b = signed(pair_rows(Bad(c, q, T_, u, v), ops, ETA)[0]); say("planted bug, position 0 of the source not reset: DIRECT moves by", f"{np.abs(b[:, 0] - S[:, 0]).max() / np.sqrt((S[:, 0] ** 2).mean()):.2f} of its rms")
    sys.path.insert(0, str(ND)); import dose; dose.empty = lambda: None; o = [dose.cut(dose.Dose(c, q, T_), u, v, h_, tj=[{k: torch.from_numpy(dose.skew(D, i, k).numpy()).T for k in q.values()} for i in (0, 1)]).mean(1) for h_ in (.1, .05)]; o = (4 * o[1] - o[0]) / 3; say("N's tangent dial at 90 degrees, s0 and s1 (1e-6)", fl(o[:, 4:6].T), "| ES0, ES1 here", fl(S[:, [COL.index("ES0"), COL.index("ES1")]].T))
    f = np.abs((np.sqrt(M[..., 1]) - 0)).max(); say("columns", len(COL), "norms finite", bool(np.isfinite(M).all()), f"|A|/|E| rms {np.sqrt(M[..., 1].sum() / M[..., 0].sum()):.2f}")
def square(nd, eta):
    """pair -> B x (square, align): g_j cov_q(z[J_F d], z[J_E d]) and g_j cov_q(z[d], z[J_E d]), pushed forward from the output of k by central differences at the node; M1's linearised UP"""
    out = {}; B = nd.P.B
    for x, y, _ in PAIRS:
        j, k = sorted((nd.q[x], nd.q[y])); e, f = nd.responses(j, {k}, eta)[k]; ej = raw(cod, j, nd.h[j]) - raw(org, j, nd.h[j]); h = fix0(nd.h[j + 1].repeat(2, 1, 1) + torch.cat([eta * ej, -eta * ej]), nd.c["c0"][j + 1].repeat(2, 1))
        for i in range(j + 1, k): h = nd.step(i, h, 2)
        d = (h[:B] - h[B:]) / (2 * eta); V = []
        for t in (f, d, e):
            m = .01 * nd.h[k + 1][:, 1:].norm() / t[:, 1:].norm(); h = fix0(nd.h[k + 1].repeat(2, 1, 1) + torch.cat([m * t, -m * t]), nd.c["c0"][k + 1].repeat(2, 1))      # a push of 1 % of the stream, whatever the size of t: float32
            for i in range(k + 1, N): h = nd.step(i, h, 2)
            z = org.norm(h)[:, ix]; V.append((z[:B] - z[B:]) / (2 * m))
        out[j, k] = np.array([[nd.g[j] * covp((nd.f[w] @ E.T).softmax(-1), V[i][w] @ E.T, V[2][w] @ E.T).mean() for i in (0, 1)] for w in range(B)])
    return out
if MODE == "split":
    # planted: every coded group is (1 + b) times its original, b = -a contraction, +a expansion; then one group alone flipped
    c = clean_pass(X); q, T_ = PP["q13s"]["q"], ctx(PP["q13s"]); u, v = NODES[1]; prs = [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS]; kf = max(q.values()); a = .05
    def scale(sg):
        for k in range(1, N): t = "o" if k % 2 == 0 else "down"; cod.layers[k // 2].get_submodule(PATHS[t]).weight.data = (1 + sg(k) * a) * org.layers[k // 2].get_submodule(PATHS[t]).weight.data
    for l in range(28):
        for pth in PATHS.values(): cod.layers[l].get_submodule(pth).weight.data = org.layers[l].get_submodule(pth).weight.data.clone()      # no other error left: the sign code of the other matrices would not be a contraction
    for nm, sg in (("contraction -a F everywhere", lambda k: -1), ("expansion +a F everywhere", lambda k: 1), (f"contraction, group {kf} alone expands", lambda k: 1 if k == kf else -1)):
        scale(sg); nd = Node(c, q, T_, u, v); ops = operators(q.values(), torch.stack([sg(k) * a * torch.eye(D) for k in range(1, N)]), torch.tensor([sg(k) * a for k in range(1, N)])); Y = pair_rows(nd, ops, 1.)[0]; S = square(nd, 1.); gp = max(float((e - sg(k) * a * f).norm() / (a * f).norm()) for j, k in prs for e, f in [nd.responses(j, {k}, 1.)[k]]); say("   check of the plant, largest |J_E d - (+-a) J_F d| / |a J_F d|", f"{gp:.1e}"); assert gp < .02; up = Y[..., COL.index("E_up")]; sa = np.stack([S[p] for p in prs]); say("PLANTED", nm, "| pairs (j, k)", prs, "| expected sign of the square", [sg(k) for _, k in prs]); ok_ = all((np.sign(sa[i, :, 0]) == sg(k)).all() for i, (_, k) in enumerate(prs))
        say("   square, a pair, mean of 4 windows (1e-6)", fl(sa[..., 0].mean(1)), "signs right in every pair and window:", ok_, "smallest |square| over pairs and windows", f"{np.abs(sa[..., 0]).min():.1e}", "| align", fl(sa[..., 1].mean(1)), "| square + align", fl(sa.sum(-1).mean(1)), "| E_up", fl(up.mean(1)), f"| rms gap of E_up to square + align {np.sqrt(((up - sa.sum(-1)) ** 2).mean() / (up ** 2).mean()):.3f} | E own, up, rest, total", [fl(Y[i, :, [COL.index(n) for n in ("E_own", "E_up", "E_rest", "E")]].mean(1)) for i in range(4)], f"| largest window share of the square", round(float((np.abs(sa[..., 0]) / np.abs(sa[..., 0]).sum(1, keepdims=True)).max()), 2), f"| closure {WORST[0]:.1e}"); assert ok_
    # planted bugs: the closure must stop the run, or the frozen state must catch it
    Z = Y.copy(); Z[2, 1, COL.index("E_up")] *= -1
    try: closure(Z); say("planted bug, E_up of one pair and window flipped: NOT CAUGHT")
    except SystemExit as e_: say("planted bug, E_up of one pair and window flipped:", e_)
    old = nd.off; nd.off = lambda g: old((max(g),)); W0 = pair_rows(nd, ops, ETA)[0]; say("planted bug, j never switched off: the closure cannot see it (E_up becomes", fl(W0[:, :, COL.index("E_up")].mean(1)), "), the state check does, relative gap", round(float((nd.off((min(q.values()), kf)) - Panel(c, q, T_, "real").run([pt(q, u, v) | {min(q.values()): 0., kf: 0.}], "full")[0]).norm() / (nd.f - old((min(q.values()), kf))).norm()), 3)); sys.exit()
if MODE == "main":
    import tempfile, shutil; tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); say("seal check, folder without LINES.md:")
    def refused():
        try: check_seal(tmp); return "ACCEPTED"
        except SystemExit as e: return "REFUSED: " + str(e)
    say(refused())
    for f in HERE:
        if f != "LINES.md": shutil.copy(PD / f, tmp / f)
    (tmp / "LINES.md").write_text("x"); (tmp / "SEAL.sha256").write_text("\n".join([f"{sha(tmp / f)}  {f}" for f in HERE] + [f"{sha(f)}  {f}" for f in OUTSIDE])); say("complete seal:", "accepted" if check_seal(tmp) is None else "?"); (tmp / "lot.json").write_text("{}"); say("lot.json changed:", refused())
    toks = np.random.default_rng(0).integers(0, 211, (40, 2048)); cut24.OUT = swap.OUT = _cv.TOP = tmp; ch = [3, 5, 7, 9]; x = toks[np.array(ch)][:, :T].astype(np.int64); lot_ = dict(split="train", chunks=ch, sha256=hashlib.sha256(x.tobytes()).hexdigest()); (tmp / "lot.json").write_text(json.dumps(lot_)); mp = dict(A=A, s=s)
    for m_ in (cut24, swap): m_.sb = types.SimpleNamespace(grid=lambda a, n: toks); m_.ids = lambda sp: None; m_.load_anchor = lambda a: None; m_.windows = lambda n, w: FITX[:w]; m_.NW = 4; m_.read_lot = lambda g, p_, nw: read_lot(g, tmp / "lot.json", nw); m_.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")}); m_.torch.load = lambda f: mp
    c = with_maps(clean_pass(FITX), A); p = PP["q17h"]; r = {kd: 1e3 * split_panel(c, p["q"], ctx(p), kd)[0].mean(2).mean(0) for kd in ("real", "map")}; cut24.REF = {kd: np.stack([z[:, 1], z[:, 1] - z[:, 2]], 1) for kd, z in r.items()}; cut24.ref_C = lambda: con(corner(Panel(c, p["q"], ctx(p), "real")))
    keep = [q_ for q_ in cut24.Q24 if q_["id"] in ("n00", "n21")]; cut24.Q24 = keep; cut24.H01 = ["n21"]; swap.Q8 = ["q12s", "q08s"]
    for st in ("gate", "real", "map", "step"): cut24.main(st)
    for st in ("gate", "one", "two"): swap.main(st)
    for st in ("real", "map", "step", "one", "two"): z = np.load(tmp / f"{st}.npz"); say(st, {k: z[k].shape for k in z.files}, "NaN left", {k: int(np.isnan(z[k]).sum()) for k in z.files if z[k].dtype.kind == "f"})
    z = np.load(tmp / "real.npz"); m = z["O"].mean((1, 3)); K = z["K"]; say("real: C of the corners against GN + NL (1e-6)", fl((K[:, 0] - K[:, 1] - K[:, 2] + K[:, 3]).mean(1)), fl((m[..., 0] + m[..., 1]).mean(1))); shutil.rmtree(tmp)
