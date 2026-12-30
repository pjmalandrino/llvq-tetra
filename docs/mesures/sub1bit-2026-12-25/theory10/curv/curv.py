"""curv: exact split of the four-allocation contrast C into output-geometry curvature (GN) and network curvature (NL).
Loaders, group definition, position-0 rule and readout copied from ../interact/interact.py (read only there).
Groups 1..55: k even = attention of block k/2, k odd = MLP of block (k-1)/2; block 0's attention never coded.
g(u,v) = KL at t_a = u, t_d = 1-u, t_b = v, t_c = 1-v (t = 0 restored, 1 coded). C = g00 - g01 - g10 + g11 = int int g_uv.
g_uv = E[z_u' F(q) z_v] + E[(q-p)' z_uv]. Paths: 'w' weights orig + t s (coded - orig); 'o' output gate (1-t) orig(h) + t coded(h);
'm' the clean-map propagated model of P3 with an output gate t."""
import os, sys, json, hashlib, subprocess
os.environ.setdefault("DEV", "mps"); os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from lib import *            # torch, np, F, start, pe_, DEV, sb, MODELS, R, load_file, say, Path, time
from torch.func import functional_call
torch.set_num_threads(2); torch.set_grad_enabled(False)
TOP = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/curv"); RR = Path("/Users/pjmalandrino/llvq-sub1bit-runs"); IT = RR / "theory10/interact"
T = 1024; NPOS = 256; N = 56; BS = 4; EPS = .05
XY = ("ab", "ac", "bd", "cd"); CORNERS = [(0, 0, 1, 1), (0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 0, 0)]        # (t_a, t_b, t_c, t_d) at (u,v) = 00, 01, 10, 11 = allocations T+ab, T+ac, T+bd, T+cd
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clock(msg):
    with open(TOP / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {msg}\n")
def ids(split):
    assert split in ("train", "validation"), "the test split is closed"
    f = f"ids_{MODELS['q'][1][:12]}_{split}.npy"
    for d in (R / "cache", R / "duel/cache"):
        if (d / f).exists(): return np.load(d / f)
    raise SystemExit("no cached token ids for " + split)
def lot(name):
    if name == "CHECK": return sb.grid(ids("validation"), 2048)[0:32][:, :T].astype(np.int64)
    rec = json.loads((IT / "lots.json").read_text())[name]; x = sb.grid(ids(rec["split"]), 2048)[np.array(rec["chunks"])][:, :T].astype(np.int64)
    assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"]; return x
PAN = json.loads((IT / "panels.json").read_text())

org = start("q"); cod = start("q"); PATHS = {t: f"self_attn.{t}_proj" for t in ("q", "k", "v", "o")} | {t: f"mlp.{t}_proj" for t in ("gate", "up", "down")}
for M_ in (org, cod):
    for p_ in M_.parameters(): p_.requires_grad_(False)
E = (org.lm_head.weight if hasattr(org, "lm_head") else org.embed_tokens.weight).data; D = E.shape[1]; P = pe_(org, T); ix = torch.arange(1, T - 1, 4, device=DEV)
FULL = {}                                                                                                    # coded weights of the anchor at s = 1
def load_anchor(anc):
    """A = .5 b/w container; B = GPTQ 3 bits; C = 1.0 b/w container of refpoint's N2 (theory7a/w/Q06, refpoint/ADDENDUM-1.md)"""
    FULL.clear()
    for l in range(28):
        if anc == "B": x = load_file(str(RR / f"shuffle/w/q_g3i0/{l:02d}.safetensors"))
        else:
            wd = TOP / "w/q_n0.5" if anc == "A" else RR / "theory7a/w/Q06"
            x = {t: v for nm in ([] if l == 0 else ["attn.product"]) + ["mlp.neurons"] for t, v in load_file(str(wd / f"{l:02d}.{nm}.safetensors")).items()}
        assert len(x) == (3 if l == 0 else 7), (l, list(x))
        for t, v in x.items(): assert v.shape == org.layers[l].get_submodule(PATHS[t]).weight.shape; FULL[l, t] = v.float().to(DEV)
    if anc != "B":
        # gauge of the container's attention factors: it stores v about 4,000 times the original's norm and o about 4,000 times smaller (gate3.log). One scalar a k/v head, v / a and o * a,
        # leaves the group's function unchanged and puts v at the original's norm; without it a straight path in weight space leaves the model by a factor of 1,000.
        for l in range(1, 28):
            v0 = org.layers[l].self_attn.v_proj.weight.data.view(8, 128, 1024); v = FULL[l, "v"].view(8, 128, 1024); a_ = (v.flatten(1).norm(dim=1) / v0.flatten(1).norm(dim=1))
            FULL[l, "v"] = (v / a_[:, None, None]).view(1024, 1024); FULL[l, "o"] = (FULL[l, "o"].view(1024, 16, 128) * a_.repeat_interleave(2)[None, :, None]).view(1024, 2048)
    set_scale(1.)
def set_scale(s):
    for (l, t), v in FULL.items(): o = org.layers[l].get_submodule(PATHS[t]).weight.data; cod.layers[l].get_submodule(PATHS[t]).weight.data = v if s == 1 else o + s * (v - o)

def raw(M, k, h):
    b = M.layers[k // 2]; return b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=P)[0] if k % 2 == 0 else b.mlp(b.post_attention_layernorm(h))
def raw_t(k, h, t):
    """group k with weights orig + t (cod - orig)"""
    if t == 0: return raw(org, k, h)
    if t == 1: return raw(cod, k, h)
    bo, bc = org.layers[k // 2], cod.layers[k // 2]; mo, mc = (bo.self_attn, bc.self_attn) if k % 2 == 0 else (bo.mlp, bc.mlp)
    w = {n_: o_ + t * (c_ - o_) for (n_, o_), (_, c_) in zip(mo.named_parameters(), mc.named_parameters()) if n_.endswith("_proj.weight")}
    if k % 2 == 0: return functional_call(mo, w, (), dict(hidden_states=bo.input_layernorm(h), attention_mask=None, position_embeddings=P))[0]
    return functional_call(mo, w, (bo.post_attention_layernorm(h),))
def fix0(h, c): return torch.cat([c[:, None], h[:, 1:]], 1)

def clean_pass(Xb):
    h = org.embed_tokens(Xb); H = [h]
    for k in range(N): h = h + raw(org, k, h); H.append(h)
    c = dict(H=H, c0=[x[:, 0] for x in H], f=org.norm(h)[:, ix], nxt=Xb[:, ix + 1], B=len(Xb)); c["lp"] = [(c["f"][w] @ E.T).log_softmax(-1) for w in range(c["B"])]; return c
def add_map(c, A): c["A"] = A; c["cH"] = [None] + [raw(cod, k, c["H"][k]) for k in range(1, N)]; c["oH"] = [None] + [c["H"][k + 1] - c["H"][k] for k in range(1, N)]

def group(c, k, h, t, path, rep):
    if t == 0: return raw(org, k, h)
    if path == "w": return raw_t(k, h, t)
    if path == "o":
        if t == 1: return raw(cod, k, h)
        o = raw(org, k, h); return o + t * (raw(cod, k, h) - o)
    o = raw(org, k, h); oH = c["oH"][k].repeat(rep, 1, 1); return o + t * (c["cH"][k].repeat(rep, 1, 1) - oH + (o - oH) @ c["A"][k - 1])
def stream(c, tmap, points, path):
    """tmap: group -> t of the groups that are the same at every point (missing = 1); points: list of {group: t}. returns points x B x NPOS x D final normed states"""
    q = set(points[0]); k0 = min(q); h = c["H"][1]; B = c["B"]; np_ = len(points)
    if any(tmap.get(k, 1) != 0 for k in range(1, k0)):
        for k in range(1, k0): h = fix0(h + group(c, k, h, tmap.get(k, 1), path, 1), c["c0"][k + 1])
    else: h = c["H"][k0]
    h = h.repeat(np_, 1, 1)
    for k in range(k0, N):
        cc = c["c0"][k + 1].repeat(np_, 1)
        if k not in q: g = group(c, k, h, tmap.get(k, 1), path, np_)
        else:
            g = torch.empty_like(h); by = {}
            for i, pt in enumerate(points): by.setdefault(pt[k], []).append(i)
            for t, I in by.items():
                hh = h.view(np_, B, T, D)[I].reshape(-1, T, D); g.view(np_, B, T, D)[I] = group(c, k, hh, t, path, len(I)).view(len(I), B, T, D)
        h = fix0(h + g, cc)
    return org.norm(h)[:, ix].view(np_, B, NPOS, D)
def pt(q, u, v): return {q["a"]: u, q["d"]: 1 - u, q["b"]: v, q["c"]: 1 - v}

def kl3(c, f):
    """KL, top-1, CE a window, f: B x NPOS x D"""
    out = np.zeros((c["B"], 3))
    for w in range(c["B"]):
        lp = c["lp"][w]; lq = (f[w] @ E.T).log_softmax(-1); out[w] = [float((lp.exp() * (lp - lq)).sum(-1).mean()), float((lq.argmax(-1) == lp.argmax(-1)).float().mean()), float(-lq.gather(-1, c["nxt"][w][:, None]).mean())]
    return out
def cov(q, x, y): return float(((q * (x - (q * x).sum(-1, keepdim=True))) * y).sum(-1).mean())
def split(c, w, f, fu, fv, fuv, z0=None):
    """one window at one node: GN = E cov_q(z_u, z_v), NL = E (q-p)'z_uv, A1 = E cov_q(z_u0, z_v0), A1b = E cov_p(z_u, z_v), KL"""
    lp = c["lp"][w]; lq = (f @ E.T).log_softmax(-1); q = lq.exp(); p = lp.exp(); zu = fu @ E.T; zv = fv @ E.T
    r = [cov(q, zu, zv), float((((q - p) @ E) * fuv).sum(-1).mean())]
    r += [cov(q, *z0), cov(p, zu, zv)] if z0 is not None else [np.nan, cov(p, zu, zv)]
    return r + [float((p * (lp - lq)).sum(-1).mean())]
GL = {2: ([.5 - 3 ** -.5 / 2, .5 + 3 ** -.5 / 2], [.5, .5]), 3: ([.5 - .15 ** .5, .5, .5 + .15 ** .5], [5 / 18, 8 / 18, 5 / 18])}

def intact_dirs(c, q, path):
    """f_u0, f_v0: derivatives of the final normed state at the intact model along u (a up, d down) and v (b up, c down); central difference at +-EPS"""
    a, b, c_, d = (q[x] for x in "abcd"); z = dict.fromkeys((a, b, c_, d), 0.); e = EPS
    f = stream(c, dict.fromkeys(range(1, N), 0), [z | {a: e, d: -e}, z | {a: -e, d: e}, z | {b: e, c_: -e}, z | {b: -e, c_: e}], path); return (f[0] - f[1]) / (2 * e), (f[2] - f[3]) / (2 * e)
def a0(c, dirs): return [cov(c["lp"][w].exp(), dirs[0][w] @ E.T, dirs[1][w] @ E.T) for w in range(c["B"])]
def nodes(c, q, tmap, path, dirs, nq=2, h=.1):
    """returns nodes x B x 5 (split) in the order u outer, v inner"""
    X = GL[nq][0]; out = np.zeros((nq * nq, c["B"], 5)); S = [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for i, (u, v) in enumerate((u, v) for u in X for v in X):
        f = stream(c, tmap, [pt(q, u + h * x, v + h * y) for x, y in S], path)
        fu = (f[1] + f[2] - f[3] - f[4]) / (4 * h); fv = (f[1] - f[2] + f[3] - f[4]) / (4 * h); fuv = (f[1] - f[2] - f[3] + f[4]) / (4 * h * h)
        for w in range(c["B"]): out[i, w] = split(c, w, f[0, w], fu[w], fv[w], fuv[w], (dirs[0][w] @ E.T, dirs[1][w] @ E.T) if dirs else None)
    return out
def corners(c, q, tmap, path):
    f = stream(c, tmap, [dict(zip((q["a"], q["b"], q["c"], q["d"]), x)) for x in CORNERS], path); return np.stack([kl3(c, f[i]) for i in range(4)])
def wq(nq): w = np.array(GL[nq][1]); return np.outer(w, w).ravel()
def empty(): torch.mps.empty_cache()
