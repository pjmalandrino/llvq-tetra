"""Local prices of the v+o levels, block by block, with HAND's coded prefix. Definitions: SPEC.md. Reads WikiText-2 TRAIN only, never a validation token.
usage (through run_prices.sh, under the GPU lock): local_price.py gate1 | gate2 | prices
Dry run on the CPU: PRICE_DEV=cpu PRICE_TEST=3 PRICE_OUT=<scratch dir> local_price.py <stage> [last block]. The gates print identity gaps only."""
import sys, os
from pathlib import Path
PD = Path(__file__).resolve().parent; sys.path.insert(0, str(PD.parents[1] / "prices"))
from common import *                                     # prices/common.py, unchanged: windows, model, the builder's own box, S1's KL reader
from safetensors.torch import load_file
OUT = P / "pilot" if TEST else PD; (OUT / "blocks").mkdir(parents=True, exist_ok=True); STAGE = sys.argv[1]; LAST = int(sys.argv[2]) if len(sys.argv) > 2 else NB - 1
ARMS = ("SOLO", "ORIG", "FROZEN", "PAIR"); LV = LEV["vo"]; H0 = HL["vo"]; QK = LEV["qk"][HL["qk"]]; NH = LEV["mlp"][HL["mlp"]]; MLP = ("gate", "up", "down"); assert LV == [360, 480, 600, 720] and NH == 1464 and QK == (336, 240)
SRC_FILES = [Path(__file__).resolve(), Path(__file__).resolve().parents[2] / "prices/common.py"] + [SRC / f for f in ("recipe.py", "recipe_ch.py", "channels.py", "neurons.py", "metric.py", "metric_ls.py", "sink.py", "sandbox.py", "factor_duel.py")]
CODE = {str(p): sha(p.read_bytes()) for p in SRC_FILES}
empty = lambda: torch.mps.empty_cache() if DEV == "mps" else None
torch.set_grad_enabled(False)                            # the builder turns gradients on by itself where it needs them

# ---------------------------------------------------------------- float containers: they drop what the builder's drop and code nothing
nobits = lambda W: sb.bits_dict(0, W.size, 1)
skip = lambda stage, names: {n: (np.zeros_like(stage.items[n]), nobits(stage.items[n]), {}) for n in names}
def float_channels(stage, names):
    out = {}
    for n in names:
        W = stage.items[n]; What = np.zeros_like(W)
        if n.endswith(".v"): What[chan.rows] = W[chan.rows]
        else: assert n.endswith(".o"); What[:, chan.columns] = W[:, chan.columns]
        out[n] = (What, nobits(W), {})
    return out
class FloatNeurons:
    rank = 0                                             # neurons.Pick asks for `rank` and `count`
    def count(s, *_): return NH
    def __call__(s, stage, names):
        out = {}
        for n in names:
            W = stage.items[n]; I = nr.SET["I"]; What = np.zeros_like(W); ix = np.ix_(range(len(W)), I) if n.endswith(".down") else np.ix_(I, range(W.shape[1])); What[ix] = W[ix]; out[n] = (What, nobits(W), {})
        return out

# ---------------------------------------------------------------- set-up
cal, pr, ids = windows(); model = load(); head = model.embed_tokens.weight; logf = open(OUT / f"log/box_{STAGE}.log", "a") if (OUT / "log").exists() else open(os.devnull, "w")
V = model.embed_tokens(torch.from_numpy(pr).to(DEV))
if STAGE == "gate1": REF = finals_of(model, model.rotary_emb(V[:1], torch.arange(T, device=DEV)[None]), V, 0)          # before the first position is stored, as s1.py
box = make_box(model, OUT / f"w/box_{STAGE}", (lambda s: None) if STAGE != "prices" else (lambda s: print(f"[{time.perf_counter() - T0:7.1f}] {s}", file=logf, flush=True)))
start(box, cal, ids); pe, f = box.pe, box.firsts; prod, wn, chan = box.fn["products"], box.fn["whole-neurons"], box.fn["value-channels"]; assert chan is box.container and box.start_block == START
prod.ranks = dict(zip("qk", QK)); wn.kept, wn.index_bits = NH, 12; VS, VT = V, V; say("started")
params = dict(model.named_parameters())
att = lambda b, h, e: h + b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=e)[0]
def by4(g, *xs): return torch.cat([g(*(x[i:i + 4] for x in xs)) for i in range(0, len(xs[0]), 4)])

class Block:
    """one block, original weights, both streams at its door; the calls are those of sandbox.step_train and recipe.Recipe, in their order"""
    def __init__(s, L):
        s.L, s.b = L, model.layers[L]; s.mods = {t: s.b.get_submodule(p) for t, p in PATHS.items()}; s.st = getattr(s.b, "sink", None); s.W0 = {t: m.weight.detach().clone() for t, m in s.mods.items()}
        s.v0 = s.st.v.clone() if s.st is not None and s.st.v is not None else None
        box.L, box.base, box.energy, box.final = L, None, None, None; box.phases, box.rows = [[]], []
        box.teacher_out = box.forward_block(s.b, box.teacher); f["yt"] = box.block_firsts(s.b, f["xt"])
    def price_ready(s):
        s.mid = torch.cat([att(s.b, x[None], pe) for x in box.teacher]); s.mid1 = att(s.b, f["xt"], box.pe1)
    def restore(s):
        for t, m in s.mods.items(): m.weight.copy_(s.W0[t])
        if s.v0 is not None: s.st.v = s.v0.clone()
        box.after_qkv = False
    def put(s, w):
        for t, x in w.items(): s.mods[t].weight.copy_(x)
    def attention(s, c, coded, qk):
        """v and o at c channels, by the builder's cut and closed form of o. qk: weights of q and k to install before o is solved, None to install the codes made here, {} for the original's"""
        s.restore(); chan.count = c; box.fn["products"] = prod if qk is None else skip; box.fn["value-channels"] = chan if coded else float_channels
        rec = box._compress(s.L, s.mods, ("q", "k", "v"), box._hessian(box._inputs_of(s.b, s.mods["q"])) if coded else np.eye(1024))
        s.put({"v": rec["v"]} | ({t: rec[t] for t in "qk"} if qk is None else qk)); box.mid, box.mid1 = s.mid, s.mid1
        s.put(box._compress(s.L, s.mods, ("o",), box._hessian(box._inputs_of(s.b, s.mods["o"])) if coded else np.eye(2048))); box.check_cut(s.b)
    def mlp(s, coded, dose):
        """neurons chosen again on the present stream, then the closed form of down: neurons.Pick and metric_ls.DownLS"""
        box.fn["whole-neurons"] = wn if coded else FloatNeurons(); box.dose = dose
        s.put(box._compress(s.L, s.mods, ("gate", "up"), box._hessian(box._inputs_of(s.b, s.mods["gate"])) if coded else np.eye(1024)))
        s.put(box._compress(s.L, s.mods, ("down",), box._hessian(box._inputs_of(s.b, s.mods["down"])) if coded else np.eye(3072))); box.dose = False
    def now(s, ts): return {t: s.mods[t].weight.detach().clone() for t in ts}
    def branch(s, a, w):
        """the MLP branch with the weights w on the stream a"""
        keep = {t: s.mods[t].weight.data for t in MLP}
        for t in MLP: s.mods[t].weight.data = w[t]
        y = by4(lambda x: s.b.mlp(s.b.post_attention_layernorm(x)), a)
        for t in MLP: s.mods[t].weight.data = keep[t]
        return y
    def advance(s, coded):
        """both streams through the block: the original's, then HAND's if coded. The block keeps the weights of the student"""
        global VS, VT
        s.restore(); VT_ = by4(lambda x: s.b(x, attention_mask=None, position_embeddings=pe), VT); box.teacher = box.teacher_out; box.teacher_out = None
        if coded:
            z = np.load(HAND / f"sink/sink_{s.L:02d}.npz") if s.st is not None else {}; n = 0
            for k, x in load_file(str(HAND / f"recon/block_{s.L:02d}.safetensors")).items(): params[k].copy_(x); n += 1
            assert n == (13 if s.L >= START else 11), (s.L, n)
            for k in z: setattr(s.st, k, torch.from_numpy(z[k]).to(DEV))
            box.student = box.forward_block(s.b, box.student); f["xs"] = box.block_firsts(s.b, f["xs"]); VS = by4(lambda x: s.b(x, attention_mask=None, position_embeddings=pe), VS)
        else: box.student, f["xs"], VS = box.teacher, f["yt"], VT_
        f["xt"], f["yt"], VT = f["yt"], None, VT_; empty()
    def hand(s): return {t: x.to(DEV) for t, x in ((t, load_file(str(HAND / f"recon/block_{s.L:02d}.safetensors"))[f"layers.{s.L}.{p}.weight"]) for t, p in PATHS.items())}

# ---------------------------------------------------------------- errors
def err(y, t):
    """two errors of each window, positions 1 on: the builder's |y - t|^2 / |t|^2, and |N(y) - N(t)|^2 / width, N(x) = x / rms(x)"""
    y, t = y[:, 1:], t[:, 1:]; r = lambda x: x.square().mean(-1, keepdim=True).sqrt()
    return torch.stack([((y - t).square().sum(-1) / t.square().sum(-1)).mean(1), (y / r(y) - t / r(t)).square().mean(-1).mean(1)]).cpu().double().numpy()
def err1(y, t):
    """the builder's second term, on the held-out one-token sequences"""
    c = slice(f["fit"], None); y, t = y[c, 0], t[c, 0]; r = lambda x: x.square().mean(-1, keepdim=True).sqrt()
    return np.array([float((y - t).square().sum() / t.square().sum()), float((y / r(y) - t / r(t)).square().mean())])
def levels(B, order):
    """errors [2, order, arm, window] and the one-token term [2, order, arm]; the first level of `order` is HAND's and sets the frozen MLP"""
    b = B.b; assert order[0] == H0; org = {t: B.W0[t] for t in MLP}; B.restore(); qk = {t: x for t, x in B.hand().items() if t in "qk"}
    tgt = [(by4(lambda x: att(b, x, pe), VT), by4(lambda x: b(x, attention_mask=None, position_embeddings=pe), VT)), (B.mid1, f["yt"])]; E, E1, c = np.zeros((2, len(order), 4, len(VS))), np.zeros((2, len(order), 4)), {}
    for n, j in enumerate(order):
        B.attention(LV[j], False, qk)
        if j == H0:
            z = np.load(HAND / f"channels/channels_{B.L:02d}.npz")
            if not TEST: assert np.array_equal(z["rows"], chan.rows), f"block {B.L}: the 480 channels are not HAND's, the prefix is wrong"
        B.mlp(False, False); bm = B.now(MLP)
        for k, (x, e, (t_mid, t_out)) in enumerate(((VS, pe, tgt[0]), (f["xs"], box.pe1, tgt[1]))):
            a = by4(lambda q: att(b, q, e), x)
            if not n: c[k] = dict(a=a, F=B.branch(a, org), y=a + B.branch(a, bm)); c["w"] = bm
            h = c[k]; ys = (a, h["y"] + (a - h["a"]) + (B.branch(a, org) - h["F"]), a + B.branch(a, c["w"]), a + B.branch(a, bm))
            for q, y in enumerate(ys):
                if k: E1[:, n, q] = err1(y, t_out if q else t_mid)
                else: E[:, n, q] = err(y, t_out if q else t_mid)
    return E, E1
rel = lambda a, b: float((a - b).norm() / b.norm())

if STAGE == "gate1":
    # clean prefix, v+o alone, q and k the original's, coded: S1's stored prices
    S = np.load(SUB / "prices/s1.npz")["kl"]; res = {}
    for L in range(5):
        B = Block(L)
        if L in (3, 4):
            B.price_ready()
            for j in (0, 2):
                B.attention(LV[j], True, {}); k = kl_read(REF, {"x": finals_of(model, pe, VT, L)}, head)["x"]; want = S[3 * L + 1, j, :len(k)]; res[f"block {L} at {LV[j]}"] = float(np.abs(k / want - 1).max()); say("gate1", f"block {L} at {LV[j]}: worst relative gap to S1 over {len(k)} windows {res[f'block {L} at {LV[j]}']:.1e}")
        B.advance(False)
    ok = max(res.values()) < 1e-3
if STAGE == "gate2":
    LG = min(4, LAST); res = {}
    for L in range(LG + 1):
        B = Block(L)
        if L == LG:
            B.price_ready(); B.attention(LV[H0], True, None); B.mlp(True, True); h = B.hand(); z = np.load(HAND / f"channels/channels_{L:02d}.npz")
            for t in PATHS: res[f"build: {t}"] = rel(B.mods[t].weight, h[t])
            res["build: channels kept that differ"] = float(len(set(z["rows"]) ^ set(chan.rows))); res["build: turn T"] = float(np.linalg.norm(box.turn - z["T"]) / np.linalg.norm(z["T"]))
            if B.st is not None and B.st.v is not None: res["build: stored value"] = float(np.linalg.norm(B.st.v.cpu().numpy() - np.load(HAND / f"sink/sink_{L:02d}.npz")["v"]) / np.linalg.norm(B.st.v.cpu().numpy()))
            say("coded block done"); E, E1 = levels(B, [H0, 0, H0]); ref = E[:, 0, 3]; assert np.isfinite(E).all()
            for q in (1, 2): res[f"480: {ARMS[q]} against PAIR"] = float(np.abs(E[:, 0, q] / ref - 1).max())
            for q in range(4): res[f"480 again after 360: {ARMS[q]}"] = float(np.abs(E[:, 2, q] / E[:, 0, q] - 1).max())
            res["480 again after 360: one-token term"] = float(np.abs(E1[:, 2] / np.maximum(E1[:, 0], 1e-30) - 1).max()) if L < 2 else 0.
            assert (np.abs(E[:, 1] / E[:, 0] - 1) > 1e-6).all(), "360 and 480 give the same error: the level is not applied"
        else: B.advance(True)
    for k, v in res.items(): say("gate2", k, f"{v:.1e}")
    ok = max(res.values()) < 1e-6
if STAGE.startswith("gate"):
    say(STAGE, "PASS" if ok else "FAIL", f"{time.perf_counter() - T0:.0f} s, {sb.memory(DEV)}"); g = OUT / "gate.pass"; d = json.loads(g.read_text()) if g.exists() else {}
    d = {k: v for k, v in d.items() if v["code"] == CODE}
    if ok: d[STAGE] = dict(gaps=res, code=CODE, test=TEST); g.write_text(json.dumps(d, indent=1))
    raise SystemExit(0 if ok else 1)

if STAGE == "prices":
    order = [H0] + [j for j in range(len(LV)) if j != H0]
    for L in range(LAST + 1):
        t = time.perf_counter(); B = Block(L); o = OUT / f"blocks/{L:02d}.npz"
        if not o.exists():
            B.price_ready(); E, E1 = levels(B, order); inv = np.argsort(order); E, E1 = E[:, inv], E1[:, inv]; assert np.isfinite(E).all() and np.isfinite(E1).all(); np.savez(o, err=E, err1=E1, code=json.dumps(CODE))
        B.advance(True); say("block", L, f"{time.perf_counter() - t:.0f} s, {sb.memory(DEV)}")
    Z = [np.load(OUT / f"blocks/{L:02d}.npz") for L in range(LAST + 1)]; assert all(json.loads(str(z["code"])) == CODE for z in Z), "blocks written by another version of the code"
    w = json.loads((P / "windows.json").read_text())
    np.savez(OUT / "local.npz", err=np.stack([z["err"][0] for z in Z]), errN=np.stack([z["err"][1] for z in Z]), err1=np.stack([z["err1"][0] for z in Z]), err1N=np.stack([z["err1"][1] for z in Z]), levels=LV, arms=ARMS, hand=H0, one_token_blocks=START - 1,
             fit_windows=w["calib_indices"][:124], ridge_windows=w["calib_indices"][124:128], price_windows=w["price_indices"], code=json.dumps(CODE), seconds=time.perf_counter() - T0)
    import shutil; shutil.rmtree(OUT / "w", ignore_errors=True); say("local.npz written, no price printed")
