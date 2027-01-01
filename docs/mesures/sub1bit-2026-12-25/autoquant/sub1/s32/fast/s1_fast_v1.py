"""The S1 cells of prices/s1.py, faster. usage: s1_fast.py attn|mlp first last      Output in FAST_OUT, never in prices/.
Same cells, same windows, same order of arithmetic as s1.py. What changes:
  1. MLP cells: the attention of the block is the original's in every level, so the state after attention is computed once a block, and the block
     is reduced to its MLP half while its cells are made. The Hessian of down's input is computed only if the closed form declines.
  2. v+o cells: the inputs of o are computed once a level, and serve its Hessian and its closed form.
  3. the coder takes CODER_THREADS threads (its codes do not depend on the number).
  4. KL reading by the difference of the final states: KL = log(1 + sum p expm1(u)) - d . (p H), u = d H, d = cell - original.
FAST_READ=old keeps the reading of common.py: then 1 to 3 alone give the numbers of s1.py bit for bit. FAST_PRICE=n reads n price windows, not 16.
FAST_STRIDE=s reads one position in s. FAST_QK=2 leaves the q+k top level out (assemble.py reads it on a line and says where it must be made).
FAST_CALIB=n (test only) uses n calibration windows, with 2 held out, as PRICE_TEST does."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "llvq-sub1bit-runs/autoquant/sub1/prices")); import common as C
OUT = C.P = Path(os.environ["FAST_OUT"]); assert OUT.resolve() != C.SUB / "prices"; [(OUT / d).mkdir(parents=True, exist_ok=True) for d in ("cells", "blocks", "tmp")]
C.TEST = int(os.environ.get("FAST_CALIB", 0)); NP = int(os.environ.get("FAST_PRICE", 16))
from common import *
from safetensors.torch import save_file
MODE, LO, HI = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 4)))
C.TEST, n = 0, C.TEST; cal, pr, ids = windows(); C.TEST = n; pr = pr[:NP]; cal = cal[:n] if n else cal
model = load(); head = model.embed_tokens.weight; log = open(OUT / f"box_{MODE}_{LO}.log", "a")
box = make_box(model, OUT / f"tmp/box_{MODE}_{LO}", lambda s: print(f"[{time.perf_counter() - T0:7.1f}] {s}", file=log, flush=True)); box.threads = int(os.environ.get("CODER_THREADS", 10))
LEV["qk"] = LEV["qk"][:int(os.environ.get("FAST_QK", 3))]
sync = (lambda: torch.mps.synchronize()) if DEV == "mps" else (lambda: None); CK = {}
class clock:
    def __init__(s, k): s.k = k
    def __enter__(s): sync(); s.t = time.perf_counter()
    def __exit__(s, *_): sync(); CK[s.k] = CK.get(s.k, 0.) + time.perf_counter() - s.t

STRIDE, DUMP = int(os.environ.get("FAST_STRIDE", 1)), {}
@torch.no_grad()
def kl_fast(ref, finals, head, chunk=256):
    """reads positions 0, s, 2 s, ... up to T - 2. FAST_DUMP=1 keeps the KL of every position read"""
    pos = torch.arange(0, T - 1, STRIDE, device=ref.device); out = {c: np.zeros((len(ref), len(pos)), np.float32) for c in finals}
    for i in range(len(ref)):
        for s in range(0, len(pos), chunk):
            q = pos[s:s + chunk]; r = ref[i, q]; pt = F.softmax(r @ head.T, -1); m = pt @ head; v = []
            for f in finals.values(): d = f[i, q] - r; v.append(torch.log1p((d @ head.T).expm1_().mul_(pt).sum(-1)) - (d * m).sum(-1))
            for c, x in zip(finals, torch.stack(v).cpu().numpy()): out[c][i, s:s + len(x)] = x
    if "FAST_DUMP" in os.environ: DUMP.update(out)
    return {c: x.mean(1, dtype=np.float64) for c, x in out.items()}
read = kl_read if os.environ.get("FAST_READ") == "old" else kl_fast

with torch.no_grad():
    V = model.embed_tokens(torch.from_numpy(pr).to(DEV)); pe0 = model.rotary_emb(V[:1], torch.arange(T, device=DEV)[None]); REF = finals_of(model, pe0, V, 0)
    start(box, cal, ids); pe = box.pe; np.save(OUT / f"tmp/c0_{MODE}.npy", read(REF, {"stored": finals_of(model, pe, V, 0)}, head)["stored"])
say(MODE, "ready, matquant", box.matquant_sha256[:16], "coder threads", box.threads)
prod, wn, chan = box.fn["products"], box.fn["whole-neurons"], box.fn["value-channels"]; wn.index_bits = 12
def locked(f):
    def g(stage, names):
        with clock("coder, wait included"), coder():
            with clock("coder"): return f(stage, names)
    return g
skip = lambda stage, names: {n: (np.zeros_like(stage.items[n]), sb.bits_dict(0, stage.items[n].size, 1), {}) for n in names}
box.fn["value-channels"], box.fn["whole-neurons"] = locked(chan), locked(wn)
solve_down = box._solve

@torch.no_grad()
def one_block(L):
    CK.clear(); t0 = time.perf_counter(); block = model.layers[L]; att = block.self_attn; mods = {t: block.get_submodule(p) for t, p in PATHS.items()}; st = getattr(block, "sink", None)
    box.L, box.base, box.energy, box.after_qkv = L, None, None, False; box.phases, box.rows = [[]], []; box.teacher = box.student; f = box.firsts
    W0 = {t: m.weight.detach().clone() for t, m in mods.items()}; v0 = box.consts[L][1].clone() if st is not None and st.v is not None else None
    def restore():
        for t, m in mods.items(): m.weight.copy_(W0[t])
        if v0 is not None: st.v = v0.clone()
    after = lambda x, e: x + att(hidden_states=block.input_layernorm(x), attention_mask=None, position_embeddings=e)[0]
    fin, bits, hold, info = {}, {}, {}, {}
    def bill(g, j, n):
        for r in box.rows[-n:]: sb.charge_scales(r)
        b = sum(int(r["bits"]["total"]) for r in box.rows[-n:]) + (16 * LEV["vo"][j] if g == "vo" and L >= START else 0); assert b == bits_of(L, g, j), (L, g, j, b); bits[g, j] = b
    def tail(g, j, h):
        with clock("tail"): fin[g, j] = finals_of(model, pe, h, L)
    with clock("originals"): restore(); box.teacher_out = box.forward_block(block, box.student); f["yt"] = box.block_firsts(block, f["xt"]); mid = torch.cat([after(x[None], pe) for x in box.student]); mid1 = after(f["xt"], box.pe1)
    if MODE == "attn":
        with clock("Hessians"): H = box._hessian(box._inputs_of(block, mods["q"]))
        with clock("metric"): box.base = super(vc.Channels, box).metrics(block)
        QK, own = {}, att.forward
        for j, c in enumerate(LEV["vo"]):
            chan.count = c; real = j < len(LEV["qk"])
            if real: prod.ranks = dict(zip("qk", LEV["qk"][j]))
            box.fn["products"] = locked(prod) if real else skip; restore()
            with clock("q, k, v (coder inside)"): rec = box._compress(L, mods, ("q", "k", "v"), H)
            if real: QK[j] = rec; keep = box.rows[-1]; box.rows = box.rows[:-1]; bill("qk", j, 2); box.rows = [keep]
            mods["v"].weight.copy_(rec["v"]); box.mid, box.mid1 = mid, mid1
            with clock("Hessians"): Z = list(box._inputs_of(block, mods["o"])); Ho = box._hessian(Z)
            def known(hidden_states, position_embeddings, _it=iter(Z), **kw):              # _refit reads the windows in order, then the one-token sequences
                return (mods["o"](next(_it)), None) if position_embeddings is box.pe else own(hidden_states=hidden_states, position_embeddings=position_embeddings, **kw)
            att.forward = known
            try:
                with clock("solve and code o (coder inside)"): o = box._compress(L, mods, ("o",), Ho)["o"]
            finally: del att.forward, Z
            mods["o"].weight.copy_(o); bill("vo", j, 2); box.check_cut(block); info[f"vo{j}"] = [p for p in box.phases[-1] if p["phase"] == "refit o"][-1]; tail("vo", j, V)
            if j == HL["vo"]: hold |= {"v": rec["v"], "o": o} | ({"sink_v": st.v.clone().cpu()} if v0 is not None else {})
        for j, rec in QK.items():
            restore(); mods["q"].weight.copy_(rec["q"]); mods["k"].weight.copy_(rec["k"]); box.mid, box.mid1 = mid, mid1; kw = box.train.firsts_weight; box.train.firsts_weight = 0. if L >= START - 1 else kw
            with clock("solve o for q+k"): box._refit(L, "o", mods["o"])
            box.train.firsts_weight = kw; info[f"qk{j}"] = box.phases[-1][-1]; tail("qk", j, V)
            if j == HL["qk"]: hold |= {"q": rec["q"], "k": rec["k"]}
        box.mid = box.mid1 = None
    else:
        box.after_qkv = True; kw = 0. if L >= START - 1 else box.train.firsts_weight; keep = box.student, f["xs"]; Vm = torch.cat([after(V[i:i + 4], pe) for i in range(0, len(V), 4)])
        box.student, f["xs"] = mid, after(f["xs"], box.pe1); block.forward = lambda h, **_: h + block.mlp(block.post_attention_layernorm(h))      # from here the block starts after its attention
        try:
            with clock("energy"):
                e = 0.
                for i, h in enumerate(box._inputs_of(block, mods["down"])): e = e + (h[0, 1:].square() / box.teacher_out[i, 1:].square().sum(-1, keepdim=True)).mean(0) / len(mid)
                z = box._pairs(block, mods["down"], f["xs"], box.pe1, f["yt"])[0][: f["fit"], 0]; e = e + kw * z.square().sum(0) / f["yt"][: f["fit"]].square().sum()
                order = np.argsort(-(e * mods["down"].weight.square().sum(0)).cpu().double().numpy(), kind="stable")
            with clock("Hessians"): H = box._hessian(box._inputs_of(block, mods["gate"]))
            Hd = np.zeros((len(order),) * 2)
            def solve(*a):
                with clock("solve down"): r = solve_down(*a)
                if r[0] is None: Hd[:] = box._hessian(box._inputs_of(block, mods["down"]))                    # the only case where the coder reads it
                return r
            box._solve = solve
            for j, n in enumerate(LEV["mlp"]):
                restore(); wn.kept = n; nr.SET["I"], nr.SET["J"] = np.sort(order[:n]), np.sort(order[n:])
                rec = box._compress(L, mods, ("gate", "up"), H); mods["gate"].weight.copy_(rec["gate"]); mods["up"].weight.copy_(rec["up"])
                d = box._compress(L, mods, ("down",), Hd)["down"]; mods["down"].weight.copy_(d); bill("mlp", j, 3); info[f"mlp{j}"] = box.phases[-1][-1]; tail("mlp", j, Vm)
                if j == HL["mlp"]: hold |= rec | {"down": d}
        finally: del block.forward; box.student, f["xs"] = keep
    with clock("KL reading"): K = read(REF, fin, head)
    if DUMP: np.savez(OUT / f"tmp/positions_{MODE}_{L:02d}.npz", **{f"{g}{j}": x for (g, j), x in ((c, x) for c, x in DUMP.items() if c != "stored")}); DUMP.clear()
    restore(); save_file({k: x.contiguous().cpu().clone() for k, x in hold.items()}, str(OUT / f"cells/{MODE}_{L:02d}.safetensors"))
    np.savez(OUT / f"blocks/{MODE}_{L:02d}.npz", **{f"{g}{j}": K[g, j] for g, j in K}, **{f"bits_{g}{j}": b for (g, j), b in bits.items()}, info=json.dumps(info))
    say(MODE, "block", L, {f"{g}{j}": round(float(x.mean()), 5) for (g, j), x in sorted(K.items())}, f"{time.perf_counter() - t0:.1f} s", {k: round(x, 1) for k, x in CK.items()}, sb.memory(DEV))
@torch.no_grad()
def advance(L):
    global V
    b = model.layers[L]; f = box.firsts
    if box.teacher_out is None: box.teacher_out = box.forward_block(b, box.student)
    box.student = box.teacher = box.teacher_out; box.teacher_out = None; x = box.block_firsts(b, f["xt"]); f["xs"] = f["xt"] = x; f["yt"] = None
    V = torch.cat([b(V[i:i + 4], attention_mask=None, position_embeddings=pe) for i in range(0, len(V), 4)]); (torch.mps.empty_cache() if DEV == "mps" else None)
box.teacher_out = None
for L in range(HI + 1):
    if L >= LO and not (OUT / f"blocks/{MODE}_{L:02d}.npz").exists(): one_block(L)
    advance(L)
import shutil; shutil.rmtree(OUT / f"tmp/box_{MODE}_{LO}", ignore_errors=True); say(MODE, "DONE")
