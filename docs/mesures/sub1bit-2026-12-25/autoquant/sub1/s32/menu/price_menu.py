"""S1 cells of the new levels only (menu.PLAN). usage: price_menu.py attn|mlp FIRST LAST. The cell code is prices/s1.py's (one_block, advance),
cut down: v is not coded for a q+k cell (popped and restored there anyway), v+o cells only where planned. prices/common.py is imported as it stands.
Output: cells/blocks/{mode}_LL.npz, resumable. MENU_END=epoch seconds: no new block after that. PRICE_TEST=n PRICE_OUT=dir PRICE_DEV=cpu: dry run."""
import os, sys, json
sys.dont_write_bytecode = True
from pathlib import Path
if os.environ.get("PRICE_TEST", "0") != "0":                     # two threads in a dry run: numpy reads this before common.py asks for four
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "2"
    import numpy, torch
H0 = Path(__file__).resolve().parent; sys.path[:0] = [str(H0), str(H0.parents[1] / "prices")]
import common; from common import *; import menu as M
if TEST: torch.set_num_threads(2)
else:
    P = common.P = H0 / "cells"; [(P / d).mkdir(parents=True, exist_ok=True) for d in ("blocks", "tmp")]
MODE, LO, HI = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); STOP = float(os.environ.get("MENU_END", 1e12)); TAG = f"{MODE}_{LO:02d}"
OLDP = SUB / "prices"; REFS = np.load(OLDP / "s1.npz")["kl"]; name = lambda g, x: f"{g}:{'/'.join(map(str, np.atleast_1d(x)))}"
cal, pr, ids = windows(); assert TEST or json.loads((P / "windows.json").read_text()) == json.loads((OLDP / "windows.json").read_text())
model = load(); head = model.embed_tokens.weight; log = open(P / f"box_{TAG}.log", "a")
box = make_box(model, P / f"tmp/box_{TAG}", lambda s: print(f"[{time.perf_counter() - T0:7.1f}] {s}", file=log, flush=True))
if TEST: box.threads = 2
with torch.no_grad():
    V = model.embed_tokens(torch.from_numpy(pr).to(DEV)); pe0 = model.rotary_emb(V[:1], torch.arange(T, device=DEV)[None])
    REF = finals_of(model, pe0, V, 0); start(box, cal, ids); pe = box.pe
prod, wn, chan = box.fn["products"], box.fn["whole-neurons"], box.fn["value-channels"]; assert chan is box.container
wn.index_bits = 12; say(TAG, "ready, matquant", box.matquant_sha256[:16])
def locked(f):
    def g(stage, names):
        with coder(): return f(stage, names)
    return g
skip = lambda stage, names: {n: (np.zeros_like(stage.items[n]), sb.bits_dict(0, stage.items[n].size, 1), {}) for n in names}
def cells_of(L):
    """the planned cells, plus the hand level on the first block of the shard: it must give the stored price again"""
    c = [k for k, bs in M.PLAN.items() if L in bs and (k[0] == "mlp") == (MODE == "mlp")]
    return c + ([("mlp", 1464)] if MODE == "mlp" else [("qk", (336, 240))]) * (L == LO and bool(c))

@torch.no_grad()
def one_block(L, todo):
    t0 = time.perf_counter(); block = model.layers[L]; mods = {t: block.get_submodule(p) for t, p in PATHS.items()}; st = getattr(block, "sink", None)
    box.L, box.base, box.energy, box.after_qkv = L, None, None, False; box.phases, box.rows = [[]], []; box.teacher = box.student
    W0 = {t: m.weight.detach().clone() for t, m in mods.items()}; v0 = box.consts[L][1].clone() if st is not None and st.v is not None else None
    def restore():
        for t, m in mods.items(): m.weight.copy_(W0[t])
        if v0 is not None: st.v = v0.clone()
    restore(); box.teacher_out = box.forward_block(block, box.student); f = box.firsts; f["yt"] = box.block_firsts(block, f["xt"])
    after = lambda x, e: x + block.self_attn(hidden_states=block.input_layernorm(x), attention_mask=None, position_embeddings=e)[0]
    fin, bits, info, gate = {}, {}, {}, None
    def bill(g, x, rows):
        for r in rows: sb.charge_scales(r)
        b = sum(int(r["bits"]["total"]) for r in rows) + (16 * x if g == "vo" and L >= START else 0)
        assert b == M.bits(L, g, x), (L, g, x, b, M.bits(L, g, x)); bits[g, x] = b
    if MODE == "attn":
        mid = torch.cat([after(x[None], pe) for x in box.student]); mid1 = after(f["xt"], box.pe1); H = box._hessian(box._inputs_of(block, mods["q"]))
        for g, x in todo:
            restore(); box.fn["products"] = locked(prod) if g == "qk" else skip; box.fn["value-channels"] = locked(chan) if g == "vo" else skip
            if g == "qk": prod.ranks = dict(zip("qk", x)); chan.count = 480
            else: chan.count = x
            rec = box._compress(L, mods, ("q", "k", "v"), H)                    # turns v and o in place, codes q, k (or v)
            if g == "qk":                                                      # o is solved again in closed form, not coded
                bill(g, x, box.rows[-3:-1]); restore(); mods["q"].weight.copy_(rec["q"]); mods["k"].weight.copy_(rec["k"]); box.mid, box.mid1 = mid, mid1
                kw = box.train.firsts_weight; box.train.firsts_weight = 0. if L >= START - 1 else kw
                box._refit(L, "o", mods["o"]); box.train.firsts_weight = kw
                if x == (336, 240) and not TEST:
                    w = load_file(str(OLDP / f"cells/attn_{L:02d}.safetensors")); gate = {t: bool(torch.equal(rec[t].cpu(), w[t])) for t in "qk"}
            else:
                row = box.rows[-1]; mods["v"].weight.copy_(rec["v"]); box.mid, box.mid1 = mid, mid1
                Ho = box._hessian(box._inputs_of(block, mods["o"])); mods["o"].weight.copy_(box._compress(L, mods, ("o",), Ho)["o"]); bill(g, x, [row, box.rows[-1]]); box.check_cut(block)
            info[name(g, x)] = [p for p in box.phases[-1] if p["phase"] == "refit o"][-1]; fin[g, x] = finals_of(model, pe, V, L)
        box.mid = box.mid1 = None
    else:
        box.after_qkv = True; e = 0.; kw = 0. if L >= START - 1 else box.train.firsts_weight      # neurons.Pick's energy, once a block
        for i, h in enumerate(box._inputs_of(block, mods["down"])): e = e + (h[0, 1:].square() / box.teacher_out[i, 1:].square().sum(-1, keepdim=True)).mean(0) / len(box.student)
        z = box._pairs(block, mods["down"], f["xs"], box.pe1, f["yt"])[0][: f["fit"], 0]; e = e + kw * z.square().sum(0) / f["yt"][: f["fit"]].square().sum()
        order = np.argsort(-(e * mods["down"].weight.square().sum(0)).cpu().double().numpy(), kind="stable"); H = box._hessian(box._inputs_of(block, mods["gate"])); box.fn["whole-neurons"] = locked(wn)
        for g, n in todo:
            restore(); wn.kept = n; nr.SET["I"], nr.SET["J"] = np.sort(order[:n]), np.sort(order[n:])
            rec = box._compress(L, mods, ("gate", "up"), H); mods["gate"].weight.copy_(rec["gate"]); mods["up"].weight.copy_(rec["up"])
            Hd = box._hessian(box._inputs_of(block, mods["down"])); mods["down"].weight.copy_(box._compress(L, mods, ("down",), Hd)["down"]); bill(g, n, box.rows[-3:])
            info[name(g, n)] = box.phases[-1][-1]; fin[g, n] = finals_of(model, pe, V, L)
    K = kl_read(REF, fin, head); restore()
    if L == LO and not TEST:
        g, x = todo[-1]; a, b = K[g, x].mean(), REFS[3 * L + KINDS.index(g), 1].mean(); say(f"GATE block {L} hand level again: {a:.7f} stored {b:.7f} ratio {a / b:.5f} same codes {gate}"); assert abs(a / b - 1) < .01
    np.savez(P / f"blocks/{MODE}_{L:02d}.npz", **{name(*k): v for k, v in K.items()}, **{"bits:" + name(*k): b for k, b in bits.items()}, info=json.dumps(info))
    say(TAG, "block", L, {name(*k): round(float(v.mean()), 5) for k, v in K.items()}, f"{time.perf_counter() - t0:.0f} s, {sb.memory(DEV)}")
@torch.no_grad()
def advance(L):
    global V
    b = model.layers[L]; f = box.firsts
    if box.teacher_out is None: box.teacher_out = box.forward_block(b, box.student)
    box.student = box.teacher = box.teacher_out; box.teacher_out = None; x = box.block_firsts(b, f["xt"]); f["xs"] = f["xt"] = x; f["yt"] = None
    V = torch.cat([b(V[i:i + 4], attention_mask=None, position_embeddings=pe) for i in range(0, len(V), 4)]); (torch.mps.empty_cache() if DEV == "mps" else None)
from safetensors.torch import load_file
box.teacher_out = None
for L in range(HI + 1):
    todo = cells_of(L) if L >= LO else []
    if todo and not (P / f"blocks/{MODE}_{L:02d}.npz").exists():
        if time.time() > STOP: say(TAG, f"STOP at block {L}: out of time"); break
        one_block(L, todo)
    advance(L)
import shutil; shutil.rmtree(P / f"tmp/box_{TAG}", ignore_errors=True); say(TAG, "DONE")
