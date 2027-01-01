"""S1 curves. usage: s1.py attn|mlp [first last]. One npz a block in blocks/, resumable. See RESULT.md."""
from common import *
from safetensors.torch import save_file
MODE = sys.argv[1]; LO, HI = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, NB - 1)
cal, pr, ids = windows(); model = load(); head = model.embed_tokens.weight; log = open(P / f"boxB_{MODE}.log", "a")
box = make_box(model, P / f"tmp/boxB_{MODE}", lambda s: print(f"[{time.perf_counter() - T0:7.1f}] {s}", file=log, flush=True))
cnt = Count(model); start_ids = torch.from_numpy(pr).to(DEV); back = 0
with torch.no_grad():
    V = model.embed_tokens(start_ids); pe0 = model.rotary_emb(V[:1], torch.arange(T, device=DEV)[None])
    REF = finals_of(model, pe0, V, 0); start(box, cal, ids); pe = box.pe
    c0 = kl_read(REF, {"stored": finals_of(model, pe, V, 0)}, head)["stored"]
say(MODE, "KL(original || original with the stored first position)", c0.mean(), "matquant", box.matquant_sha256[:16]); np.save(P / f"tmp/c0B_{MODE}.npy", c0)
prod, wn, chan = box.fn["products"], box.fn["whole-neurons"], box.fn["value-channels"]; assert chan is box.container
wn.index_bits = 12
def locked(f):
    def g(stage, names):
        with coder(): return f(stage, names)
    return g
skip = lambda stage, names: {n: (np.zeros_like(stage.items[n]), sb.bits_dict(0, stage.items[n].size, 1), {}) for n in names}
box.fn["value-channels"] = locked(chan)

@torch.no_grad()
def one_block(L):
    global back
    t0 = time.perf_counter(); block = model.layers[L]; mods = {t: block.get_submodule(p) for t, p in PATHS.items()}; st = getattr(block, "sink", None)
    box.L, box.base, box.energy, box.after_qkv = L, None, None, False; box.phases, box.rows = [[]], []; box.teacher = box.student
    W0 = {t: m.weight.detach().clone() for t, m in mods.items()}; v0 = box.consts[L][1].clone() if st is not None and st.v is not None else None
    def restore():
        for t, m in mods.items(): m.weight.copy_(W0[t])
        if v0 is not None: st.v = v0.clone()
    restore(); box.teacher_out = box.forward_block(block, box.student)
    f = box.firsts; f["yt"] = box.block_firsts(block, f["xt"])
    after = lambda x, e: x + block.self_attn(hidden_states=block.input_layernorm(x), attention_mask=None, position_embeddings=e)[0]
    fin, bits, hold = {}, {}, {}; info = {}
    def bill(g, j, n):
        rows = box.rows[-n:]
        for r in rows: sb.charge_scales(r)
        b = sum(int(r["bits"]["total"]) for r in rows); b += 16 * LEV["vo"][j] if g == "vo" and L >= START else 0
        assert b == bits_of(L, g, j), (L, g, j, b, bits_of(L, g, j)); bits[g, j] = b
    if MODE == "attn":
        mid = torch.cat([after(x[None], pe) for x in box.student]); mid1 = after(f["xt"], box.pe1)
        H = box._hessian(box._inputs_of(block, mods["q"])); QK = {}
        for j, c in enumerate(LEV["vo"]):
            chan.count = c; real = j < len(LEV["qk"])
            if real: prod.ranks = dict(zip("qk", LEV["qk"][j]))
            box.fn["products"] = locked(prod) if real else skip
            restore(); rec = box._compress(L, mods, ("q", "k", "v"), H)         # turns v and o in place, codes q, k, v
            if j == 0: back += len(box.student)
            if real:
                QK[j] = rec; keep = box.rows[-1]; box.rows = box.rows[:-1]; bill("qk", j, 2); box.rows = [keep]
            mods["v"].weight.copy_(rec["v"]); box.mid, box.mid1 = mid, mid1
            Ho = box._hessian(box._inputs_of(block, mods["o"])); o = box._compress(L, mods, ("o",), Ho)["o"]; mods["o"].weight.copy_(o)
            bill("vo", j, 2); box.check_cut(block); info[f"vo{j}"] = [p for p in box.phases[-1] if p["phase"] == "refit o"][-1]
            fin["vo", j] = finals_of(model, pe, V, L)
            if j == HL["vo"]: hold |= {"v": rec["v"], "o": o} | ({"sink_v": st.v.clone().cpu()} if v0 is not None else {})
        for j, rec in QK.items():                                             # q + k alone; o is solved again in closed form, not coded
            restore(); mods["q"].weight.copy_(rec["q"]); mods["k"].weight.copy_(rec["k"]); box.mid, box.mid1 = mid, mid1
            kw = box.train.firsts_weight; box.train.firsts_weight = 0. if L >= START - 1 else kw      # recipe.Recipe._compress's rule
            box._refit(L, "o", mods["o"]); box.train.firsts_weight = kw; info[f"qk{j}"] = box.phases[-1][-1]
            fin["qk", j] = finals_of(model, pe, V, L)
            if j == HL["qk"]: hold |= {"q": rec["q"], "k": rec["k"]}
        box.mid = box.mid1 = None
    else:
        box.after_qkv = True; e = 0.
        kw = 0. if L >= START - 1 else box.train.firsts_weight                 # neurons.Pick's energy, computed once a block
        for i, h in enumerate(box._inputs_of(block, mods["down"])): e = e + (h[0, 1:].square() / box.teacher_out[i, 1:].square().sum(-1, keepdim=True)).mean(0) / len(box.student)
        z = box._pairs(block, mods["down"], f["xs"], box.pe1, f["yt"])[0][: f["fit"], 0]; e = e + kw * z.square().sum(0) / f["yt"][: f["fit"]].square().sum()
        order = np.argsort(-(e * mods["down"].weight.square().sum(0)).cpu().double().numpy(), kind="stable")
        H = box._hessian(box._inputs_of(block, mods["gate"]))
        for j, n in enumerate(LEV["mlp"]):
            restore(); wn.kept = n
            if L in (0, 5) and j == HL["mlp"]: box.fn["whole-neurons"] = wn     # let neurons.Pick choose by itself, and compare
            else: box.fn["whole-neurons"] = locked(wn); nr.SET["I"], nr.SET["J"] = np.sort(order[:n]), np.sort(order[n:])
            rec = box._compress(L, mods, ("gate", "up"), H); assert np.array_equal(nr.SET["I"], np.sort(order[:n]))
            mods["gate"].weight.copy_(rec["gate"]); mods["up"].weight.copy_(rec["up"])
            Hd = box._hessian(box._inputs_of(block, mods["down"])); box.fn["whole-neurons"] = locked(wn)
            d = box._compress(L, mods, ("down",), Hd)["down"]; mods["down"].weight.copy_(d); bill("mlp", j, 3)
            info[f"mlp{j}"] = box.phases[-1][-1]; fin["mlp", j] = finals_of(model, pe, V, L)
            if j == HL["mlp"]: hold |= rec | {"down": d}
    K = kl_read(REF, fin, head); restore()
    save_file({k: x.contiguous().cpu().clone() for k, x in hold.items()}, str(P / f"cells/{MODE}_{L:02d}.safetensors"))
    np.savez(P / f"blocks/{MODE}_{L:02d}.npz", **{f"{g}{j}": K[g, j] for g, j in K}, **{f"bits_{g}{j}": b for (g, j), b in bits.items()}, info=json.dumps(info))
    say(MODE, "block", L, {f"{g}{j}": round(float(x.mean()), 5) for (g, j), x in sorted(K.items())}, f"{time.perf_counter() - t0:.0f} s, {sb.memory(DEV)}")
    json.dump(dict(blocks_done=L, forward_passes=cnt.passes(), one_block_backwards=back, seconds=time.perf_counter() - T0), open(P / f"tmp/costB_{MODE}.json", "w"))
@torch.no_grad()
def advance(L):
    global V
    b = model.layers[L]; f = box.firsts
    if box.teacher_out is None: box.teacher_out = box.forward_block(b, box.student)
    box.student = box.teacher = box.teacher_out; box.teacher_out = None; x = box.block_firsts(b, f["xt"]); f["xs"] = f["xt"] = x; f["yt"] = None
    V = torch.cat([b(V[i:i + 4], attention_mask=None, position_embeddings=pe) for i in range(0, len(V), 4)]); (torch.mps.empty_cache() if DEV == "mps" else None)
box.teacher_out = None
for L in range(HI + 1):
    if L >= LO and not (P / f"blocks/{MODE}_{L:02d}.npz").exists(): one_block(L)
    advance(L)
import shutil; shutil.rmtree(P / f"tmp/boxB_{MODE}", ignore_errors=True); say(MODE, "DONE")
