"""kl_read against kl_fast on stored cells (CPU, train price windows 0 and 1). usage: readcheck.py"""
import os, sys; os.environ["PRICE_DEV"] = "cpu"
from pathlib import Path
sys.path.insert(0, str(Path.home() / "llvq-sub1bit-runs/autoquant/sub1/prices")); from common import *
from safetensors.torch import load_file
torch.set_num_threads(2); STRIDE, DUMP = 1, {}; src = (Path(__file__).parent / "s1_fast_v1.py").read_text(); exec(src[src.index("@torch.no_grad()\ndef kl_fast"):src.index("read = kl_read if")])
import common; ids = np.load(SUB / f"hand/cache/ids_{REV[:12]}_train.npy"); g = sb.grid(ids, T); pr = g[json.loads((P / "windows.json").read_text())["price_indices"][:2]]
model = load(); head = model.embed_tokens.weight; res = {}
with torch.no_grad():
    h = model.embed_tokens(torch.from_numpy(pr)); pe = model.rotary_emb(h[:1], torch.arange(T)[None]); REF = finals_of(model, pe, h, 0); fin = {}
    for L, b in enumerate(model.layers):
        if L in (1, 12, 20, 26):
            for n, f, ts in (("vo", "attn", "vo"), ("mlp", "mlp", ("gate", "up", "down"))):
                w = load_file(str(P / f"cells/{f}_{L:02d}.safetensors")); m = {t: b.get_submodule(PATHS[t]).weight for t in ts}; o = {t: x.data for t, x in m.items()}      # v is stored turned, o with it: a pair
                for t in ts: m[t].data = w[t]
                fin[n, L] = finals_of(model, pe, h, L)
                for t in ts: m[t].data = o[t]
        h = b(h, attention_mask=None, position_embeddings=pe)
    for turn in (1, 2):
        t = time.perf_counter(); a = kl_read(REF, fin, head); t1 = time.perf_counter(); c = kl_fast(REF, fin, head); t2 = time.perf_counter(); print(f"clock, 8 cells and the original, 2 windows: old {t1 - t:.1f} s, new {t2 - t1:.1f} s, ratio {(t1 - t) / (t2 - t1):.2f}")
# the same in 64 bits, window 0, as the judge
H8 = head.double(); tr = {k: 0. for k in fin}
with torch.no_grad():
    for s in range(0, T - 1, 128):
        q = slice(s, min(s + 128, T - 1)); lt = F.log_softmax(REF[0, q].double() @ H8.T, -1)
        for k in fin: tr[k] += float((lt.exp() * (lt - F.log_softmax(fin[k][0, q].double() @ H8.T, -1))).sum()) / (T - 1)
for k in fin: print(k, f"window 0, 64 bits {tr[k]:.7f}; old reading off by {a[k][0] / tr[k] - 1:+.4%}, new reading {c[k][0] / tr[k] - 1:+.4%}")
