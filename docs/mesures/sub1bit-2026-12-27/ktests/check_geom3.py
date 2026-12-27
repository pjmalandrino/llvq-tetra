"""CPU check of recipe_geom2.py (DEVIATION-GEOMETRY-1): real gate, up, down of the original model, real coder, 4 train windows.
1. hessian_with_mean returns sandbox's own H bit for bit.
2. ID returns e and the coder's float32 output exactly; ROT and SIGc keep the coder's own distortion to 1e-4.
3. SIGc: directions kept, share of the covariance trace, and that e' has no component on the mean direction."""
import os, sys, tempfile
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "4"
sys.path.insert(0, str(Path(__file__).parent))
import recipe_geom2 as g
import numpy as np, torch
from transformers import AutoModel
sb, g1 = g.sb, g.g1
torch.set_num_threads(4)
M, REV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
cache = Path.home() / "llvq-sub1bit-runs/cache"
ids = sb.grid(sb.split_ids(M, REV, "train", cache), 2048)[:4]
model = AutoModel.from_pretrained(M, revision=REV, dtype=torch.float32).eval()
BLOCKS = (3, 14, 20, 26)
seen = {}


def grab(key):
    def f(_m, a):
        seen.setdefault(key, []).append(a[0].detach().clone())
    return f


hs = []
for L in BLOCKS:
    mlp = model.layers[L].mlp
    hs += [mlp.gate_proj.register_forward_pre_hook(grab((L, "in"))), mlp.down_proj.register_forward_pre_hook(grab((L, "z")))]
with torch.no_grad():
    for w in ids:
        model(input_ids=torch.from_numpy(np.asarray(w)).long()[None], use_cache=False)
for h in hs:
    h.remove()

# 1. the wrapped _hessian against sandbox's own
for key in ((3, "in"), (20, "z")):
    a = sb.Sandbox._hessian(None, iter(seen[key]))
    b = g.hessian_with_mean(None, iter(seen[key]))
    assert np.array_equal(a, b), key
print("1. hessian_with_mean equals Sandbox._hessian bit for bit (blocks 3 in, 20 z)")

tmp = Path(tempfile.mkdtemp())
sb.pin_matquant(tmp)
rng = np.random.default_rng(0)
print("call          m(padded) arm   k  kept  share  |cos(mean,top)|  s      dist ratio-1  Fro2 new/old  |e' u|/|e'|")
for L in BLOCKS:
    Hin = g.hessian_with_mean(None, iter(seen[L, "in"]))       # sets STATE["moments"][1024]
    Hz = g.hessian_with_mean(None, iter(seen[L, "z"]))         # sets STATE["moments"][3072]
    I = np.sort(rng.permutation(3072)[:1482])
    g.neurons.SET["I"] = I
    mods = model.layers[L].mlp
    calls = {f"L{L}.gate.K": (mods.gate_proj.weight.detach().numpy()[I], Hin),
             f"L{L}.up.K": (mods.up_proj.weight.detach().numpy()[I], Hin),
             f"L{L}.down.K": (mods.down_proj.weight.detach().numpy()[:, I], Hz[np.ix_(I, I)])}
    for n, (X, G) in calls.items():
        st = sb.Stage({}, G, (0, f"L{L}", n), tmp, 4, 0)
        pairs = {n: sb.pad_input(X, G)}
        What, side = st.matquant("tetra", pairs)[n]
        W, H = (np.asarray(x, dtype=np.float64) for x in pairs[n])
        m = g1.real_inputs(W, H)
        assert m == X.shape[1], (n, m, X.shape)
        e = What[:, :m].astype(np.float64) - W[:, :m]
        h = H[:m, :m]
        _, mu = g.covariance(n, m)
        u = mu / np.linalg.norm(mu)
        for arm in g.ARMS:
            e2, i = g.transform(arm, n, e, h)
            cast = (W[:, :m] + e2).astype(np.float32)
            if arm == "ID":
                assert np.array_equal(e2, e) and np.array_equal(cast, What[:, :m]), n
            r = g1.energy(cast.astype(np.float64) - W[:, :m], h) / i["dist"] - 1
            assert abs(r) < 1e-4, (n, arm, r)
            onmean = float(np.linalg.norm(e2 @ u) / np.linalg.norm(e2))
            if arm == "SIGc":
                assert onmean < 1e-6, (n, onmean)
            print(f"{n:12s} {m:5d}({W.shape[1]}) {arm:4s} {i.get('k', '-')!s:>4s} {i.get('kept_dims', '-')!s:>4s} "
                  f"{i.get('share', 0):.3f} {i.get('max_cos_mean_top', 0):8.3f} {i['s']:8.4f} {r:+.1e} {i['fro2_ratio']:10.4f} {onmean:9.2e}",
                  flush=True)
print("2-3. all assertions passed: ID exact; ROT and SIGc distortion equal to 1e-4; SIGc has no component on the mean direction")
