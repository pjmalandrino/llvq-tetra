"""CPU, 4 threads, float64, real weights, ONE FIT train window: does the second difference of L converge to G + D + K? Prints relative gaps only, and how fast L bends. usage: f64.py t [t ...]"""
import os, sys; os.environ["DEV"] = "cpu"; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); sys.argv, TT = ["level.py", "x"], [float(x) for x in sys.argv[1:]]
import level; from level import *
torch.set_num_threads(4); load_anchor("A"); X = windows("FIT", 4)[:1]; torch.set_default_dtype(torch.float64); org.double(); cod.double(); pe = org.rotary_emb(torch.zeros(1, 1, D), torch.arange(T)[None]); pe = tuple(x.double() for x in pe); E8 = E.double(); h = org.embed_tokens(X); H = [h]
def grp(M, k, h): return jets.qwen_group(M.layers[k // 2], k % 2, Jet(h), pe, False).v
for k in range(N): h = h + grp(org, k, h); H.append(h)
f = org.norm.weight * rms_parts(h, org.norm.variance_epsilon)[1]; net = QwenNet(org, cod, pe, E8, [(f[0, ix] @ E8.T).log_softmax(-1)], [x[:, 0] for x in H], ix, N=N); L = lambda t: float(path_loss(net, H[1], [t * y for y in ONE], 1)[0]); say("ready, float64, L(1)", round(L(1.), 6))
for t in TT:
    tot, _, ex = node_fast(net, H[1], [t * y for y in ONE], ONE, 1); g2 = float(tot[0, :7].sum()); ff, fd = net.pick(net.head(ex["h"]))[0], net.pick(net.head_j(ex["h"], ex["x"]))[0]; q = (ff @ E8.T).softmax(-1); g1 = float((((q - net.lp[0].exp()) @ E8) * fd).sum(-1).mean()); lt = L(t); say(f"t {t}: largest logit speed over tokens, median and max of max|dz/dt|: {float((fd @ E8.T).abs().amax(-1).median()):.0f} {float((fd @ E8.T).abs().max()):.0f}")
    for e in (.01, .005, .0025, .00125, .000625): a = [L(t + j * e) for j in (-2, -1, 1, 2)]; s = (-a[0] + 16 * a[1] - 30 * lt + 16 * a[2] - a[3]) / (12 * e * e); d = (a[0] - 8 * a[1] + 8 * a[2] - a[3]) / (12 * e); say(f"   step {e}: second difference against G + D + K, relative {abs(s - g2) / abs(g2):.1e}; first difference against L', relative {abs(d - g1) / abs(g1):.1e}")
