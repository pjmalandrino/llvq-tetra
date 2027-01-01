"""PREVIEW ONLY, never a price: allocations the existing 0.6B maps would give (seed 0, 44-bit attention products, joint attention group), at the cap.
S1-like: isolated map costs. S2-like: the same curves scaled so that the uniform level costs the in-place gradient R of langs/exp (read on validation windows)."""
import csv, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import check_account as A
RR = Path.home()/"llvq-sub1bit-runs"; R = {}; RT = [.5, .75, 1., 1.5, 2.]
for r in RT:
    for tag, d in (("raw", f"crible/q06-bpw{r}" if r != 1 else "carto/Qwen3-0.6B-Base@da87bfb6"), ("rest", f"crible/q06-bpw{r}-first-restored")):
        for x in csv.DictReader(open(RR/d/"map.csv")):
            if x["kind"] == "coded": R[r, tag, int(x["block"]), x["group"], x["candidate"]] = float(x["kl"])
def curve(L, g, c, xs, q): return float(np.exp(np.interp(np.log(q), np.log(xs), np.log([R[r, "rest" if L < 3 else "raw", L, g, c] for r in RT]))))
AT = {.75: ((240, 168), 360), 1: ((336, 240), 480), 1.5: ((480, 336), 720)}; ML = A.LEVELS["mlp"]
z = np.load(RR/"langs/exp/adj_q_seq_neurons.npz"); Rk = np.maximum(z["R"], 0)
sys.path.insert(0, str(RR/"autoquant")); import opt
P = np.full((56, 4), 1e6); S = np.full((56, 4), 10**9); ok = np.zeros((56, 4), bool)
for L in range(28):
    for j, (f, (q, c)) in enumerate(AT.items()): P[2*L, j] = curve(L, "attn", "product", RT, f); S[2*L, j] = A.qk(*q) + A.vo(L, c); ok[2*L, j] = True
    for j, n in enumerate(ML): P[2*L+1, j] = curve(L, "mlp", "neurons", [696, 1128, 1488, 2280, 2976], n); S[2*L+1, j] = A.mlp(n); ok[2*L+1, j] = True
h = np.ones(56, int); a = np.arange(56); B = A.HAND_BITS - A.FIXED; assert S[a, h].sum() == B
P2 = P*(Rk/P[a, h])[:, None]; X = {}
for name, p in (("map", P), ("gradient", P2)):
    s = opt.solve(p, S, B, ok, B); x = X[name] = s["x"]
    print(name, "own score %.4f -> %.4f (%+.1f %%)" % (p[a, h].sum(), s["value"], 100*(s["value"]/p[a, h].sum()-1)), "unused bits", B - int(S[a, x].sum()), "groups moved", int((x != h).sum()), "of 56")
    print("  attention", [list(AT)[i] for i in x[::2]]); print("  MLP", [ML[i] for i in x[1::2]])
    print("  read with the gradient score %+.1f %%, with the map score %+.1f %%" % tuple(100*(q[a, x].sum()/q[a, h].sum()-1) for q in (P2, P)))
print("groups where the two allocations differ", int((X["map"] != X["gradient"]).sum()), "of 56; blocks' R floor hit", int((Rk == 0).sum()))
