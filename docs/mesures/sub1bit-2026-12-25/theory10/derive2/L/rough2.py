"""CPU, 4 threads, ONE FIT train window: adaptive quadrature of the diagonal, node count against error. Terms go to rough2.npz and are not printed: only errors, the level, and |gap| (needed as the scale)."""
import os, sys; os.environ["DEV"] = "cpu"; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); sys.argv = ["level.py", "x"]
import level, quad; from level import *
torch.set_num_threads(4); load_anchor("A"); X = windows("FIT", 4)[:1]; c, net = batch(X); h1 = c["H"][1]; L1 = Lt(net, c, 1.)[0]; Ls = solo_losses(net, c)[0]; gap = L1 - Ls.sum(); say(f"L(1) {L1:.4f} |gap| {abs(gap):.4f}, largest solo losses at groups", np.argsort(-Ls)[:6].tolist()); S = {}
def f(t):
    tot, si, _ = jets.node_fast(net, h1, [t * y for y in ONE], ONE, k0=1, second=t > 0); S[t] = np_(tot)[0]; np.savez(LD / "rough2.npz", t=np.array(list(S)), tot=np.stack(list(S.values())), L1=L1, Ls=Ls); say(f"n {len(S)} t {t:.5f}"); return (1 - t) * S[t][:7], (1 - t) * np_(si)[0]
R = quad.adapt(f, .01, 81)
say(f"done: {R['n']} points, estimate {R['err']:.4f}, closure {R['I'].sum() - L1:+.5f} nat, over |gap| {abs(R['I'].sum() - L1) / abs(gap):.3f}")
