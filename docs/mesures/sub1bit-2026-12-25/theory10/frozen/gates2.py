"""pre-seal: how the step h acts on the three parts and on g5. NOISE quadruplets, FIT windows only."""
from frozen import *
load_anchor("A"); X = windows("FIT", 8); A = torch.load(IT / "maps-A.pt")["A"].to(DEV); fm = lambda x: (1e3 * x).round(2).tolist()
def parts(o): x = o.mean(2).mean(0); return np.stack([x[:, 0], x[:, 1], x[:, 3], x[:, 2] - x[:, 3], x[:, 1] - x[:, 2]], 1)
for i0, id_, kind in ((0, "q17h", "real"), (0, "q17h", "map"), (4, "q16h", "real")):
    c = with_maps(clean_pass(X[i0:i0 + 4]), A); p = PP[id_]; R_ = {}
    for h in (.2, .1, .05, .025):
        o, g5, _ = split_panel(c, p["q"], ctx(p), kind, h=h); R_[h] = o; say(id_, kind, f"FIT windows {i0}-{i0 + 3} h {h}: GN NL orig transport direct, windows (1e-3)", fm(parts(o)), "mean", fm(parts(o).mean(0)), "g5 max", round(float(g5.max()), 5))
    a, b = R_[.2][..., 3].mean(0), R_[.05][..., 3].mean(0); say("   positions of NL_orig, h .2: largest |value| a position", np.abs(a).max(1).round(2).tolist(), "h .05", np.abs(b).max(1).round(2).tolist(), "share of |gap| .2 to .05 in the 10 worst positions a window", [round(float(np.sort(np.abs(x - y))[-10:].sum() / np.abs(x - y).sum()), 2) for x, y in zip(a, b)])
    del c; empty()
