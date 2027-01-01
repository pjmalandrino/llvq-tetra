"""pre-seal gates. NOISE quadruplets (never panels), FIT windows only."""
from frozen import *
load_anchor("A"); X = windows("FIT", 4); A = torch.load(IT / "maps-A.pt")["A"].to(DEV); c = with_maps(clean_pass(X), A); torch.mps.synchronize(); m = lambda o: o.mean(2).mean(0)      # node, position means -> B x 4
def parts(o): x = m(o); return np.stack([x[:, 1], x[:, 3], x[:, 2] - x[:, 3], x[:, 1] - x[:, 2]], 1)       # NL, orig, transport, direct
fm = lambda x: (1e3 * x).round(3).tolist()
for id_ in ("q17h", "q16s"):
    p = PP[id_]; q, T_ = p["q"], ctx(p); tm = dict.fromkeys(T_, 0) | {q[x]: 1 for x in "abcd"}
    dr = intact_dirs(c, q, "o"); old = nodes(c, q, tm, "o", dr, 2, .2).mean(0)
    t0 = time.perf_counter(); o, g5, _ = split_panel(c, q, T_, "real"); t1 = time.perf_counter(); say(id_, f"real, one panel x 4 windows: {t1 - t0:.1f} s"); x = m(o)
    say("  g1 against curv.nodes (the code of ra12-A), largest window gap GN, NL", np.abs(x[:, 0] - old[:, 0]).max(), np.abs(x[:, 1] - old[:, 1]).max()); say("  g5 T's first derivatives against FULL, largest relative gap", g5.max()); say("  real, windows: NL, orig, transport, direct (1e-3)", fm(parts(o)))
    o1, _, _ = split_panel(c, q, T_, "real", h=.1); say("  g4 h .1 minus h .2, windows (1e-3)", fm(parts(o1) - parts(o)), "mean", fm((parts(o1) - parts(o)).mean(0)))
    om, _, _ = split_panel(c, q, T_, "real", frozen_at="clean"); say("  g3 mutant (frozen at the clean value) minus node value, windows (1e-3)", fm((parts(om) - parts(o))[:, 1]))
    t0 = time.perf_counter(); o, g5, _ = split_panel(c, q, T_, "map"); say(f"  map: {time.perf_counter() - t0:.1f} s, g5 {g5.max():.1e}, windows (1e-3)", fm(parts(o))); oldm = nodes(c, q, tm, "m", dr, 2, .2).mean(0); say("  g1 map against curv's map path GN, NL", np.abs(m(o)[:, 0] - oldm[:, 0]).max(), np.abs(m(o)[:, 1] - oldm[:, 1]).max())
    o, g5, _ = split_panel(c, q, T_, "k0"); say("  g2 K0: largest |transport|, |direct| a window", np.abs(parts(o)[:, 2]).max(), np.abs(parts(o)[:, 3]).max(), "a position", np.abs(o[..., 2] - o[..., 3]).max(), np.abs(o[..., 1] - o[..., 2]).max(), "K0 NL (1e-3)", fm(parts(o)[:, 0])); empty()
say("GATES DONE peak GB", torch.mps.driver_allocated_memory() / 2 ** 30)
