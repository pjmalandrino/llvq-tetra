"""pre-seal gates. NOISE quadruplets (never panels), FIT windows only."""
from frozen import *
load_anchor("A"); X = windows("FIT", 4); A = torch.load(IT / "maps-A.pt")["A"].to(DEV); c = with_maps(clean_pass(X), A); torch.mps.synchronize(); m = lambda o: o.mean(2).mean(0)      # node, position means -> B x 4
def parts(o): x = m(o); return np.stack([x[:, 1], x[:, 3], x[:, 2] - x[:, 3], x[:, 1] - x[:, 2]], 1)       # NL, orig, transport, direct
fm = lambda x: (1e3 * x).round(3).tolist()
for id_ in ("q17h",):
    p = PP[id_]; q, T_ = p["q"], ctx(p); tm = dict.fromkeys(T_, 0) | {q[x]: 1 for x in "abcd"}; old = nodes(c, q, tm, "o", None, 2, .2).mean(0); torch.mps.synchronize()
    t0 = time.perf_counter(); o, g5, _ = split_panel(c, q, T_, "real"); t1 = time.perf_counter(); x = m(o); say(id_, f"FINAL CODE real, one panel x 4 windows: {t1 - t0:.1f} s; g1 gap GN, NL {np.abs(x[:, 0] - old[:, 0]).max():.1e} {np.abs(x[:, 1] - old[:, 1]).max():.1e}; g5 {g5.max():.4f}; NL, orig, transport, direct (1e-3)", fm(parts(o)), "orig by Richardson", fm(x[:, 4]))
    t0 = time.perf_counter(); o, g5, _ = split_panel(c, q, T_, "map"); t1 = time.perf_counter(); say(f"map {t1 - t0:.1f} s", fm(parts(o)), "orig by Richardson", fm(m(o)[:, 4]))
    o, _, _ = split_panel(c, q, T_, "k0"); say("g2 K0 largest |transport|, |direct| a window", np.abs(parts(o)[:, 2]).max(), np.abs(parts(o)[:, 3]).max(), "Richardson minus h .2 on K0 (1e-3)", fm(m(o)[:, 4] - m(o)[:, 3]))
say("GATES3 DONE peak GB", torch.mps.driver_allocated_memory() / 2 ** 30)
