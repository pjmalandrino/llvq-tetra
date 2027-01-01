"""pre-seal: the weight path after the scalar gauge fix. NOISE quadruplets, FIT windows 0-3; path code R-B on the synthetic direction."""
from path import *
load_anchor("A"); X = torch.from_numpy(lot("FIT")).to(DEV); NQ = [p for p in PAN["panels"] if p["menu"] == "NOISE"]; ref = np.load(IT / "noise-A.npz")["kl"]; c = clean_pass(X[:4])
def tm(p): return dict.fromkeys(p["alloc"]["ab"], 0) | {p["q"][x]: 1 for x in "abcd"}
for k in (22, 32, 9, 37):
    H = c["H"][k][:1]; o = raw(org, k, H)[:, 1:]; e = raw(cod, k, H)[:, 1:] - o; sl = (raw_t(k, H, .01)[:, 1:] - raw_t(k, H, -.01)[:, 1:]) / .02
    say("group", k, "|out(t) - orig| / |orig|", [round(float((raw_t(k, H, t)[:, 1:] - o).norm() / o.norm()), 3) for t in (.1, .25, .5, .75, 1)], "slope/jump", round(float(sl.norm() / e.norm()), 3), "cos", round(float((sl * e).sum() / sl.norm() / e.norm()), 3))
rel = lambda a, b: round(float((a - b).norm() / a.norm()), 3)
say("MLP 9, 37 relative error by matrix", [{t: rel(org.layers[l].get_submodule(PATHS[t]).weight.data, cod.layers[l].get_submodule(PATHS[t]).weight.data) for t in ("gate", "up", "down")} for l in (4, 18)], "attention 22", {t: rel(org.layers[11].get_submodule(PATHS[t]).weight.data, cod.layers[11].get_submodule(PATHS[t]).weight.data) for t in "qkvo"})
for i, p in list(enumerate(NQ))[2:3]:
    k = corners(c, p["q"], tm(p), "w"); say(p["id"], "corner gap after the gauge fix", np.abs(k[:, :, 0] - ref[i][:, :4]).max()); Cw = k[0, :, 0] - k[1, :, 0] - k[2, :, 0] + k[3, :, 0]; dr = intact_dirs(c, p["q"], "w"); A0 = np.mean(a0(c, dr))
    for nq, h in ((2, .1), (3, .1)):
        m = np.tensordot(wq(nq), nodes(c, p["q"], tm(p), "w", dr, nq, h), 1); say(p["id"], f"w nq {nq} h {h}: C {Cw.mean():+.6f} GN {m[:, 0].mean():+.6f} NL {m[:, 1].mean():+.6f} A1 {m[:, 2].mean():+.6f} A1b {m[:, 3].mean():+.6f} A0 {A0:+.6f} window gaps", (m[:, 0] + m[:, 1] - Cw).round(5).tolist())
c = clean_pass(X[:2]); o = second(c, states(c, "w", only=NQ[0]["q"].values())).mean(0); say("synthetic direction w: max |GN+NL - direct D''|", np.abs(o[:, 1] + o[:, 2] - o[:, 4]).max(), "GN", o[::4, 1].round(4).tolist(), "NL", o[::4, 2].round(4).tolist())
say("DONE")
