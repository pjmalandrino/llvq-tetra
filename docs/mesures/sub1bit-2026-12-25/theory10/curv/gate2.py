"""pre-seal checks, second part. NOISE quadruplets (never panels) on FIT windows 4-15; Gram on PRED against yesterday's J; map model against yesterday's public P3 predictions; float64 readout; path code on a synthetic direction."""
from path import *
load_anchor("A"); X = torch.from_numpy(lot("FIT")).to(DEV); NQ = [p for p in PAN["panels"] if p["menu"] == "NOISE"]; ref = np.load(IT / "noise-A.npz")["kl"]
def tm(p): return dict.fromkeys(p["alloc"]["ab"], 0) | {p["q"][x]: 1 for x in "abcd"}
XP = torch.from_numpy(lot("PRED")).to(DEV); pr = np.load(IT / "pred-A.npz"); c = clean_pass(XP[:4]); mp = torch.load(IT / "maps-A.pt"); add_map(c, mp["A"].to(DEV))
for p in NQ[::2]:
    q = p["q"]; G = lambda x, y: pr["JW"][:4, q[x] - 1, q[y] - 1]; g4 = 2 * (G("a", "b") + G("c", "d") - G("a", "c") - G("b", "d")); v = np.array(a0(c, intact_dirs(c, q, "o"))); say(p["id"], "A0 against yesterday's Gram, same PRED windows", v.round(6).tolist(), g4.round(6).tolist(), "gap", np.abs(v - g4).max())
P1 = [p for p in PAN["panels"] if p["menu"] != "NOISE"]; k = corners(c, P1[0]["q"], tm(P1[0]), "m"); say("map model against yesterday's P3 on PRED (public), panel", P1[0]["id"], "largest window gap", np.abs(k[:, :, 0] - pr["PD"][:4, 2, :4]).max())
dr = intact_dirs(c, NQ[1]["q"], "o"); f = stream(c, tm(NQ[1]), [pt(NQ[1]["q"], .3, .6)], "o")[0, 0]; r = split(c, 0, f, dr[0][0], dr[1][0], dr[0][0] * dr[1][0], None)
e6 = E.cpu().double(); g = lambda x: x.cpu().double() @ e6.T; lp = g(c["f"][0]).log_softmax(-1); lq = g(f).log_softmax(-1); q6 = lq.exp(); a, b = g(dr[0][0]), g(dr[1][0])
say("readout float32 on the GPU", [r[0], r[1], r[4]], "float64 on the CPU", [float(((q6 * a * b).sum(-1) - (q6 * a).sum(-1) * (q6 * b).sum(-1)).mean()), float(((q6 - lp.exp()) * g(dr[0][0] * dr[1][0])).sum(-1).mean()), float((lp.exp() * (lp - lq)).sum(-1).mean())])
del c, f, dr, lp, lq, q6, a, b; empty()
gaps = {}
for i0 in (4, 8, 12):
    c = clean_pass(X[i0:i0 + 4])
    for i, p in enumerate(NQ):
        k = corners(c, p["q"], tm(p), "o"); assert np.abs(k[:, :, 0] - ref[i][:, i0:i0 + 4]).max() < 2e-5; Cw = k[0, :, 0] - k[1, :, 0] - k[2, :, 0] + k[3, :, 0]
        for h in (.1, .2): m = np.tensordot(wq(2), nodes(c, p["q"], tm(p), "o", None, 2, h), 1); gaps.setdefault((p["id"], h), []).append(np.stack([Cw, m[:, 0], m[:, 1]]))
    del c; empty()
for (i, h), g_ in gaps.items(): g_ = np.concatenate(g_, 1); d_ = g_[1] + g_[2] - g_[0]; say(i, f"h {h}: C {g_[0].mean():+.6f} GN {g_[1].mean():+.6f} NL {g_[2].mean():+.6f} closure gap mean {d_.mean():+.6f} SE {d_.std(ddof=1) / len(d_) ** .5:.6f} rms window {np.sqrt((d_ ** 2).mean()):.6f}")
c = clean_pass(X[:2]); 
for path in "ow":
    t0 = time.perf_counter(); o = second(c, states(c, path, only=NQ[0]["q"].values())).mean(0); say("synthetic direction (the four groups of q16 alone)", path, f"{time.perf_counter() - t0:.1f}s; max |GN+NL - direct D''|", np.abs(o[:, 1] + o[:, 2] - o[:, 4]).max(), "max |NL 4th - 2nd order|", np.abs(o[:, 2] - o[:, 3]).max(), "GN", o[::4, 1].round(4).tolist(), "NL", o[::4, 2].round(4).tolist())
say("GATE2 DONE peak GB", torch.mps.driver_allocated_memory() / 2 ** 30)
