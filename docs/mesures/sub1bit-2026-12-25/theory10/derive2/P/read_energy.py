"""Read-out of energy.npz, and of one.npz (swap.py) if it exists. usage: read_energy.py read | synth
Pair value = mean over tokens, 4 nodes and 16 windows of g_j times the product, so UP = XE + FE holds on the printed numbers. Every ratio is taken AFTER these sums. Bare pairs, before the gate signs.
a_eff = -FE/FF (sets the square), rho_E = -XE/FE (meaningful only when FE < 0), rho = -XF/FF (original group), move = sqrt(FF/XX). UP < 0 iff XE + FE < 0.
Brackets: read_p.boot, 4,000 draws of quadruplets and windows together, 8 clusters. The point value decides."""
import sys; sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from pcommon import *; from read_p import boot, show, R1
def read(en, one=None):
    c = [str(x) for x in en["cols"]]; ids = [str(x) for x in en["ids"]]; pr = en["pairs"]; mlp = pr[..., 1] % 2 == 1; W = en["Y"].shape[3]; Z = (en["Y"] * en["g"][..., None, None]).mean(1); ev = None                  # panels x pairs x windows x columns
    if one is not None and "E_up" in [str(x) for x in one["cols"]]: assert [str(x) for x in one["ids"]] == ids and one["Y"].shape[3] == W; ev = one["Y"].mean(1)[..., [str(x) for x in one["cols"]].index("E_up")]
    m = lambda n, p, w: Z[p][:, :, w][..., c.index(n)].mean(2); UP = lambda p, w: m("XE", p, w) + m("FE", p, w); UA = lambda p, w: m("AXE", p, w) + m("AFE", p, w); EU = lambda p, w: ev[p][:, :, w].mean(2)
    PC = lambda p, w: m("FE", p, w) * (1 + m("XF", p, w) / m("FF", p, w))                                                                                   # -a_eff (FF + XF): what a scalar cut of the same a_eff would give
    P, w0 = np.arange(len(ids)), np.arange(W); v = {n: m(n, P, w0) for n in c}; up, ua, eu = UP(P, w0), UA(P, w0), None if ev is None else EU(P, w0)
    with np.errstate(all="ignore"):
        T = dict(move=np.sqrt(v["FF"] / v["XX"]), rho=-v["XF"] / v["FF"], a_eff=-v["FE"] / v["FF"], rho_E=np.where(v["FE"] < 0, -v["XE"] / v["FE"], np.nan), a_fit=-v["AFE"] / v["FF"], cos=v["FE"] / np.sqrt(v["FF"] * v["EE"]))
        print("bare pairs: panel (j, k) kind of k | XE + FE = linearised UP (1e-3 nat), UP of the fitted operator" + ("" if ev is None else ", E_up") + " | |Jx|/|x|, rho, a_eff, rho_E, a of the fitted operator, -s_k, cos(F, E)")
        for a, n in enumerate(ids):
            for i in range(4): print(f"  {n} ({pr[a, i, 0]:2d},{pr[a, i, 1]:2d}) {'MLP' if mlp[a, i] else 'att'} | {1e3 * v['XE'][a, i]:+8.3f} {1e3 * v['FE'][a, i]:+8.3f} = {1e3 * up[a, i]:+8.3f}, {1e3 * ua[a, i]:+8.3f}" + ("" if ev is None else f", {1e3 * eu[a, i]:+8.3f}") + f" | {T['move'][a, i]:5.2f} {T['rho'][a, i]:+6.2f} {T['a_eff'][a, i]:+6.2f} {T['rho_E'][a, i]:+6.2f} {T['a_fit'][a, i]:+6.2f} {-en['s'][a, i]:+6.2f} {T['cos'][a, i]:+.2f}")
        for lab, t in (("MLP", mlp), ("attention", ~mlp)): print(f"  medians, downstream {lab} ({int(t.sum())} pairs):", {n: f"{np.nanmedian(x[t]):+.2f}" for n, x in T.items()})
        print("  share of pair-windows with FE < 0:", round(float((Z[..., c.index("FE")] < 0).mean()), 3), "| largest share of one window in a pair's FF:", round(float((Z[..., c.index("FF")] / Z[..., c.index("FF")].sum(2, keepdims=True)).max()), 2))
        cnt = dict(FE=("FE < 0, contraction on the relevant direction", lambda p, w: m("FE", p, w) < 0), rho=("rho < 1, original group", lambda p, w: m("FF", p, w) + m("XF", p, w) > 0), XE=("XE < 0", lambda p, w: m("XE", p, w) < 0), UP=("XE + FE < 0, linearised UP", lambda p, w: UP(p, w) < 0), lead=("|FE| > |XE|, the square leads", lambda p, w: np.abs(m("FE", p, w)) > np.abs(m("XE", p, w))), PC=("sign of UP = that of a scalar cut of the same a_eff", lambda p, w: UP(p, w) * PC(p, w) > 0), AFE=("AFE < 0, fitted operator", lambda p, w: m("AFE", p, w) < 0))
        if ev is not None: cnt |= dict(EU=("E_up < 0 (swap.py)", lambda p, w: EU(p, w) < 0), same=("linearised UP and E_up, same sign", lambda p, w: UP(p, w) * EU(p, w) > 0))
        V = {}
        for lab, pi in (("all 8 panels", P), ("without q07s", np.array([i for i, n in enumerate(ids) if not n.startswith("q07")]))):
            n_ = 4 * len(pi); print(f"{lab}: counts over {n_} pairs, then shares by kind of the downstream group ({int(mlp[pi].sum())} MLP, {int((~mlp[pi]).sum())} attention)")
            for key, (n, f) in cnt.items():
                g = lambda p, w, k: (n_ * f(p, w).mean(), 100 * f(p, w)[mlp[p]].mean(), 100 * f(p, w)[~mlp[p]].mean()); x, lo, hi = boot(g, pi, W); print(f"  {n:52} {x[0]:3.0f} of {n_} [{lo[0]:.0f}, {hi[0]:.0f}] | MLP {x[1]:3.0f} % [{lo[1]:.0f}, {hi[1]:.0f}], attention {x[2]:3.0f} % [{lo[2]:.0f}, {hi[2]:.0f}]")
                if n_ == 4 * len(ids): V[key] = round(x[0])
            for lab2, K in (("all", mlp | True), ("MLP", mlp), ("attention", ~mlp)):
                S = lambda n, p, w: m(n, p, w)[K[p]].sum(); g = lambda p, w, k: (lambda FF: (-S("XF", p, w) / FF, -S("FE", p, w) / FF, -S("AFE", p, w) / FF, np.sqrt(FF / S("XX", p, w)), S("XE", p, w) / FF))(S("FF", p, w)); x, lo, hi = boot(g, pi, W)
                for i, t in enumerate(("rho", "a_eff", "a of the fitted operator", "|Jx| / |x|", "XE / FF")): show(f"pooled {t}, downstream {lab2}", x[i], lo[i], hi[i], {0: 1., 1: 0., 2: 0., 4: 0.}.get(i))
            g = lambda p, w, k: (R1(UA(p, w), UP(p, w)), R1(PC(p, w), UP(p, w))) + (() if ev is None else (R1(UP(p, w), EU(p, w)), (UP(p, w) * EU(p, w)).sum() / (UP(p, w) ** 2).sum())); x, lo, hi = boot(g, pi, W)
            for i, t in enumerate(("R1, UP of the fitted operator on linearised UP", "R1, scalar cut of the same a_eff on linearised UP", "R1, linearised UP on E_up", "slope of E_up on linearised UP")[:len(x)]): show(t, x[i], lo[i], hi[i], 1. if i == 3 else 0.)
            if ev is not None and n_ == 4 * len(ids): V["R1"] = x[2]
        bad = (up if ev is None else eu) >= 0; f = [(ids[a], int(pr[a, i, 0]), int(pr[a, i, 1]), "MLP" if mlp[a, i] else "att", "FE >= 0" if v["FE"][a, i] >= 0 else "rho_E > 1" if T["rho_E"][a, i] > 1 else "neither: the linearisation") for a, i in zip(*np.where(bad))]; print(f"failures of the sign ({'linearised UP' if ev is None else 'E_up'} >= 0): {len(f)}, of which attention downstream {sum(x[3] == 'att' for x in f)}:", f)
    J = lambda x: "HOLDS" if x >= 26 else "KILLED" if x <= 20 else "UNRESOLVED"; out = dict(EN1=J(V["FE"]), EN2=J(V["UP"]), EN3="NOT READ" if ev is None else "KILLED" if V["same"] <= 20 or V["R1"] <= 0 else "HOLDS" if V["same"] >= 26 and V["R1"] >= .5 else "UNRESOLVED")
    print("LINES, thresholds as proposed (26 and 20 of 32; EN3 also R1 .5 and 0):", out); return out
def synth():
    """invented numbers with a planted answer"""
    g = np.random.default_rng(5); ids = ["q07s", "q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]; PQ = {p["id"]: p["q"] for p in json.loads((TH / "interact/panels.json").read_text())["panels"]}; pr = np.array([[sorted((PQ[n][a], PQ[n][b])) for a, b in ("ab", "ac", "db", "dc")] for n in ids]); C = ["XX", "XF", "XE", "AXE", "FF", "FE", "AFE", "EE", "AEE", "AA"]; ok = True
    for case, want in (("contraction, weak damping", dict(EN1="HOLDS", EN2="HOLDS", EN3="HOLDS")), ("no contraction, random sign", dict(EN1="KILLED", EN2="KILLED", EN3="HOLDS")), ("contraction, damping beats the square", dict(EN1="HOLDS", EN2="KILLED", EN3="HOLDS")), ("linearisation wrong", dict(EN1="HOLDS", EN2="HOLDS", EN3="KILLED"))):
        FF = np.exp(g.normal(-6, .5, (8, 4))); a = np.array([[1, -1, 1, -1]] * 8) * .35 if case.startswith("no") else np.full((8, 4), .35); rho = 1.8 if case.endswith("square") else .1; b = dict(XX=4 * FF, XF=-rho * FF, XE=a * rho * FF, AXE=a * rho * FF, FF=FF, FE=-a * FF, AFE=-a * FF, EE=a ** 2 * FF, AEE=a ** 2 * FF, AA=a ** 2 * FF); wn = np.exp(g.normal(0, .3, (8, 4, 4, 16, 1))); Y = np.stack([b[n] for n in C], -1)[:, None, :, None] * wn; e = .5 * (Y[..., 2] + Y[..., 5]); e = -e if case.startswith("linear") else e * (1 + .05 * g.normal(0, 1, e.shape))
        print("\n#### SYNTHETIC:", case); r = read(dict(ids=ids, cols=C, Y=Y, g=np.full((8, 4, 4), .5), pairs=pr, s=-a), dict(ids=ids, cols=["E", "E_up"], Y=np.stack([e, e], -1))); t = r == want; ok &= t; print("#### planted", want, "->", "RIGHT" if t else "WRONG")
    print("\nALL PLANTED VERDICTS", "RIGHT" if ok else "WRONG")
if __name__ == "__main__":
    if sys.argv[1] == "synth": synth()
    else: read(np.load(PD / "energy.npz"), np.load(PD / "one.npz") if (PD / "one.npz").exists() else None)
