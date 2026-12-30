"""sealed readout of the stages (LINES.md). usage: analyze.py > report.txt. Window bootstrap 4,000 draws, seed 7, panels of a stage share the draw."""
import sys, csv, json, numpy as np
from pathlib import Path
TOP = Path(__file__).parent; IT = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/interact"); PP = {p["id"]: p for p in json.loads((IT / "panels.json").read_text())["panels"]}; SETS = json.loads((TOP / "sets.json").read_text())
NQ_ = json.loads((TOP / "numerics.json").read_text())["nq"]; W1 = {2: [.5, .5], 3: [5 / 18, 8 / 18, 5 / 18]}[NQ_]; WQ = np.outer(W1, W1).ravel(); NB = 4000
ld = lambda s: np.load(TOP / f"{s}.npz") if (TOP / f"{s}.npz").exists() else None
sg = np.array([1, -1, -1, 1.])
def parts(K, O, A):
    """panel x window arrays of every term"""
    o = np.tensordot(WQ, O, (0, 1)); C = np.tensordot(sg, K, (0, 1)); GN, NL, A1, A1b = (o[..., j] for j in range(4))
    return dict(C=C[..., 0], GN=GN, NL=NL, A0=A, met1=A1 - A, jac1=GN - A1, jac2=A1b - A, met2=GN - A1b, met=((A1 - A) + (GN - A1b)) / 2, jac=((GN - A1) + (A1b - A)) / 2, gap=GN + NL - C[..., 0], top1=C[..., 1], CE=C[..., 2], D=K[..., 0].mean(1))
def boot(x, seed=7):
    r = np.random.default_rng(seed).integers(0, x.shape[-1], (NB, x.shape[-1])); return x[..., r].mean(-1)                    # ... x draws
se = lambda x: boot(x).std(-1)
r1 = lambda p, x: 1 - ((p - x) ** 2).sum() / (x ** 2).sum()
rr = lambda p, x: np.corrcoef(p, x)[0, 1]
lsq = lambda p, x: (p * x).sum() / (p ** 2).sum()
def ci(f, *xs):
    """percentile interval of f over the window bootstrap of means (panels fixed)"""
    b = [boot(x) for x in xs]; v = np.array([f(*[y[..., i] for y in b]) for i in range(NB)]); return np.percentile(v, [2.5, 97.5])
MECH = ("met", "jac", "NL")
def table(name, ids, P, rows=True):
    print(f"\n== {name}: mean (SE), units 1e-3 nat"); m = {k: v.mean(1) for k, v in P.items()}; s = {k: se(v) for k, v in P.items()}; cols = ("C", "GN", "NL", "A0", "met", "jac", "met1", "jac1", "met2", "jac2", "gap", "top1", "CE")
    if rows:
        print("panel  meanD " + " ".join(f"{c:>13s}" for c in cols))
        for i, id_ in enumerate(ids): print(f"{id_:6s} {m['D'][i]:.3f} " + " ".join(f"{1e3 * m[c][i]:+6.2f}({1e3 * s[c][i]:.2f})".rjust(13) for c in cols))
    n = len(ids); C = m["C"]; print(f"closure: mean |gap| {np.abs(m['gap']).mean():.6f}, max {np.abs(m['gap']).max():.6f}, rms gap / rms C {np.sqrt((m['gap'] ** 2).mean() / (C ** 2).mean()):.3f}")
    for k in ("GN", "NL", "A0", "met", "jac"): print(f"  {k:3s}: sign equals C's on {int((np.sign(m[k]) == np.sign(C)).sum())} of {n}; median |x|/|C| {np.median(np.abs(m[k] / C)):.2f}; r with C {rr(m[k], C):+.2f}; pooled |x| / pooled |C| {np.abs(m[k]).sum() / np.abs(C).sum():.2f}; beyond 2 SE on {int((np.abs(m[k]) > 2 * s[k]).sum())}")
    sh = {k: np.abs(m[k]) / sum(np.abs(m[j]) for j in MECH) for k in MECH}; print("  share of |metric|+|Jacobian|+|curvature|, symmetric split, median:", {k: round(float(np.median(v)), 3) for k, v in sh.items()}, "largest on", {k: int(sum(max(MECH, key=lambda j: sh[j][i]) == k for i in range(n))) for k in MECH})
    for a, b in (("met1", "jac1"), ("met2", "jac2")): t = np.abs(m[a]) + np.abs(m[b]) + np.abs(m["NL"]); print(f"  order {'metric first' if a == 'met1' else 'Jacobian first'}, median share:", {k: round(float(np.median(np.abs(m[k]) / t)), 3) for k in (a, b, "NL")})
    for nm, x in (("A0", m["A0"]), ("A0+metric", m["A0"] + m["met"]), ("A0+Jacobian", m["A0"] + m["jac"]), ("A0+curvature", m["A0"] + m["NL"]), ("GN = A0+metric+Jacobian", m["GN"]), ("NL alone", m["NL"])): print(f"  {nm:24s} against C: sign {int((np.sign(x) == np.sign(C)).sum())} of {n}, r {rr(x, C):+.2f}, R1 {r1(x, C):+.2f}")
    return m, s
if __name__ == "__main__":
    ra12, ra20, rm, rw, re_, rd = (ld(s) for s in ("ra12-A", "ra20-A", "rm-A", "rw-A", "re-A", "rd-A")); ev = np.load(IT / "eval-A.npz")["D"]; idx = {p: i for i, p in enumerate([k for k, p in PP.items() if p["menu"] != "NOISE"])}
    for z, W in ((ra12, 32), (ra20, 16)):
        if z is not None: print("corners against eval-A.npz: largest gap a window, KL / top-1 / CE", np.abs(np.stack([z["K"][i] - ev[4 * idx[str(p)]:4 * idx[str(p)] + 4, :W] for i, p in enumerate(z["ids"])])).max((0, 1, 2)))
    P12 = parts(ra12["K"], ra12["O"], ra12["A"]); id12 = [str(x) for x in ra12["ids"]]; m12, s12 = table("R-A, .5 b/w container, output gate, 12 panels beyond noise, 32 windows", id12, P12)
    if ra20 is not None:
        P20 = parts(ra20["K"], ra20["O"], ra20["A"]); table("R-A, the 20 panels inside noise, 16 windows", [str(x) for x in ra20["ids"]], P20); table("R-A, all 32 panels, first 16 windows", id12 + [str(x) for x in ra20["ids"]], {k: np.concatenate([P12[k][:, :16], P20[k]]) for k in P12}, rows=False)
    k9 = int((np.sign(m12["NL"]) == np.sign(m12["C"])).sum()); print(f"\nLINE a: sign(NL) = sign(C) on {k9} of 12 (needs 9); median |NL|/|C| {np.median(np.abs(m12['NL'] / m12['C'])):.2f} (KILL under .50); bootstrap interval of the count {ci(lambda n, c: (np.sign(n) == np.sign(c)).sum(), P12['NL'], P12['C'])}")
    if rw is not None:
        PW = parts(rw["K"], rw["O"], rw["A"]); idw = [str(x) for x in rw["ids"]]; mw, _ = table("R-A on the WEIGHT path, 8 panels (4 all-MLP, 4 with attention), 16 windows", idw, PW); mo, _ = table("same panels and windows, output gate", idw, {k: v[[id12.index(i) for i in idw], :16] for k, v in P12.items()})
        dom = {n: max(MECH, key=lambda k: np.abs(m_[k]).sum()) for n, m_ in (("weight", mw), ("gate", mo))}; print("LINE i: dominant mechanism by pooled |x|:", dom, {n: {k: round(1e3 * float(np.abs(m_[k]).sum()), 2) for k in MECH} for n, m_ in (("weight", mw), ("gate", mo))})
    print("\n== R-B: D''(s) along the coding path, 16 windows")
    share = {}
    for anc, nm in (("B", "GPTQ 3 bits"), ("C", "1.0 b/w"), ("A", ".5 b/w")):
        z = ld(f"rb-{anc}")
        if z is None: continue
        for path in "ow":
            o = z[path]; m = o.mean(0); dd = o[..., 1] + o[..., 2]; s_ = boot(dd.T).std(-1); hi = np.percentile(boot(dd.T), 97.5, axis=-1); print(f"-- {nm}, path {'output gate' if path == 'o' else 'weights'}; rms |GN+NL - direct D''| {np.sqrt(((m[:, 1] + m[:, 2] - m[:, 4]) ** 2).mean()):.4f}; rms |NL fourth - second order| {np.sqrt(((m[:, 2] - m[:, 3]) ** 2).mean()):.4f}")
            for j in range(17): print(f"   s {j / 16:.4f}  D {m[j, 0]:.4f}  GN {m[j, 1]:+8.3f}  NL {m[j, 2]:+8.3f}  D'' {dd[:, j].mean():+8.3f} (SE {s_[j]:.3f})  NL/GN {m[j, 2] / m[j, 1]:+.3f}" + ("  NEGATIVE beyond 95 %" if hi[j] < 0 else ""))
            share[anc, path] = np.abs(m[:, 2]).mean() / m[:, 1].mean(); print(f"   mean over s of |NL| / mean GN: {share[anc, path]:.3f}; negative beyond the interval at {int((hi < 0).sum())} of 17 levels")
    print("LINE d (output gate): ratio GPTQ, 1.0, .5:", [round(float(share[a, "o"]), 3) for a in "BCA" if (a, "o") in share])
    for anc in "CB":
        z = ld(f"rc-{anc}")
        if z is not None: table(f"R-C, anchor {'1.0 b/w' if anc == 'C' else 'GPTQ 3 bits'}, 8 panels, 16 windows", [str(x) for x in z["ids"]], parts(z["K"], z["O"], z["A"]))
    table("R-C, .5 b/w on the same 8 panels and 16 windows", SETS["S8"], {k: v[[id12.index(i) for i in SETS["S8"]], :16] for k, v in P12.items()}, rows=False)
    if rd is not None:
        print("\n== R-D: C(s)/s^2, 16 windows, units 1e-3 nat"); s = .125; c_ = np.tensordot(sg, rd["K0.125"], (0, 1))[..., 0] / s ** 2; a_ = rd["A12"] / s ** 2; d_ = c_ - a_; mc, ma = c_.mean(1), a_.mean(1)
        for i, p in enumerate(rd["ids12"]): print(f"  {p} s .125 meanD {rd['K0.125'][i, ..., 0].mean():.4f} C/s2 {1e3 * mc[i]:+.2f}({1e3 * se(c_)[i]:.2f}) A0 {1e3 * ma[i]:+.2f} difference {1e3 * d_[i].mean():+.2f}({1e3 * se(d_)[i]:.2f}) | C(1) {1e3 * P12['C'][i, :16].mean():+.2f}")
        print(f"LINE e: sign C(.125) = sign A0 on {int((np.sign(mc) == np.sign(ma)).sum())} of 12 (needs 10); r {rr(mc, ma):+.3f} (needs .90); within 2 SE on {int((np.abs(d_.mean(1)) < 2 * se(d_)).sum())}; r of C(.125) with C(1) {rr(mc, P12['C'][:, :16].mean(1)):+.2f}")
        c7 = np.tensordot(sg, rd["K0.75"], (0, 1))[..., 0] / .75 ** 2; print("s = .75, corners only, C/s2 (SE):", {str(p): f"{1e3 * c7[i].mean():+.2f}({1e3 * se(c7)[i]:.2f}) meanD {rd['K0.75'][i, ..., 0].mean():.3f}" for i, p in enumerate(rd["ids"])})
        for s in (.25, .5):
            P = parts(rd[f"K{s}"], rd[f"O{s}"], rd[f"A{s}"]); P = {k: (v if k in ("D", "top1", "CE") else v / s ** 2) for k, v in P.items()}; table(f"R-D s = {s}, terms divided by s^2", [str(x) for x in rd["ids"]], P)
        table("R-D s = 1 (from R-A), same panels and windows", SETS["S6"], {k: v[[id12.index(i) for i in SETS["S6"]], :16] for k, v in P12.items()})
    if re_ is not None:
        print("\n== R-E: C in contexts of equal served bytes, 32 windows, units 1e-3 nat"); c_ = np.tensordot(sg, re_["K"], (0, 1)); fl = 0; anyf = 0
        for j, i in enumerate(SETS["S8"]):
            h_ = [p for p in idx if PP[p]["quad"] == PP[i]["quad"] and PP[p]["ctx"] == "half"][0]; k = ev[4 * idx[h_]:4 * idx[h_] + 4]; W = np.stack([np.tensordot(sg, k, 1)[:, 0]] + [c_[3 * j + r, :, 0] for r in range(3)]); m, s = W.mean(1), se(W); b = np.abs(m) > 2 * s; f = bool((b & (m > 0)).any() and (b & (m < 0)).any()); fl += f; dmax = max((abs((W[x] - W[y]).mean()) / se(W[x] - W[y]), x, y) for x in range(4) for y in range(x)); anyf += dmax[0] > 2.64
            print(f"  q{PP[i]['quad']:02d}: half(known) " + "  ".join(f"{1e3 * a:+.2f}({1e3 * t:.2f}){'*' if u else ' '}" for a, t, u in zip(m, s, b)) + f"   sign change beyond noise: {f}; largest paired difference {dmax[0]:.1f} SE")
        print(f"LINE f: {fl} of 8 quadruplets change sign with both beyond 2 SE (needs 2); {anyf} of 8 have a context difference beyond 2.64 SE (six pairs, Bonferroni 5 %)")
    print("\n== R-F: clean-map propagation P3"); T_ = {r["panel"]: r for r in csv.DictReader(open(IT / "table.csv")) if r["anchor"] == "A"}; p3 = np.array([float(T_[i]["C_P3"]) for i in id12]); p4 = np.array([float(T_[i]["C_P4"]) for i in id12])
    def cmp(nm, p, x): sh = np.array([r1(np.random.default_rng(i).permutation(p), x) for i in range(5000)]); print(f"  {nm}: r {rr(p, x):+.2f}, scale {lsq(p, x):+.2f}, R1 {r1(p, x):+.2f}; shuffled pairing R1 95th percentile {np.percentile(sh, 95):+.2f}, p {(sh >= r1(p, x)).mean():.3f}; sign {int((np.sign(p) == np.sign(x)).sum())} of {len(x)}")
    Z = {"C": m12["C"], "C - A0": m12["C"] - m12["A0"], "NL": m12["NL"], "metric + Jacobian": m12["GN"] - m12["A0"], "GN": m12["GN"]}
    for nm, x in Z.items(): cmp(f"sealed P3 (PRED lot) against {nm:18s}", p3, x)
    for nm, x in Z.items(): cmp(f"A0 against {nm:18s}", m12["A0"], x)
    cmp("P3 - P4 (both PRED) against C - A0", p3 - p4, Z["C - A0"]); print("  yesterday's P4 against A0 here: r", round(rr(p4, m12["A0"]), 3), "scale", round(lsq(p4, m12["A0"]), 3))
    if rm is not None:
        PM = parts(rm["K"], rm["O"], rm["A"]); mm, _ = table("R-F, the propagated model's own split, 12 panels, 16 windows (same EVAL windows)", id12, PM); Rl = {k: v[:, :16].mean(1) for k, v in P12.items()}; print("  map's term against the real term, same windows:")
        for k in ("C", "GN", "NL", "met", "jac"): cmp(f"{k:4s}", mm[k], Rl[k])
        cmp("map C - A0 against C - A0", mm["C"] - mm["A0"], Rl["C"] - Rl["A0"]); print("  map NL: window-bootstrap interval of r with the real NL", ci(rr, PM["NL"], P12["NL"][:, :16]).round(2), "of R1", ci(r1, PM["NL"], P12["NL"][:, :16]).round(2))
