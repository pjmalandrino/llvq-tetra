"""POST HOC, written after anchor A's report was read (no line depends on it): the R1 ceiling with both noise sources, the correlation of every predictor with the real C,
the sign agreement and R1 by context, and the sign-flipped original-state predictors. Reuses report.py's compute()."""
import sys, types
import numpy as np
from pathlib import Path
TOP = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/interact")
src = (TOP / "report.py").read_text().split("rows = []; JUD = {}")[0]; g = {}; exec(compile(src.replace("ANCS = sys.argv[1:] or", "ANCS ="), "report_head", "exec"), g)
compute, r1, NP, CTX, MENU, NAMES = g["compute"], g["r1"], g["NP"], g["CTX"], g["MENU"], g["NAMES"]
out = []
for anc in sys.argv[1:] or ["A", "B"]:
    pr = np.load(TOP / f"pred-{anc}.npz"); ev = np.load(TOP / f"eval-{anc}.npz"); R = dict(PD=pr["PD"], PP=pr["PP"], JW=pr["JW"], DE=ev["D"][:, :, 0])
    Wp, We = R["PD"].shape[-1], R["DE"].shape[-1]; Dr, Cr, Cp, Do = compute(R, np.arange(Wp), np.arange(We)); rng = np.random.default_rng(29)
    seE = np.array([compute(R, np.arange(Wp), rng.integers(0, We, We))[1] for _ in range(2000)]).std(0); seP = np.array([compute(R, rng.integers(0, Wp, Wp), np.arange(We))[2] for _ in range(2000)]).std(0)
    out.append(f"== {anc}: R1 ceiling, EVAL noise only {1 - (seE ** 2).sum() / (Cr ** 2).sum():.3f}; EVAL + PRED noise of a perfect predictor with P3's lot noise {1 - ((seE ** 2) + seP[3] ** 2).sum() / (Cr ** 2).sum():.3f}")
    out.append("   Pearson r with the real C (all panels | small | half): " + "; ".join(f"{NAMES[m]} {np.corrcoef(Cp[m], Cr)[0, 1]:+.2f} | {np.corrcoef(Cp[m][CTX == 'small'], Cr[CTX == 'small'])[0, 1]:+.2f} | {np.corrcoef(Cp[m][CTX == 'half'], Cr[CTX == 'half'])[0, 1]:+.2f}" for m in range(1, 6)))
    out.append("   sign agreement by context (small | half): " + "; ".join(f"{NAMES[m]} {100 * (np.sign(Cp[m][CTX == 'small']) == np.sign(Cr[CTX == 'small'])).mean():.0f} | {100 * (np.sign(Cp[m][CTX == 'half']) == np.sign(Cr[CTX == 'half'])).mean():.0f} %" for m in range(1, 6)))
    out.append("   R1 by context (small | half): " + "; ".join(f"{NAMES[m]} {r1(Cp[m][CTX == 'small'], Cr[CTX == 'small']):+.2f} | {r1(Cp[m][CTX == 'half'], Cr[CTX == 'half']):+.2f}" for m in range(1, 6)))
    big = np.abs(Cr) > 2 * seE; out.append(f"   on the {int(big.sum())} panels with |C| > 2 SE: sign agreement " + "; ".join(f"{NAMES[m]} {100 * (np.sign(Cp[m][big]) == np.sign(Cr[big])).mean():.0f} %" for m in range(1, 6)))
    out.append(f"   sign-flipped original-state predictors, R1: -P4 {r1(-Cp[4], Cr):+.3f}, -P5 {r1(-Cp[5], Cr):+.3f}; scale fitted post hoc (least squares through 0) and the R1 it reaches: " + "; ".join(f"{NAMES[m]} x{(Cp[m] @ Cr) / (Cp[m] @ Cp[m]):+.2f} -> {r1(Cp[m] * (Cp[m] @ Cr) / (Cp[m] @ Cp[m]), Cr):+.3f}" for m in range(1, 6)))
    out.append(f"   brackets: share of panels whose two brackets have the same sign {100 * (np.sign(Dr[:, 0] - Dr[:, 1]) == np.sign(Dr[:, 2] - Dr[:, 3])).mean():.0f} %; median |bracket| {np.median(np.abs(np.r_[Dr[:, 0] - Dr[:, 1], Dr[:, 2] - Dr[:, 3]])):.4f} against median |C| {np.median(np.abs(Cr)):.4f}")
print("\n".join(out)); (TOP / "posthoc.txt").write_text("\n".join(out) + "\n")
