"""LINES.md readings R1-R5, the noise of C, and the five lines, from panels.json, pred-<A|B>.npz, eval-<A|B>.npz. CPU only. usage: report.py [A B]"""
import json, sys, hashlib, csv
from pathlib import Path
import numpy as np
TOP = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/interact")
st = (TOP / "SEAL.sha256").read_text()
for f in ("LINES.md", "PREDICT.md", "interact.py", "lots.json", "panels.json", "PREDICTIONS-A.csv", "PREDICTIONS-B.csv", "report.py"):
    assert hashlib.sha256((TOP / f).read_bytes()).hexdigest() in st, f"{f} not sealed"
PAN = json.loads((TOP / "panels.json").read_text()); PANELS = [p for p in PAN["panels"] if p["menu"] != "NOISE"]; QUADS = sorted({p["quad"] for p in PANELS})
NP = len(PANELS); S4 = np.array([1., -1., -1., 1.]); S5 = np.array([1., 1., -1., -1.]); NAMES = ["P0", "P1", "P2", "P3", "P4", "P5"]; NB = 2000
PQ = np.array([QUADS.index(p["quad"]) for p in PANELS]); MENU = np.array([p["menu"] for p in PANELS]); CTX = np.array([p["ctx"] for p in PANELS])
QMENU = np.array([next(p["menu"] for p in PANELS if p["quad"] == q) for q in QUADS])
U = [[np.array([0. if k in p["alloc"][xy] else 1. for k in range(1, 56)]) for xy in ("ab", "ac", "bd", "cd")] for p in PANELS]
IJ = [tuple((p["q"][x] - 1, p["q"][y] - 1) for x, y in (("a", "b"), ("c", "d"), ("a", "c"), ("b", "d"))) for p in PANELS]
ANCS = sys.argv[1:] or ["A", "B"]; L = []; P_ = lambda *a: (L.append(" ".join(str(x) for x in a)), print(L[-1]))


def compute(R, wp, we):
    """real D (panel x 4), real C, predicted C (6 x panel), own D (P1..P4: 4 x panel x 4)"""
    pd = R["PD"][:, :, wp].mean(-1); pp = R["PP"][:, wp].mean(-1); J = R["JW"][wp].mean(0); de = R["DE"][:, we].mean(-1)
    Dr = de.reshape(NP, 4); Cr = Dr @ S4; Dm = pd.reshape(NP, 4, 3); Cp = np.zeros((6, NP)); Do = np.zeros((4, NP, 4))
    for m in range(3): Cp[1 + m] = Dm[:, :, m] @ S4; Do[m] = Dm[:, :, m]
    for i in range(NP):
        (ab, cd, ac, bd) = IJ[i]; Cp[4, i] = 2 * (J[ab] + J[cd] - J[ac] - J[bd]); Cp[5, i] = pp[4 * PQ[i]:4 * PQ[i] + 4] @ S5; Do[3, i] = [u @ J @ u for u in U[i]]
    return Dr, Cr, Cp, Do


def r1(cp, cr): return 1 - ((cp - cr) ** 2).sum() / (cr ** 2).sum()
def regret_oracle(Dr, Cr, cp):
    """choice among the four with the REAL main effects and the PREDICTED interaction"""
    Dh = Dr - np.outer(Cr / 4, S4) + np.outer(cp / 4, S4); ch = Dh.argmin(1); return Dr[np.arange(len(Dr)), ch] - Dr.min(1)
def regret_own(Dr, Do): ch = Do.argmin(1); return Dr[np.arange(len(Dr)), ch] - Dr.min(1)
def inversions(Dr, Cr, cp, Do=None):
    b1, b2 = Dr[:, 0] - Dr[:, 1], Dr[:, 2] - Dr[:, 3]; real = np.sign(b1) != np.sign(b2)
    if Do is None: g = (b1 + b2) / 2; p1, p2 = g + cp / 2, g - cp / 2
    else: p1, p2 = Do[:, 0] - Do[:, 1], Do[:, 2] - Do[:, 3]
    pred = np.sign(p1) != np.sign(p2); return int(real.sum()), int((real & pred).sum()), int(pred.sum()), int((real & pred).sum())
def dC(C):
    """change of C from the small to the half context, by quadruplet (order of QUADS)"""
    return np.array([C[(PQ == qi) & (CTX == "half")][0] - C[(PQ == qi) & (CTX == "small")][0] for qi in range(len(QUADS))])


rows = []; JUD = {}
for anc in ANCS:
    pr = np.load(TOP / f"pred-{anc}.npz"); ev = np.load(TOP / f"eval-{anc}.npz"); R = dict(PD=pr["PD"], PP=pr["PP"], JW=pr["JW"], DE=ev["D"][:, :, 0])
    Wp, We = R["PD"].shape[-1], R["DE"].shape[-1]; allp, alle = np.arange(Wp), np.arange(We); Dr, Cr, Cp, Do = compute(R, allp, alle)
    rng = np.random.default_rng(29); bsC = []; bsP = []
    for _ in range(NB): we = rng.integers(0, We, We); bsC.append(compute(R, allp, we)[1])
    for _ in range(NB): wp = rng.integers(0, Wp, Wp); bsP.append(compute(R, wp, alle)[2])
    bsC = np.array(bsC); bsP = np.array(bsP); seC = bsC.std(0); seD = np.array([dC(x) for x in bsC]).std(0); dCr = dC(Cr); seP = bsP.std(0)
    P_(f"=================== anchor {anc}: anchor KL on EVAL {ev['anchor'][:, 0].mean():.4f}; {NP} panels, {len(QUADS)} quadruplets; PRED windows {Wp}, EVAL windows {We}")
    P_(f"NOISE (EVAL window bootstrap, four allocations of a panel together): median |C| {np.median(np.abs(Cr)):.5f}, median SE(C) {np.median(seC):.5f}; panels with |C| < 2 SE: {int((np.abs(Cr) < 2 * seC).sum())} of {NP}: {[p['id'] for p, x in zip(PANELS, np.abs(Cr) < 2 * seC) if x]}")
    P_(f"   R1 ceiling from the EVAL noise alone, 1 - sum SE^2 / sum C^2: {1 - (seC ** 2).sum() / (Cr ** 2).sum():.3f}; median |dC| {np.median(np.abs(dCr)):.5f}, median SE(dC) {np.median(seD):.5f}")
    P_("   prediction-lot noise (PRED window bootstrap), median SE of predicted C: " + ", ".join(f"{NAMES[m]} {np.median(seP[m]):.5f}" for m in range(1, 6)))
    P_("panel | menu ctx | a b c d | D(ab) D(ac) D(bd) D(cd) | C real [SE] | " + " ".join(NAMES[1:]))
    for i, p in enumerate(PANELS):
        g = p["q"]; P_(f"{p['id']} | {p['menu']} {p['ctx']:5s} | {g['a']} {g['b']} {g['c']} {g['d']} | " + " ".join(f"{x:.4f}" for x in Dr[i]) + f" | {Cr[i]:+.5f} [{seC[i]:.5f}] | " + " ".join(f"{Cp[m, i]:+.5f}" for m in range(1, 6)))
        rows.append(dict(anchor=anc, panel=p["id"], menu=p["menu"], ctx=p["ctx"], a=g["a"], b=g["b"], c=g["c"], d=g["d"], **{f"D_{xy}": Dr[i, j] for j, xy in enumerate(("ab", "ac", "bd", "cd"))}, C_real=Cr[i], C_se=seC[i], **{f"C_{NAMES[m]}": Cp[m, i] for m in range(6)}))
    # bootstrap over quadruplets (stratified by menu, both contexts together), EVAL windows and PRED windows
    rb = np.random.default_rng(31); B1 = np.zeros((NB, 6)); B4 = np.zeros((NB, 2)); qm = {m: np.flatnonzero(QMENU == m) for m in ("M1", "M2")}
    for b in range(NB):
        qs = np.concatenate([rb.choice(v, len(v)) for v in qm.values()]); pi = np.concatenate([np.flatnonzero(PQ == q) for q in qs])
        dr, cr, cp, do = compute(R, rb.integers(0, Wp, Wp), rb.integers(0, We, We)); B1[b] = [r1(cp[m, pi], cr[pi]) for m in range(6)]
        B4[b] = [regret_own(dr[pi], do[2, pi]).mean(), regret_own(dr[pi], do[3, pi]).mean()]
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    for sub, msk in (("all", np.ones(NP, bool)), ("M1", MENU == "M1"), ("M2", MENU == "M2")):
        P_(f"-- {anc} {sub} ({int(msk.sum())} panels; real inversions and regrets on these)")
        for m in range(6):
            cp = Cp[m, msk]; cr = Cr[msk]; R1 = r1(cp, cr); R2 = float((np.sign(cp) == np.sign(cr)).mean()) if m else float("nan")
            iv = inversions(Dr[msk], cr, cp); ro = regret_oracle(Dr[msk], cr, cp)
            own = (inversions(Dr[msk], cr, cp, Do[m - 1, msk]), regret_own(Dr[msk], Do[m - 1, msk])) if 1 <= m <= 4 else None
            dq = np.unique(PQ[msk]); dr_ = dCr[dq]; dp = dC(Cp[m])[dq] if m in (1, 2, 3) else np.zeros(len(dq)); R5 = 1 - ((dp - dr_) ** 2).sum() / (dr_ ** 2).sum(); bey = np.abs(dr_) > 2 * seD[dq]
            s5 = float((np.sign(dp) == np.sign(dr_)).mean()) if m in (1, 2, 3) else float("nan"); s5b = float((np.sign(dp[bey]) == np.sign(dr_[bey])).mean()) if m in (1, 2, 3) and bey.any() else float("nan")
            c_ = ci(B1[:, m]) if sub == "all" else (float("nan"), float("nan"))
            P_(f"{NAMES[m]} | R1 {R1:+.3f}" + (f" [{c_[0]:+.3f}, {c_[1]:+.3f}]" if sub == "all" else "") + f" | R2 sign {100 * R2:.1f} % | R3 oracle-main: real {iv[0]}, found {iv[1]}, announced {iv[2]}, true {iv[3]} | R4 oracle-main regret mean {ro.mean() * 1e3:.2f} mK, max {ro.max() * 1e3:.2f}"
               + (f" | own: R3 found {own[0][1]}/{own[0][0]}, announced {own[0][2]} true {own[0][3]}; R4 own regret mean {own[1].mean() * 1e3:.2f} mK, max {own[1].max() * 1e3:.2f}, zero-regret {int((own[1] == 0).sum())}/{len(own[1])}" if own else "")
               + f" | R5 {R5:+.3f}, dC sign {100 * s5:.0f} % (beyond noise {100 * s5b:.0f} % of {int(bey.sum())})")
            JUD[(anc, sub, m)] = dict(R1=R1, R2=R2, R5=R5, s5=s5, s5b=s5b, nbey=int(bey.sum()), ro=ro.mean(), own=None if own is None else own[1].mean())
    d35, d34 = B1[:, 3] - B1[:, 5], B1[:, 3] - B1[:, 4]; d4 = B4[:, 0] - B4[:, 1]
    P_(f"bootstrap (quadruplets by menu x EVAL windows x PRED windows, {NB}): R1(P3)-R1(P5) {Cp is not None and r1(Cp[3], Cr) - r1(Cp[5], Cr):+.3f} [{ci(d35)[0]:+.3f}, {ci(d35)[1]:+.3f}]; R1(P3)-R1(P4) {r1(Cp[3], Cr) - r1(Cp[4], Cr):+.3f} [{ci(d34)[0]:+.3f}, {ci(d34)[1]:+.3f}]; own regret P3-P4 {1e3 * (regret_own(Dr, Do[2]).mean() - regret_own(Dr, Do[3]).mean()):+.2f} mK [{1e3 * ci(d4)[0]:+.2f}, {1e3 * ci(d4)[1]:+.2f}]")
    JUD[(anc, "b")] = (ci(d35)[0] > 0 and ci(d34)[0] > 0); JUD[(anc, "e")] = not (ci(d4)[0] > 0); JUD[(anc, "c")] = (int((np.abs(dCr) > 2 * seD).sum()), len(dCr)); JUD[(anc, "d")] = (dC(Cp[3]), dCr, np.abs(dCr) > 2 * seD)
    P_(f"context change by quadruplet (dC = C(half) - C(small)): real [SE] | P1 P2 P3")
    for qi, q in enumerate(QUADS): P_(f"q{q:02d} {QMENU[qi]} | {dCr[qi]:+.5f} [{seD[qi]:.5f}]{' *' if abs(dCr[qi]) > 2 * seD[qi] else '  '} | " + " ".join(f"{dC(Cp[m])[qi]:+.5f}" for m in (1, 2, 3)))
    sec = pr["sec"]; P_(f"seconds on PRED ({Wp} windows): clean prep {sec[0]:.0f}, Gram {sec[1]:.0f}, map pairs {sec[2]:.0f}, propagation of {NP * 4} allocations x 3 maps {sec[3]:.0f}")

P_(""); P_("=================== LINES")
if all((a, "all", 3) in JUD for a in ("A", "B")):
    top = {a: max(range(6), key=lambda m: JUD[(a, "all", m)]["R1"]) for a in ("A", "B")}; kill = [a for a in ("A", "B") if JUD[(a, "all", 3)]["R1"] < 0]
    P_(f"(a) highest R1 by anchor: {top}; P3 below P0 on {kill} -> {'KILLED' if kill else 'HOLDS' if all(v == 3 for v in top.values()) else 'FAILS'}")
    P_(f"(b) intervals of R1(P3)-R1(P5) and R1(P3)-R1(P4) both above 0: A {JUD[('A', 'b')]}, B {JUD[('B', 'b')]} -> {'HOLDS' if JUD[('A', 'b')] or JUD[('B', 'b')] else 'FAILS'}")
    nc = sum(JUD[(a, 'c')][0] for a in ('A', 'B')); P_(f"(c) quadruplets whose C changes beyond 2 SE: A {JUD[('A', 'c')]}, B {JUD[('B', 'c')]}; pooled {nc} of 32 -> {'HOLDS' if nc >= 11 else 'FAILS'}")
    pp = np.concatenate([JUD[(a, 'd')][0] for a in ('A', 'B')]); rr = np.concatenate([JUD[(a, 'd')][1] for a in ('A', 'B')]); bb = np.concatenate([JUD[(a, 'd')][2] for a in ('A', 'B')])
    acc = float((np.sign(pp[bb]) == np.sign(rr[bb])).mean()) if bb.any() else float("nan"); P_(f"(d) P3's sign of dC on the {int(bb.sum())} quadruplets beyond noise (pooled): {100 * acc:.0f} %; on all 32: {100 * float((np.sign(pp) == np.sign(rr)).mean()):.0f} % -> {'HOLDS' if acc > .6 else 'FAILS' if bb.any() else 'NOT JUDGEABLE'}")
    P_(f"(e) own regret P3 not larger than P4's (interval of P3-P4 not wholly above 0): A {JUD[('A', 'e')]}, B {JUD[('B', 'e')]} -> {'HOLDS' if JUD[('A', 'e')] and JUD[('B', 'e')] else 'FAILS'}")
with open(TOP / "table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
(TOP / "report.txt").write_text("\n".join(L) + "\n")
