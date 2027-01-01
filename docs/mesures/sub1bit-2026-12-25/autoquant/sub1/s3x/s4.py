"""Task 1 and 3d of the S3.x scoping: S2 reproduced, S4 = S2's formula with R replaced by TRUE, arithmetic on stored arrays. CPU, no model.
usage: s4.py   (reads prices/, theory10/derive2/X/inplace.npz; writes only here)"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "4"
import json, subprocess, sys, types, numpy as np
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; SUB = HERE.parent; PR = SUB / "prices"; RUNS = SUB.parents[1]
src = (PR / "solve.py").read_text(); cut = src.rindex('{"gates": gates'); S = types.ModuleType("solve"); S.__file__ = str(PR / "solve.py"); exec(compile(src[:cut], "solve.py", "exec"), S.__dict__)   # the sealed solver, its command line left out
K, c0, R, L_ = S.load(); S1 = K.mean(2); n0 = lambda p: np.nan_to_num(p, nan=0); solve = lambda p, home=S.HL: S.knap(n0(p), S.SIZE, S.NL, S.CAP - S.FIXED, home); r_ = S.rows; H = S.HL
kd = np.array([g for _, g in S.G]); bl = np.array([L for L, _ in S.G]); name = [f"{L} {g}" for L, g in S.G]
Z = np.load(RUNS / "theory10/derive2/X/inplace.npz", allow_pickle=False); lab = [str(x) for x in Z["groups"]]; assert lab == name, lab[:4]
Tw = Z["base"][:, 0].astype(float).mean(1)[:, None] - Z["kl"][:, 0].astype(float).mean(2); TRUE = Tw.mean(0); Gx = Z["grad"].mean(0)          # (16 windows, 84)
print("TRUE sum", TRUE.sum(), "at or under 0:", (TRUE <= 0).sum(), [name[i] for i in np.flatnonzero(TRUE <= 0)], "median", np.median(TRUE))
price = lambda r, floor: S1 * (np.maximum(r, floor) / S1[r_, H])[:, None]; rule = lambda r: .01 * np.median(r)
A, P = {}, {}
P["S1"], P["S2"] = S1, price(R, rule(R)); A["HAND"] = H.copy(); A["S1"], A["S2"] = solve(P["S1"]), solve(P["S2"])
for n in ("S1", "S2"): assert json.dumps(S.table(A[n]), indent=0) == (PR / f"alloc_{n}.json").read_text(), f"{n} NOT REPRODUCED: stop"
print("S1 and S2 tables reproduced, byte for byte")
f = rule(TRUE); P["S4"] = price(TRUE, f); A["S4"] = solve(P["S4"]); lowf = np.flatnonzero(TRUE < f); print("floor", f, "groups floored", len(lowf), [name[i] for i in lowf])
floors = {"1e-9 nat": 1e-9, "1e-6 nat": 1e-6, "1 % of the median (the rule)": f, "1e-4 nat": 1e-4, "10 % of the median": 10 * f, "3e-3 nat": 3e-3, "the median": np.median(TRUE)}
def bylev(x): return " ".join(map(str, x))
FL = {}
for n, v in floors.items(): x = solve(price(TRUE, v)); FL[n] = (v, int((TRUE < v).sum()), x)
s = S.SIZE.copy(); q = n0(P["S4"]).copy()
for i in lowf:                                                                # the floored groups pinned at HAND: what the floor frees
    q[i, :] = 1e6; q[i, H[i]] = 0
PIN = solve(q)
q = n0(P["S2"]).copy()
for i in lowf: q[i, :] = 1e6; q[i, H[i]] = 0
PIN2 = solve(q); GX = solve(price(Gx, rule(Gx)))                               # S2 with the gradient of the X windows: the effect of windows and conventions alone
rng = np.random.default_rng(0); boot = []
for _ in range(100):
    w = rng.integers(0, 16, 16); t = Tw[w].mean(0); boot.append(solve(price(t, rule(t))))
boot = np.array(boot); bd = (boot != A["S4"]).sum(1)
def margins(p, x):                                                            # least loss in summed price when a group is forbidden its chosen level: 0 = a tie
    b = n0(p)[r_, x].sum(); m = np.zeros(84)
    for i in range(84): q = n0(p).copy(); q[i, x[i]] = 1e6; m[i] = q[r_, solve(q)].sum() - b
    return m
M = {n: margins(P[n], A[n]) for n in ("S2", "S4")}
def account(x, tag):
    t = HERE / f"tables/{tag}.json"; t.write_text(json.dumps(S.table(x), indent=0)); return account_file(t)
def account_file(t):
    c = [sys.executable, "-B", str(SUB / "build/recipe_alloc.py"), "--account-only", "--alloc", str(t), *"--channels --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --bpw 0.973 --product-word 48 --metric --ls-down --dose".split()]
    p = subprocess.run(c, capture_output=True, text=True); return p.returncode, (p.stdout + p.stderr).strip().splitlines()[-1]
if __name__ == "__main__":
    (HERE / "s4_table.json").write_text(json.dumps(S.table(A["S4"]), indent=0)); acc = {n: account(A[n], n) for n in ("S2", "S4")} | {"S4 pinned": account(PIN, "S4_pinned")}; print(acc)
    o = ["# S4 against S2: allocations", "", "*Computed* from stored arrays (`s4.py`). Nothing was built, no model was read. S4 = S2's formula, R replaced by TRUE (`theory10/derive2/X/inplace.npz`).", ""]
    o += ["S1 and S2 reproduced with the sealed solver: `alloc_S1.json` and `alloc_S2.json` byte for byte.", "", "R comes from the 16 AutoQuant price windows (2,048 tokens); TRUE from the 16 windows of X (1,024 tokens, 256 positions). Two window sets.", ""]
    lev = lambda x: {g: [S.table(x)[L][{'qk': 'q', 'vo': 'c', 'mlp': 'n'}[g]] for L in range(28)] for g in S.KINDS}
    v = {n: lev(A[n]) for n in A}; o += ["## Levels by block", "", "| block | q S2 | q S4 | channels S2 | channels S4 | neurons S2 | neurons S4 | S1 HAND-level KL, TRUE at or under 0 |", "|---|---|---|---|---|---|---|---|"]
    for L in range(28):
        b = lambda g: (f"{v['S2'][g][L]}", f"**{v['S4'][g][L]}**" if v["S2"][g][L] != v["S4"][g][L] else f"{v['S4'][g][L]}")
        o.append(f"| {L} | " + " | ".join(" | ".join(b(g)) for g in S.KINDS) + " | " + ", ".join(g for k, g in enumerate(S.KINDS) if TRUE[3 * L + k] <= 0) + " |")
    o[o.index("| block | q S2 | q S4 | channels S2 | channels S4 | neurons S2 | neurons S4 | S1 HAND-level KL, TRUE at or under 0 |")] = "| block | q S2 | q S4 | channels S2 | channels S4 | neurons S2 | neurons S4 | groups with TRUE at or under 0 |"
    D = lambda a, b: int((a != b).sum()); dk = lambda a, b: "/".join(str(int((a != b)[kd == g].sum())) for g in S.KINDS)
    o += ["", "## Differences and bits", "", "| pair | groups that differ | q+k / v+o / MLP |", "|---|---|---|"] + [f"| {a}, {b} | {D(A[a], A[b])} | {dk(A[a], A[b])} |" for a, b in (("S4", "S2"), ("S4", "HAND"), ("S2", "HAND"), ("S4", "S1"))]
    o += [f"| S2 (R of the 16 price windows), S2 with the gradient of the X windows | {D(A['S2'], GX)} | {dk(A['S2'], GX)} |", f"| S4, S2 with the gradient of the X windows | {D(A['S4'], GX)} | {dk(A['S4'], GX)} |"]
    two = lambda a, b: int((np.abs(a - b) > 1).sum()); o += ["", f"Groups that differ by two levels or more, S4 against S2: {two(A['S4'], A['S2'])}. Opposite sides of HAND: {int(((A['S4'] - H) * (A['S2'] - H) < 0).sum())}.", ""]
    mb = lambda x, m: float((S.SIZE[r_, x] - S.SIZE[r_, H])[m].sum()) / 1e6; mv = lambda x, y: float(np.abs(S.SIZE[r_, x] - S.SIZE[r_, y]).sum()) / 2e6
    o += ["| Mbit against HAND | bits | unused | builder's `--account-only` | blocks 0-6 | 7-13 | 14-20 | 21-27 | q+k | v+o | MLP |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in (("S2", A["S2"]), ("S4", A["S4"]), ("S4, floored groups pinned at HAND", PIN)):
        a = acc["S4 pinned" if "pinned" in n else n]; o.append(f"| {n} | {S.used(x):,} | {S.CAP - S.used(x):,} | rc {a[0]}, \"{a[1]}\" | " + " | ".join(f"{mb(x, (bl >= a) & (bl < a + 7)):+.2f}" for a in (0, 7, 14, 21)) + " | " + " | ".join(f"{mb(x, kd == g):+.2f}" for g in S.KINDS) + " |")
    o += ["", f"Bits moved between S2 and S4 (half the sum of absolute differences): {mv(A['S4'], A['S2']):.1f} Mbit. S2 against HAND: {mv(A['S2'], H):.1f}. S4 against HAND: {mv(A['S4'], H):.1f}.", "", "## Summed prices", "", "| allocation | under S1 | under S2 | under S4 |", "|---|---|---|---|"]
    pin = {"S4 pinned": PIN}; o += [f"| {n} | " + " | ".join(f"{n0(P[p])[r_, x].sum():.4f}" for p in ("S1", "S2", "S4")) + " |" for n, x in (A | pin).items()]
    o += ["", "## The floor", "", f"Rule of S2 (addendum section 4, `solve.py`): price at or under 0 replaced by 1 % of the median. For TRUE the median is {np.median(TRUE):.6f} nat, the floor {f:.2e}. At or under 0: {int((TRUE <= 0).sum())} groups. Floored: {len(lowf)}: " + ", ".join(f"{lab[i]} ({TRUE[i]:+.5f}, {S.O['levels'][kd[i]][A['S2'][i]]['level'] if kd[i] != 'qk' else S.O['levels']['qk'][A['S2'][i]]['level'][0]} in S2, {S.O['levels'][kd[i]][A['S4'][i]]['level'] if kd[i] != 'qk' else S.O['levels']['qk'][A['S4'][i]]['level'][0]} in S4)" for i in lowf) + ".", ""]
    o += ["| floor | nat | groups floored | groups changed against S4 | against S2 |", "|---|---|---|---|---|"] + [f"| {n} | {a:.2e} | {k} | {D(x, A['S4'])} | {D(x, A['S2'])} |" for n, (a, k, x) in FL.items()] + [f"| floored groups pinned at HAND | | {len(lowf)} | {D(PIN, A['S4'])} ({int((PIN != A['S4'])[lowf].sum())} of them floored groups) | {D(PIN, A['S2'])} |"]
    o += ["", f"Floored groups are at their lowest level in S4: {int((A['S4'][lowf] == 0).sum())} of {len(lowf)}; in S2: {int((A['S2'][lowf] == 0).sum())}. They free {-(S.SIZE[lowf, A['S4'][lowf]] - S.SIZE[lowf, H[lowf]]).sum() / 1e6:.2f} Mbit against HAND in S4, {-(S.SIZE[lowf, A['S2'][lowf]] - S.SIZE[lowf, H[lowf]]).sum() / 1e6:.2f} in S2. Of the {D(A['S4'], A['S2'])} differences with S2, {int((A['S4'] != A['S2'])[lowf].sum())} are floored groups.", ""]
    se = Tw.std(0, ddof=1) / 4; o += ["## Ties and stability", "", "Margin of a group: the rise of the summed price when its chosen level is forbidden (84 more solves). Zero would be a tie.", ""]
    for n in M: o.append(f"- {n}: smallest margin {M[n].min():.2e} nat ({lab[int(M[n].argmin())]}), exact ties {int((M[n] <= 1e-15).sum())}, groups under 1e-4 nat {int((M[n] < 1e-4).sum())}, under 1e-3 {int((M[n] < 1e-3).sum())}.")
    o += [f"- Resampling the 16 windows of TRUE 100 times (S1 fixed): {bd.min()}, {np.median(bd):.0f}, {bd.max()} groups change in S4 (least, median, most).", f"- TRUE within two standard errors over windows of 0: {int((np.abs(TRUE) < 2 * se).sum())} of 84 groups. Of the 12 at or under 0, below -2 standard errors: {int(((TRUE <= 0) & (TRUE < -2 * se)).sum())}."]
    d = np.flatnonzero(A["S4"] != A["S2"]); stable = (boot == A["S4"]).mean(0); o.append(f"- Of the {len(d)} groups where S4 and S2 differ, S4's level is the same in at least 95 % of the resamplings for {int((stable[d] >= .95).sum())}.")
    (HERE / "s4_compare.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
    # ---- the 12 pairs
    vo = {L: 3 * L + 1 for L in range(28)}; Rw = np.load(PR / "R.npz")["R"].reshape(84, 16); pairs = [(i, i + 12) for i in range(3, 15)]
    def diff(p, i, j): a, b = vo[i], vo[j]; return p[a, 0] + p[b, 2] - p[a, 2] - p[b, 0]                  # price(360 at i, 600 at j) - price(600 at i, 360 at j): positive = give to the shallow block
    def rel(p, i, j): a, b = vo[i], vo[j]; h = p[a, 1] + p[b, 1]; return p[a, 0] + p[b, 2] - h, p[a, 2] + p[b, 0] - h
    B = {n: [] for n in ("S1", "S2", "S4")}; g = np.random.default_rng(1)
    for _ in range(2000):
        w, u = g.integers(0, 16, 16), g.integers(0, 16, 16); s1 = K[:, :, w].mean(2); q = lambda r: s1 * (np.maximum(r, rule(r)) / s1[r_, H])[:, None]
        for n, p in (("S1", s1), ("S2", q(Rw[:, w].mean(1))), ("S4", q(Tw[u].mean(0)))): B[n].append([diff(p, i, j) for i, j in pairs])
    B = {n: np.array(x) for n, x in B.items()}; w = ["# The 12 pairs: orientation predicted by S1, S2 and S4", "", "*Computed* from stored arrays (`s4.py`); nothing built. D = price(360 at i, 600 at i+12) minus price(600 at i, 360 at i+12), 1e-3 nat. **Positive: give the channels to the shallow block i.** In parentheses, the share of 2,000 resamplings of the 16 windows with the same sign. S4 under S2's floor rule; * marks a floored group in the pair.", "", "| pair | S1 | S2 | S4 | S2 and S4 | R i, i+12 | TRUE i, i+12 |", "|---|---|---|---|---|---|---|"]
    DD = {}
    for k, (i, j) in enumerate(pairs):
        d = {n: diff(P[n], i, j) for n in B}; DD[i] = d; a, b = vo[i], vo[j]; st = lambda n: f"{1e3 * d[n]:+.2f} ({(np.sign(B[n][:, k]) == np.sign(d[n])).mean():.2f})"
        star = lambda x: "*" if x in lowf else ""; w.append(f"| {i}, {j} | {st('S1')} | {st('S2')} | {st('S4')} | {'agree' if d['S2'] * d['S4'] > 0 else '**DISAGREE**'} | {1e3 * R[a]:.2f}, {1e3 * R[b]:.2f} | {1e3 * TRUE[a]:.2f}{star(a)}, {1e3 * TRUE[b]:.2f}{star(b)} |")
    dis = [f"({i}, {i + 12})" for i in DD if DD[i]["S2"] * DD[i]["S4"] <= 0]; w += ["", f"S2 and S4 disagree on {len(dis)} of 12: {', '.join(dis) or 'none'}. S1 and S2: " + (", ".join(f"({i}, {i + 12})" for i in DD if DD[i]["S1"] * DD[i]["S2"] <= 0) or "none") + ". S1 and S4: " + (", ".join(f"({i}, {i + 12})" for i in DD if DD[i]["S1"] * DD[i]["S4"] <= 0) or "none") + "."]
    w += ["", "Sum over the 12 pairs of |D|, 1e-3 nat: " + ", ".join(f"{n} {1e3 * sum(abs(DD[i][n]) for i in DD):.1f}" for n in B) + ". On the pairs where S2 and S4 disagree: " + ", ".join(f"{n} {1e3 * sum(abs(DD[i][n]) for i in DD if DD[i]['S2'] * DD[i]['S4'] <= 0):.1f}" for n in B) + ".", "", "Price against 480/480, 1e-3 nat, for (360, 600) then (600, 360). Negative: the transfer is predicted to gain.", "", "| pair | S1 | S2 | S4 |", "|---|---|---|---|"]
    w += [f"| {i}, {j} | " + " | ".join("{:+.2f}, {:+.2f}".format(*(1e3 * x for x in rel(P[n], i, j))) for n in B) + " |" for i, j in pairs]
    (HERE / "pairs_s2_s4.md").write_text("\n".join(w) + "\n"); print("\n".join(w))
