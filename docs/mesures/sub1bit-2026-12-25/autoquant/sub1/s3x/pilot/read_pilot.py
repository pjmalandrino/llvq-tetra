"""Paired readings on F. usage: read_pilot.py [selftest]   needs eval/PAIRvo.npz and eval/S2vo.npz; HAND and S2 come from build/eval. 4,000 resamplings of the 44 windows."""
import sys, numpy as np; from pathlib import Path
HERE = Path(__file__).resolve().parent; OLD = HERE.parents[1] / "build/eval"; DRAWS = 4000
KEYS = (("KL", "F_kl"), ("top-1", "F_top1"), ("cross-entropy", "F_ce"))
def bracket(d): i = np.random.default_rng(20261231).integers(0, len(d), (DRAWS, len(d))); return float(d.mean()), *map(float, np.percentile(d[i].mean(1), [2.5, 97.5]))
def line(m, lo, hi): return "HOLDS" if hi < 0 else "KILLED" if lo > 0 else "NOT SEPARATED"
def read(Z):
    n = {len(z["F_kl"]) for z in Z.values()}; assert n == {44}, n; r = next(iter(Z.values()))["F_ce0"]; assert all(np.allclose(z["F_ce0"], r, atol=1e-4) for z in Z.values()), "the original's cross-entropy differs: not the same positions"
    o = [f"Lot F, 44 windows of 2,048 tokens. Brackets: {DRAWS} resamplings of the windows. One seed.", f"{'':14}" + "".join(f"{k:>12}" for k in Z)]
    for lab, k, g in (("KL", "F_kl", lambda x: f"{x:.4f}"), ("perplexity", "F_ce", lambda x: f"{np.exp(x):.2f}"), ("cross-entropy", "F_ce", lambda x: f"{x:.4f}"), ("top-1 %", "F_top1", lambda x: f"{100 * x:.2f}")): o.append(f"{lab:14}" + "".join(f"{g(z[k].mean()):>12}" for z in Z.values()))
    o.append(f"{'original ppl':14}{np.exp(r.mean()):>12.2f}"); R = {}
    for a, b in (("PAIRvo", "S2vo"), ("PAIRvo", "HAND"), ("S2vo", "HAND"), ("PAIRvo", "S2"), ("S2vo", "S2")):
        o.append(f"{a} minus {b}")
        for lab, k in KEYS: d = Z[a][k] - Z[b][k]; m, lo, hi = bracket(d); R[a, b, lab] = (m, lo, hi); better = int(((d > 0) if k == "F_top1" else (d < 0)).sum()); o.append(f"    {lab:14}{m:+.4f} [{lo:+.4f}, {hi:+.4f}], better on {better} of 44" + ("  SEPARATED" if lo > 0 or hi < 0 else ""))
    v = line(*R["PAIRvo", "S2vo", "KL"]); o += [f"P1  PAIRvo has a lower KL on F than S2vo: {v}", "P2  (reported) lower than the hand recipe: PAIRvo " + line(*R["PAIRvo", "HAND", "KL"]) + ", S2vo " + line(*R["S2vo", "HAND", "KL"])]
    return v, R, "\n".join(o)
def selftest():
    g = np.random.default_rng(0); base = g.normal(.94, .1, 44); ce0 = g.normal(2.5, .3, 44); mk = lambda s, e: dict(F_kl=base + s + g.normal(0, e, 44), F_top1=.57 - s + g.normal(0, e / 10, 44), F_ce=ce0 + base + s, F_ce0=ce0)
    for s, want in ((-.03, "HOLDS"), (.03, "KILLED"), (0., "NOT SEPARATED")):
        Z = dict(HAND=mk(0, .01), S2=mk(-.09, .01), S2vo=mk(-.04, 0.)); Z["PAIRvo"] = {k: v + (s + g.normal(0, .02, 44) * (1 if s else .5) if k == "F_kl" else 0) for k, v in Z["S2vo"].items()}
        if not s: d = Z["PAIRvo"]["F_kl"] - Z["S2vo"]["F_kl"]; Z["PAIRvo"]["F_kl"] -= d.mean()
        v, R, t = read(Z); assert v == want, (s, v); assert R["S2vo", "HAND", "KL"][2] < 0
    m, lo, hi = bracket(g.normal(0, 1, 44)); assert lo < m < hi
    # the published lines of the earlier arms, S2 minus HAND (journal, point 374's sources)
    a, b = np.load(OLD / "S2_s0.npz"), np.load(OLD / "HAND_s0.npz"); m, lo, hi = bracket(a["F_kl"] - b["F_kl"]); assert abs(m + .0901) < 1e-4 and hi < 0
    bad = {k: dict(v) for k, v in Z.items()}; bad["PAIRvo"]["F_ce0"] = ce0 + 1
    try: read(bad); raise SystemExit("other positions were accepted")
    except AssertionError: pass
    print("read_pilot.py selftest PASS"); print(t)
if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]: selftest()
    else:
        t = read({"HAND": np.load(OLD / "HAND_s0.npz"), "S2": np.load(OLD / "S2_s0.npz")} | {n: np.load(HERE / f"eval/{n}.npz") for n in ("S2vo", "PAIRvo")})[2]; (HERE / "read_pilot.txt").write_text(t + "\n"); print(t)
