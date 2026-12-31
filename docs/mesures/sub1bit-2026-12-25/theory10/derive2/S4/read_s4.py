"""Reader of swap4.py (old.npz, new.npz, step.npz). usage: read_s4.py all | synth | power
Panel value = signed sum over the 4 pairs, mean over 4 nodes and the windows. R1(p, x) = 1 - sum (x - p)^2 / sum x^2, no fitted scale. Brackets: 4,000 draws of panels AND windows together, 2.5 and 97.5 %. Every difference is paired inside a draw. The lines are in LINES.md; the new 18 (no group 1) decide."""
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from read_p import *
S4 = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S4"); C7 = ["E", "RR", "PR", "RP", "PP", "SS", "MM"]; V6 = C7[1:]
DIF = ("LU  loss, tangent predicted: R1(RR) - R1(PR)", "LD  loss, adjoint predicted: R1(RR) - R1(RP)", "D1  LU - LD", "D2  loss, both predicted: R1(RR) - R1(PP)", "D3  compensation: R1(PP) - max(R1(PR), R1(RP))", "D4a loss, source of the map: R1(PP) - R1(SS)", "D4b loss, node state and q - p: R1(SS) - R1(MM)", "D4  loss after the transports: R1(PP) - R1(MM)")
def diffs7(r): RR, PR, RP, PP, SS, MM = r; return [RR - PR, RR - RP, RP - PR, RR - PP, PP - max(PR, RP), PP - SS, SS - MM, PP - MM]
def table(T, ids, lab, pi, quiet=False):
    """T panels x windows x 7. returns the vector of statistics with its brackets"""
    W = T.shape[1]
    def f(p, w, k):
        m = T[p][:, w].mean(1); x = m[:, 0]; r = [R1(m[:, i], x) for i in range(1, 7)]; s = m[:, 1]; eu, ed = m[:, 2] - s, m[:, 3] - s
        return r + [slope(m[:, i], x) for i in range(1, 7)] + [sign(m[:, i], x) for i in range(1, 7)] + diffs7(r) + [R1(m[:, i], s) for i in range(2, 7)] + [cosu(eu, ed), R1(eu + ed, m[:, 4] - s)]
    with np.errstate(all="ignore"): p, lo, hi = boot(f, pi, W)
    if not quiet:
        print(f"\n{lab} ({len(pi)} panels, {W} windows) against real DIRECT, rms {1e3 * np.sqrt((T[pi].mean(1)[:, 0] ** 2).mean()):.2f}e-3 nat"); print("        R1                    slope of real on it     same sign           | R1 against RR (transport error alone)")
        for i, n in enumerate(V6): print(f"  {n}  {p[i]:6.2f} [{lo[i]:6.2f},{hi[i]:5.2f}]  {p[6 + i]:6.2f} [{lo[6 + i]:6.2f},{hi[6 + i]:5.2f}]  {p[12 + i] * len(pi):3.0f} of {len(pi)} [{lo[12 + i]:.2f},{hi[12 + i]:.2f}]" + (f"  | {p[25 + i]:6.2f} [{lo[25 + i]:6.2f},{hi[25 + i]:5.2f}]" if i else ""))
        for i, n in enumerate(DIF): show(n, p[18 + i], lo[18 + i], hi[18 + i], 0.)
        show("    cosine of the two transport errors, PR - RR and RP - RR", p[31], lo[31], hi[31]); show("    R1 of their sum on PP - RR (1 = no interaction)", p[32], lo[32], hi[32])
    return p, lo, hi
def verdicts(new, old):
    """new, old: (p, lo, hi) of the 18 new and of the 7 old panels"""
    p, lo, hi = new; V = {}; sep = lambda i: 1 if lo[i] > 0 else -1 if hi[i] < 0 else 0; o = old[0][20] if old else np.nan
    V["B0"] = "HOLDS" if p[0] >= .8 else "KILLED: the operator in place does not carry DIRECT on new quadruplets, D1 to D4 lose their base" if p[0] < .5 else "PARTIAL"
    d = sep(20); V["D1"] = "UPSTREAM TANGENT loses more" if d > 0 else "KILLED: DOWNSTREAM ADJOINT loses more" if d < 0 else "NOT SEPARATED"
    if d and old: V["D1"] += ", same direction on the 7 old panels" if o * d > 0 else ", OPPOSITE direction on the 7 old panels"
    n = lambda i: {1: "HOLDS", 0: "NOT SEPARATED", -1: "KILLED"}[sep(i)] if p[i] > 0 else "KILLED"
    V["D2"] = n(21); V["D3"] = "HOLDS: the two transport errors compensate" if sep(22) > 0 else "KILLED" if p[22] <= 0 else "NOT SEPARATED"; V["D4"] = n(25)
    return V
def signedT(z): return np.einsum("p,anpwc->awc", z["sign"], z["Y"]) / z["Y"].shape[1]
def read(old, new, step=None, real=None, mp=None, quads=None):
    ids_o, ids_n = [str(x) for x in old["ids"]], [str(x) for x in new["ids"]]; To, Tn = signedT(old), signedT(new); first = np.array([q["first"] for q in quads]); assert ids_n == [q["id"] for q in quads]
    print("panel means, 1e-3 nat:  E (SE)  RR  PR  RP  PP  SS  MM")
    for ids_, T in ((ids_o, To), (ids_n, Tn)):
        for i, n in enumerate(ids_): print(f"  {n} {1e3 * T[i, :, 0].mean():7.2f} ({1e3 * T[i, :, 0].std(ddof=1) / T.shape[1] ** .5:.2f}) |" + "".join(f"{1e3 * T[i, :, c].mean():8.2f}" for c in range(1, 7)))
    PR_ = np.where(first > 1)[0]; ro = table(To, ids_o, "DIAGNOSIS: old small-context panels without q07s", np.arange(len(ids_o))); rn = table(Tn, ids_n, "CONFIRMATION, PRIMARY: new quadruplets without group 1", PR_); table(Tn, ids_n, "APART: new quadruplets with group 1", np.where(first == 1)[0]); table(Tn, ids_n, "beside: all new quadruplets", np.arange(len(ids_n)))
    void = []
    if real is not None:
        for nm, z, c in (("E against P/real.npz", real, 0), ("MM against P/map.npz", mp, 6)):
            assert [str(x) for x in z["ids"]] == ids_n; D = (z["O"][..., 1] - z["O"][..., 2]).mean((1, 3)); a, b = Tn[PR_][..., c].mean(1), D[PR_].mean(1); r = R1(a, b); print(f"cross-check, same panels and windows, {nm} (stencil h = .2): R1 {r:.3f}, slope {slope(a, b):.3f}, largest panel gap {1e3 * np.abs(a - b).max():.2f}e-3"); void += [f"{nm}: R1 {r:.2f} under .95"] if r < .95 else []
    if step is not None:
        Ts = signedT(step); W = Ts.shape[1]; print("step, eta .05 against .1, first", W, "windows, 1e-3 nat"); src = {n: To[i] for i, n in enumerate(ids_o)} | {n: Tn[i] for i, n in enumerate(ids_n)}; B = np.array([src[str(n)][:W].mean(0) for n in step["ids"]]); S = Ts.mean(1); q = np.sqrt((B[:, 0] ** 2).mean()); [print("  ", n, (1e3 * S[i]).round(2).tolist(), "against", (1e3 * B[i]).round(2).tolist()) for i, n in enumerate(step["ids"])]; mv = np.abs(S - B).max(0) / q; print("   largest move over rms E", dict(zip(C7, mv.round(3).tolist()))); void += [f"step: {', '.join(f'{n} moves by {x:.2f}' for n, x in zip(C7, mv) if x > .10)} of rms E, limit .10"] if mv.max() > .10 else []
    for lab, z, keep in (("old", old, np.arange(len(ids_o))), ("new, no group 1", new, PR_)):
        m = z["M"][keep].sum((0, 1, 2, 3)); Yb = z["Y"].mean(1)[keep].mean(2).reshape(-1, 7); print(f"vectors, {lab}: tangent |P|/|R| {np.sqrt(m[1] / m[0]):.2f}, cosine {m[2] / np.sqrt(m[0] * m[1]):.2f}; adjoint |P|/|R| {np.sqrt(m[4] / m[3]):.2f}, cosine {m[5] / np.sqrt(m[3] * m[4]):.2f} | bare pairs ({len(Yb)}), R1 on E:", {n: round(float(R1(Yb[:, i], Yb[:, 0])), 2) for i, n in enumerate(C7) if i}, "signs", {n: round(float(sign(Yb[:, i], Yb[:, 0])), 2) for i, n in enumerate(C7) if i})
    V = verdicts(rn, ro); V["VOID"] = void or "no"; print("VERDICTS", V); return V
def fake(g, n, W, amp, eu, ed, inter, late, op=.92, wn=.6):
    """panels x windows x 7: E of the given panel sizes; RR = E / 1.3 plus an operator error; PR, RP, PP by planted transport errors (rms over rms E); late = error added at SS and MM"""
    q = np.sqrt((amp ** 2).mean()); z = lambda s: s * q * g.standard_normal(n); RR = amp / 1.1 + z(.2); u = z(eu); d = -u * ed / max(eu, 1e-9) + z(.05) if inter == "comp" else z(ed); s = np.stack([amp, RR, RR + u, RR + d, RR + u + d, RR + u + d + z(late / 2 ** .5)], 1); s = np.concatenate([s, (s[:, 5] + z(late / 2 ** .5))[:, None]], 1)
    return s[:, None] * (1 + wn * g.standard_normal((n, W, 1))) + .15 * q * g.standard_normal((n, W, 7))
def pack(T, ids_):
    """a T as the arrays of swap4.py"""
    sg = np.array([1., -1., -1., 1.]); Y = np.einsum("p,awc->apwc", sg / 4, T)[:, None].repeat(4, 1); return dict(ids=ids_, sign=sg, Y=Y, M=np.ones((len(ids_), 4, 4, T.shape[1], 6)))
CASES = {"upstream loses": ((.8, .1, "", .05), dict(D1="UPSTREAM", D2="HOLDS", D3="KILLED")), "downstream loses": ((.1, .8, "", .05), dict(D1="KILLED", D2="HOLDS", D3="KILLED")), "both lose and compensate": ((.7, .7, "comp", .05), dict(D3="HOLDS")), "transports are good, the state loses": ((.05, .05, "", 1.), dict(B0="HOLDS", D4="HOLDS")), "both lose alike, no compensation": ((.6, .6, "", .05), dict(D2="HOLDS", D3="KILLED"))}
def synth():
    g = np.random.default_rng(5); quads = json.loads((PD / "quads.json").read_text())["quads"]; ok = True; old = ["q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]
    for case, (a, want) in CASES.items():
        amp = lambda n: g.choice([-1, 1], n) * g.uniform(3e-3, 8e-3, n); print("\n#### SYNTHETIC:", case); V = read(pack(fake(g, 7, 16, amp(7), *a), old), pack(fake(g, 24, 16, amp(24), *a), [q["id"] for q in quads]), quads=quads); r = all(V[k].startswith(v) for k, v in want.items()); ok &= r; print("#### planted", want, "->", "RIGHT" if r else "WRONG")
    T = fake(g, 24, 16, g.normal(0, 5e-3, 24), .8, .1, "", .05); b = pack(T, [q["id"] for q in quads]); st = dict(b, ids=["n00", "n08"], Y=b["Y"][[0, 8]][:, :, :, :8] * 1.3, M=b["M"][[0, 8]][:, :, :, :8]); O = np.zeros((24, 4, 16, 1, 3)); O[..., 1] = T[:, None, :, 0, None]; O2 = O.copy(); O2[..., 1] = -T[:, None, :, 6, None]; V = read(pack(T[:7], old), b, st, dict(ids=b["ids"], O=O), dict(ids=b["ids"], O=O2), quads); r = len(V["VOID"]) == 2; ok &= r; print("#### planted: MM of the wrong sign in map.npz, step moved by 30 % ->", "RIGHT" if r else "WRONG", V["VOID"]); print("\nALL PLANTED VERDICTS", "RIGHT" if ok else "WRONG"); return ok
def power(nrep=60):
    """chance that a planted state of the world is separated on the 18 new panels, their real DIRECT sizes and window noise taken from P/real.npz (already read). 400 draws a bracket"""
    global NDR; import read_p; read_p.NDR = 400; z = np.load(PD / "real.npz"); quads = json.loads((PD / "quads.json").read_text())["quads"]; k = np.array([q["first"] > 1 for q in quads]); D = (z["O"][..., 1] - z["O"][..., 2]).mean((1, 3))[k]; g = np.random.default_rng(9); q = np.sqrt((D.mean(1) ** 2).mean()); print("18 panels, real sizes. errors as rms over rms E: tangent, adjoint | share of draws of the world where D1 is separated to the planted side, separated to the wrong side, D2 separated, D3 separated")
    for eu, ed, how in ((.8, .1, ""), (.8, .4, ""), (.6, .3, ""), (.4, .1, ""), (.5, .5, ""), (.6, .6, "comp"), (.8, .4, "comp")):
        n = np.zeros(4)
        for _ in range(nrep):
            z_ = lambda s: s * q * g.standard_normal(18); u = z_(eu); d = -u * ed / eu + z_(.05) if how else z_(ed); RR = D.mean(1) / 1.1 + z_(.2); e = [RR, RR + u, RR + d, RR + u + d]; sh = (D - D.mean(1, keepdims=True)); T = np.stack([D] + [m[:, None] + sh * .9 + .15 * q * g.standard_normal(D.shape) for m in e + [e[3], e[3]]], -1); p, lo, hi = table(T, None, "", np.arange(18), True); n += [lo[20] > 0, hi[20] < 0, lo[21] > 0, lo[22] > 0]
        print(f"  {eu:.1f} {ed:.1f} {'opposite signs' if how else 'independent   '} | {n[0] / nrep:.2f} {n[1] / nrep:.2f} {n[2] / nrep:.2f} {n[3] / nrep:.2f}", flush=True)
def ld4(f): return dict(np.load(S4 / f)) if (S4 / f).exists() else None
if __name__ == "__main__":
    md = sys.argv[1]
    if md == "synth": sys.exit(0 if synth() else 1)
    if md == "power": power(); sys.exit()
    seal = {p[1]: p[0] for p in (l.split() for l in (S4 / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in ("LINES.md", "swap4.py", "read_s4.py", "run_s4.sh"): assert seal.get(f) == sha(S4 / f), f"{f} is not the sealed file"
    read(ld4("old.npz"), ld4("new.npz"), ld4("step.npz"), np.load(PD / "real.npz"), np.load(PD / "map.npz"), json.loads((PD / "quads.json").read_text())["quads"])
