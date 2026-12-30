"""CPU. analyze.py <draw>: tables, provisional reading of the lines, costs. Reads run<draw>/ and the clocks only."""
import json, sys, csv; import numpy as np; from pathlib import Path
AQ = Path("/Users/pjmalandrino/llvq-sub1bit-runs/autoquant"); DR = sys.argv[1] if len(sys.argv) > 1 else "0"; OUT = AQ / f"d/run{DR}"; D = AQ / "d"
dec = json.loads((OUT / "DECISIONS.json").read_text()); AL = dec["alloc"] | json.loads((OUT / "HAND.json").read_text()); z = np.load(OUT / "pilot_text.npz"); K = {k: i for i, k in enumerate(z["keys"])}; R = z["R"]
a = np.load(OUT / "pilot_arc.npz"); AK = {k: i for i, k in enumerate(a["keys"])}; akl = (np.exp(a["z0"]) * (a["z0"] - a["z"])).sum(-1); acc = (a["z"].argmax(-1) == a["ans"]).mean(-1); acc0 = (a["z0"].argmax(-1) == a["ans"]).mean()
r = lambda n: R[K[AL[n]["key"]]]; NP = 596049920; BI = np.random.default_rng(7).integers(0, R.shape[1], (10000, R.shape[1])); CC = ("free", "prod"); BB = ("low", "mid", "high")
def rel(x, y):
    """(D_x - D_y) / D_y and its 95 % interval, paired bootstrap of the windows; x, y: KL by window"""
    b = x[BI].mean(1) / y[BI].mean(1) - 1; return float(x.mean() / y.mean() - 1), float(np.quantile(b, .025)), float(np.quantile(b, .975))
def verdict(t): return "lower" if t[2] < 0 else "non-inferior" if t[2] < .03 else "degraded" if t[1] > .03 else "undetermined"
kl = lambda n: r(n)[:, 0]; fmt = lambda t: f"{100*t[0]:+.1f} [{100*t[1]:+.1f}, {100*t[2]:+.1f}]"
def rnd(p): return np.mean([kl(f"{p}/random{j}") for j in range(8)], 0)
# ---- costs. selection = pricing with its own preparation + solving; the solve stage times S1, S2 and S3 together, so a third each
L = json.loads((D / f"ledger{DR}.json").read_text()); H = json.loads((D / f"clock_hess{DR}.json").read_text()); E = json.loads((D / f"clock_enc{DR}.json").read_text()); s = lambda k: L[k]["seconds"]; pk = lambda *k: max(L[q]["peak_GB"] for q in k)
hs = H["hessians"]; sv = float(np.mean([s(k) for k in L if k.startswith("solve_")])) / 3
ENC = {"r": E["tetra"] + E["int4_round"], "g": E["tetra"] + E["int4_gptq"]}; S1 = {"r": s("S1_singles_T_and_round"), "g": s("S1_singles_T_and_round") / 2 + s("S1_singles_gptq")}
hy = {(h, u): float(np.mean([s(f"hybrid_{c}_{u}_{h}") for c in CC])) for h in ("law", "measured") for u in "AB"}; PG = pk("S3_fit", "S3_pass")
def cost(arm, w):
    """selection seconds, one-more-budget seconds, peak GPU GB"""
    if arm == "S1": return S1[w] + sv, sv, pk("S1_singles_T_and_round", "S1_singles_gptq")
    if arm == "S2": return s("S2_gradient") + sv, sv, pk("S2_gradient")
    s3 = s("S3_fit") + s("S3_pass")
    if arm == "S3": return s3 + sv, sv, PG
    if arm.startswith("S5"): h, u = ("measured", arm[-1]) if arm.startswith("S5m") else ("law", arm[-1]); return s3 + sv + hy[h, u], sv + hy[h, u], max(PG, pk(*[f"hybrid_{c}_{u}_{h}" for c in CC]))
    return 0., 0., 0.
rows = []; HD = "| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
def row(n, base):
    x = r(n); k = AL[n]["key"]; w = AL[n]["writer"]; t = rel(x[:, 0], kl(base)) if base else (0, 0, 0); q = (akl[AK[k]].mean(), 100 * acc[AK[k]]) if k in AK else (np.nan, np.nan); c = cost(n.split("/")[-1], w) if base else (0, 0, 0)
    rows.append(dict(name=n, bytes=AL[n]["bytes"], bparam=round(8 * AL[n]["bytes"] / NP, 4), upgraded=sum(AL[n]["x"]), kl=x[:, 0].mean(), top1=100 * x[:, 1].mean(), ppl=float(np.exp(x[:, 2].mean())), arc_kl=q[0], arc_acc=q[1], calibration_s=hs, encoding_s=ENC[w], selection_s=c[0], peak_gpu_GB=c[2], rel=t[0], lo=t[1], hi=t[2]))
    return f"| {n} | {AL[n]['bytes']:,} | {sum(AL[n]['x'])} | {x[:,0].mean():.4f} | {100*x[:,1].mean():.2f} | {np.exp(x[:,2].mean()):.2f} | {q[0]:.4f} | {q[1]:.1f} | {hs:.0f} / {ENC[w]:.0f} / {c[0]:.0f} | {c[2]:.1f} | {fmt(t) if base else ''} | {verdict(t) if base and n != base else ''} |"
print(f"original: perplexity {np.exp(z['orig'][:,2].mean()):.2f}, ARC accuracy {100*acc0:.1f}\n"); print(HD); [print(row(n, None)) for n in ("ref/allT", "ref/all4", "ref/all4g")]
for cat in CC:
    for bn in BB:
        for w in "rg":
            p = f"{cat}/{bn}/{w}"; print(f"\n**{cat}, {bn}, writer {w}**\n\n{HD}"); [print(row(n, p + "/S1")) for n in [p + "/" + q for q in ("S1", "S2", "S3")] + [n for n in AL if n.startswith(p + "/S5")] + ([f"hand/mid/{w}"] if bn == "mid" else [])]
            for j in range(8): row(f"{p}/random{j}", p + "/S1")
            rr = [kl(f"{p}/random{j}").mean() for j in range(8)]; ra = [akl[AK[AL[f"{p}/random{j}"]["key"]]].mean() for j in range(4)]
            print(f"| 8 random, mean | {AL[p+'/random0']['bytes']:,} (first) | | {np.mean(rr):.4f} (min {min(rr):.4f}, max {max(rr):.4f}) | {np.mean([100*r(f'{p}/random{j}')[:,1].mean() for j in range(8)]):.2f} | {np.exp(np.mean([r(f'{p}/random{j}')[:,2].mean() for j in range(8)])):.2f} | {np.mean(ra):.4f} (4 sets) | | {hs:.0f} / {ENC[w]:.0f} / 0 | | {fmt(rel(rnd(p), kl(p+'/S1')))} | {verdict(rel(rnd(p), kl(p+'/S1')))} |")
ARMS = ("S1", "S2", "S3", "S5A", "S5B", "S5mA", "S5mB"); ratio, total = {}, {}
for w in "rg":
    print(f"\n**Costs, seconds, writer {w}**\n\n| arm | calibration | encoding | selection | selection over S1 | total | total over S1 | one more budget |\n|---|---|---|---|---|---|---|---|")
    for k in ARMS if w == "r" else ARMS[:3]: c = cost(k, w); b = hs + ENC[w]; ratio[k, w] = c[0] / cost("S1", w)[0]; total[k, w] = (b + c[0]) / (b + cost("S1", w)[0]); print(f"| {k} | {hs:.0f} | {ENC[w]:.0f} | {c[0]:.0f} | {ratio[k, w]:.3f} | {b + c[0]:.0f} | {total[k, w]:.3f} | {c[1]:.1f} |")
print("\nOne more model costs the total again: no cache transfers. S2 and S3 price both int4 writers in the one pass charged here.")
print(f"encoding: Tetra {E['tetra']:.0f} s, int4 rounded {E['int4_round']:.1f} s, int4 GPTQ {E['int4_gptq']:.0f} s, 6 CPU threads; peak RSS {E['peak_rss_GB']:.1f} GB, Hessians {H['peak_rss_GB']:.1f} GB")
print("\n**Lines, provisional**\n"); P = lambda *q: print("-", *q)
def wins(t, c): return (t[2] < 0 and c <= 1.25) or (t[2] < .03 and c < .5)
a1 = {c: rel(kl(f"{c}/mid/r/S5A"), kl(f"{c}/mid/r/S1")) for c in CC}; P("A1", {c: (fmt(t), wins(t, ratio["S5A", "r"])) for c, t in a1.items()}, "cost ratio", round(ratio["S5A", "r"], 3))
for u in "AB": P(f"A1b rule {u}", {c: fmt(rel(kl(f"{c}/mid/r/S5{u}"), kl(f"{c}/mid/r/S3"))) for c in CC})
P("A2", {c: (fmt(t), verdict(t)) for c in CC for t in [rel(kl(f"{c}/mid/r/S5A"), kl(f"{c}/mid/r/S5mA"))]}); P("A3", round(total["S5A", "r"], 3)); P("A3b", round(ratio["S5A", "r"], 3))
for w in "rg":
    oth = lambda c, b: [q for q in ("S2", "S3", "S5A", "S5B", "S5mA", "S5mB") if f"{c}/{b}/{w}/{q}" in AL]
    P(f"A4 writer {w}", {f"{c}/{b}": [(q, fmt(t), verdict(t)) for q in oth(c, b) for t in [rel(kl(f"{c}/{b}/{w}/S1"), kl(f"{c}/{b}/{w}/{q}"))]] for c in CC for b in BB}); P(f"A4b writer {w}, cost {ratio['S3', w]:.3f}", {f"{c}/{b}": (fmt(t), verdict(t), wins(t, ratio["S3", w])) for c in CC for b in BB for t in [rel(kl(f"{c}/{b}/{w}/S3"), kl(f"{c}/{b}/{w}/S1"))]})
    P(f"A5 writer {w}", {f"{c}/{b}": fmt(rel(kl(f"{c}/{b}/{w}/S1"), rnd(f"{c}/{b}/{w}"))) for c in CC for b in BB}); P(f"A7, A8 writer {w}", {c: (fmt(t), verdict(t)) for c in CC for t in [rel(kl(f"{c}/mid/{w}/S1"), kl(f"hand/mid/{w}"))]})
    P(f"SECONDARY, against the transposed recipe, writer {w}", {f"{c} {q}": (fmt(t), verdict(t)) for c in CC for q in oth(c, "mid") for t in [rel(kl(f"{c}/mid/{w}/{q}"), kl(f"hand/mid/{w}"))]}); P(f"A9 writer {w}", fmt(rel(kl(f"free/low/{w}/S2"), kl(f"free/low/{w}/S1"))))
P("R1", {k[6:]: v for k, v in dec["log"].items() if k.startswith("flags") and "/mid/r/" in k}); P("W1", fmt(rel(kl("hand/mid/g"), kl("hand/mid/r"))), "all int4", fmt(rel(kl("ref/all4g"), kl("ref/all4")))); P("hybrids", {k: {q: v[q] for q in ("flagged", "evaluated", "changed", "check_gain", "check_se", "accepted")} for k, v in dec["log"].items() if not k.startswith("flags")})
with open(OUT / "table.csv", "w") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
