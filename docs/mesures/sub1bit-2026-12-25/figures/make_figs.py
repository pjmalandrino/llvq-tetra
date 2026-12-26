"""Figures of the 2026-12-25 campaign. Static PNG, light surface. Rerun to refresh the curve as trained points land."""
import csv, glob, math, os, re, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.expanduser("~/llvq-sub1bit-runs"); OUT = f"{R}/figures"
BLUE, ORANGE, AQUA, INK, SUB, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight"})
def base(title, sub, w=7.6, h=4.6):
    f, a = plt.subplots(figsize=(w, h)); a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    f.suptitle(title, x=0.02, y=1.02, ha="left", fontsize=14, color=INK, fontweight="bold")
    a.set_title(sub, loc="left", fontsize=10, color=SUB, pad=10); return f, a
def rows(p): return list(csv.DictReader(open(p)))

# 1. the floor
D = {}
for r in rows(f"{R}/ideas2/floor/b1.0/map.csv"):
    if r["kind"] == "coded": D[(int(r["block"]), r["candidate"])] = float(r["kl"])
lat = [("tetrak3", 0.958), ("tetrak7", 1.458), ("tetra", 2.0)]
sca = [("s1", 1.0), ("s1.6", 1.6), ("s2", 2.0), ("s2.33", 2.33), ("s2.67", 2.67), ("s3", 3.0), ("s4", 4.0)]
blocks = [b for b in sorted({b for b, _ in D}) if all((b, c) in D for c, _ in lat + sca)]      # blocks with every arm
f, a = base("Le creux : la précision optimale par nombre gardé",
            "Budget fixe de 1 bit par poids, MLP de 4 blocs du 0.6B, sans entraînement. Perte rapportée à Tetra 2 bits (= 1).")
for fam, col, name in ((sca, BLUE, "quantification ordinaire"), (lat, ORANGE, "mots du réseau de Leech")):
    xs = [x for _, x in fam]; R_ = [[D[(b, c)] / D[(b, "tetra")] for b in blocks] for c, _ in fam]
    a.fill_between(xs, [min(v) for v in R_], [max(v) for v in R_], color=col, alpha=0.15, lw=0)
    a.plot(xs, [st.median(v) for v in R_], color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5)
    i = len(xs) - 1 if fam is sca else 1
    a.annotate(name, (xs[i], st.median(R_[i])), xytext=(-8, 10) if fam is sca else (-4, -20), textcoords="offset points",
               ha="right" if fam is sca else "left", color=INK, fontsize=10)
a.axhline(1, color="#999999", lw=1, ls=(0, (3, 3)))
a.annotate("tout garder,\n1 bit par nombre", (1.0, 1.72), xytext=(1.05, 1.95), color=SUB, fontsize=9)
a.annotate("garder 2 fois moins,\n4 bits par nombre", (4.0, 1.55), xytext=(3.2, 1.25), color=SUB, fontsize=9)
a.set_xlabel("bits par nombre gardé (moins de nombres gardés vers la droite)"); a.set_ylabel("perte relative (médiane, étendue sur 4 blocs)")
a.set_xticks([1, 1.5, 2, 2.5, 3, 4]); a.set_xticklabels(["1", "1,5", "2", "2,5", "3", "4"]); a.set_ylim(0.85, 2.2)
f.savefig(f"{OUT}/1-creux.png"); plt.close(f)

# 2. quality against size: prediction and measured points
FP = 11.817640
S = {0.5: 2.921, 0.75: 2.030, 1.0: 1.479, 1.5: 0.860, 2.0: 0.541}
W = lambda s: 0.670 * s ** 0.597; L = lambda s: 0.385 + 0.3125 * s; P = lambda s: 0.566 * s
xs = sorted(S); ppl = lambda e: FP * math.exp(e)
meas = {}
for p in glob.glob(f"{R}/CR_b*_s0_g512.log"):
    m = re.findall(r"perplexity [\d.]+ -> ([\d.]+) on 20 windows", open(p).read())
    if m: meas[float(re.search(r"CR_b([\d.]+)_s0", p).group(1))] = float(m[-1])
f, a = base("Courbe qualité contre taille du 0.6B : prédite puis mesurée",
            "Perplexité WikiText-2 en validation (original 11,82), petit budget d'entraînement. Prédiction figée avant les mesures.")
lo = [ppl(min(W(S[x]), L(S[x])) - 0.05) for x in xs]; hi = [ppl(max(W(S[x]), L(S[x])) + 0.05) for x in xs]
a.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, lw=0)
a.plot(xs, [ppl((W(S[x]) + L(S[x])) / 2) for x in xs], color=BLUE, lw=2)
a.plot(xs, [ppl(P(S[x])) for x in xs], color=SUB, lw=1.5, ls=(0, (4, 3)))
a.annotate("prédiction (fourchette)", (0.75, ppl(W(S[0.75]))), xytext=(10, 14), textcoords="offset points", color=INK, fontsize=10)
a.annotate("loi rivale, proportionnelle", (0.5, ppl(P(S[0.5]))), xytext=(10, -2), textcoords="offset points", color=SUB, fontsize=9)
if meas:
    mx = sorted(meas); a.plot(mx, [meas[x] for x in mx], color=ORANGE, lw=0, marker="o", ms=9, mec="white", mew=2, zorder=5)
    for x in mx: a.annotate(f"{meas[x]:.1f}".replace(".", ","), (x, meas[x]), xytext=(9, 6), textcoords="offset points", color=INK, fontsize=10, fontweight="bold")
    a.annotate("mesuré", (mx[0], meas[mx[0]]), xytext=(9, -14), textcoords="offset points", color=INK, fontsize=10)
a.axhline(FP, color="#999999", lw=1, ls=(0, (3, 3))); a.annotate("modèle d'origine", (2.0, FP), xytext=(0, 5), textcoords="offset points", ha="right", color=SUB, fontsize=9)
a.set_xlabel("bits par poids (matrices des blocs)"); a.set_ylabel("perplexité (plus bas = mieux)"); a.set_xticks(xs); a.set_xticklabels(["0,5", "0,75", "1", "1,5", "2"]); a.set_ylim(8, 66)
f.savefig(f"{OUT}/2-courbe.png"); plt.close(f)

# 3. one curve for every block
maps = {0.5: "crible/q06-bpw0.5", 0.75: "crible/q06-bpw0.75", 1.0: "carto/Qwen3-0.6B-Base@da87bfb6", 1.5: "crible/q06-bpw1.5", 2.0: "crible/q06-bpw2.0"}
K = {}
for r_, d in maps.items():
    for x in rows(f"{R}/{d}/map.csv"):
        if x["kind"] == "coded" and x["group"] == "mlp" and x["candidate"] == "neurons": K[(r_, int(x["block"]))] = (float(x["kl"]), float(x["bpw"]))
f, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True)
f.suptitle("Tous les blocs suivent la même courbe, à une constante près", x=0.02, y=1.03, ha="left", fontsize=14, color=INK, fontweight="bold")
for a in (a1, a2): a.grid(True, which="both", color=GRID, lw=0.8); a.set_axisbelow(True); a.set_xscale("log"); a.set_yscale("log")
rs = sorted(maps); med = []
for b in range(3, 28):
    y = [K[(r_, b)][0] for r_ in rs]; x = [K[(r_, b)][1] for r_ in rs]; g = math.exp(sum(map(math.log, y)) / len(y))
    a1.plot(x, y, color=BLUE, lw=1, alpha=0.45); a2.plot(x, [v / g for v in y], color=BLUE, lw=1, alpha=0.45); med.append([v / g for v in y])
a2.plot([K[(r_, 9)][1] for r_ in rs], [st.median(c) for c in zip(*med)], color=INK, lw=2.2)
a1.set_title("Perte brute de chaque bloc (blocs 3 à 27, MLP en neurones)", loc="left", fontsize=10, color=SUB)
a2.set_title("La même, divisée par la constante du bloc", loc="left", fontsize=10, color=SUB)
a1.set_ylabel("perte mesurée par la carte, sans entraînement"); a2.set_ylabel("perte normalisée")
for a in (a1, a2):
    a.set_xlabel("bits par poids"); a.set_xticks([0.5, 0.75, 1, 1.5, 2]); a.set_xticklabels(["0,5", "0,75", "1", "1,5", "2"]); a.minorticks_off()
f.savefig(f"{OUT}/3-courbe-universelle.png"); plt.close(f)

# 4. channels against products, block by block
C = []
for l in open(f"{R}/ideas2/container/final.txt"):
    m = re.match(r"\s*(\d+) product ([\d.]+)\*?\s+heads ([\d.]+)\*?\s+channels ([\d.]+)", l)
    if m: C.append((int(m[1]), float(m[2]), float(m[4])))
    if len(C) == 28: break
f, a = base("Attention : garder des canaux entiers plutôt qu'un produit de matrices",
            "Perte de l'attention bloc par bloc sur le 0.6B, à bits égaux, sans entraînement.", w=9.2, h=4.4)
bx = [c[0] for c in C]
a.plot(bx, [c[1] for c in C], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
a.plot(bx, [c[2] for c in C], color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
a.annotate("produits (actuel)", (27, C[27][1]), xytext=(10, 4), textcoords="offset points", color=INK, fontsize=10, va="center")
a.annotate("canaux de valeur", (27, C[27][2]), xytext=(10, -4), textcoords="offset points", color=INK, fontsize=10, va="center")
a.set_xlim(-1, 32.5)
a.annotate("bloc 0 : l'exception", (0, C[0][2]), xytext=(12, 0), textcoords="offset points", color=SUB, fontsize=9, va="center")
a.set_yscale("log"); a.set_xlabel("bloc"); a.set_ylabel("perte (échelle logarithmique)"); a.set_xticks(range(0, 28, 3)); a.minorticks_off()
f.savefig(f"{OUT}/4-canaux.png"); plt.close(f)

# 5. off the calibration text
corp = [("WikiText", 2.38, 1.93), ("texte web (C4)", 6.66, 4.66), ("maths (GSM8K)", 13.1, 7.62), ("questions (ARC)", 16.1, 7.88),
        ("documentation", 18.0, 9.89), ("français", 37.0, 21.6), ("Rust", 328, 117), ("Python", 302, 134)]
f, a = base("Hors du texte de calibration, le modèle casse", "Perplexité du modèle compressé divisée par celle de l'original (1 = aucune perte), 20 fenêtres par texte.", w=8.2, h=4.6)
y = list(range(len(corp)))[::-1]
for (n, o, w_), yy in zip(corp, y):
    a.plot([w_, o], [yy, yy], color="#cccccc", lw=2, zorder=1)
    a.scatter([o], [yy], color=BLUE, s=70, zorder=3, edgecolor="white", linewidth=1.5); a.scatter([w_], [yy], color=ORANGE, s=70, zorder=3, edgecolor="white", linewidth=1.5)
    a.annotate(f"{w_:g}".replace(".", ","), (w_, yy), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)
a.annotate("ancien format", (corp[0][1], y[0]), xytext=(10, 9), textcoords="offset points", color=INK, fontsize=10)
a.annotate("nouveau", (corp[0][2], y[0]), xytext=(-4, 11), textcoords="offset points", ha="center", color=INK, fontsize=10)
a.set_yticks(y); a.set_yticklabels([c[0] for c in corp], color=INK); a.set_xscale("log"); a.set_xticks([1, 3, 10, 30, 100, 300]); a.set_xticklabels(["1", "3", "10", "30", "100", "300"])
a.minorticks_off(); a.set_xlim(1, 500); a.set_ylim(-0.6, len(corp) - 0.2); a.set_xlabel("fois la perplexité d'origine (échelle logarithmique)"); a.grid(True, axis="y", lw=0)
f.savefig(f"{OUT}/5-hors-domaine.png"); plt.close(f)
print("measured points:", meas)
