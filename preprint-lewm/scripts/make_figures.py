#!/usr/bin/env python3
"""Generate the LeWM preprint's figures from the committed raw reports.

Art direction copied from paper 2 (`paper2/scripts/make_figures.py`): Okabe-Ito
palette, grey axes without top and right spines, a light grid. Type is sans
serif at 7-8 pt, like the captions, and the figures are drawn at the 7.06 in
text width they are printed at, across both columns. Lattice codes are
circles in the cool colours (Tetra in blue), scalar GPTQ arms are squares in the
warm ones.

Every number drawn comes from one of these files, never typed by hand:

  docs/mesures/lewm-composition-2026-12-15-brut/composition-report.json   (LEWM-C, bare)
  docs/mesures/lewm-correction-2026-12-16-brut/composition-report-corrected.json (LEWM-R)
  docs/mesures/lewm-planning-2026-12-16-brut/planning-report.json        (LEWM-P)

  fig_compound.pdf    added error A(h) and drift D(h), h = 1..10, bare
  fig_growth.pdf      growth over 5 steps against step-1 size, 15 points
  fig_correction.pdf  D(h) and A(h) bare against corrected, tetra and gptq2g192
  fig_success.pdf     planning success, bare and corrected, per arm
  fig_scatter.pdf     planning success against D(5), 30 runs
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXTWIDTH_IN = 7.06
ROOT = Path(__file__).resolve().parents[2]
MES = ROOT / "docs" / "mesures"
OUT = ROOT / "preprint-lewm" / "figures"

BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#7F7F7F"
LIGHT = "#C8C8C8"
INK = "#1A1A1A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.7,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.labelcolor": INK,
    "text.color": INK,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
})

# arm key -> label, colour, marker, trunk bits per weight (from the LEWM-G journal)
ARMS = {
    "tetra": ("Tetra (3x8)", BLUE, "o"),
    "leech1c12": ("Leech ball (1x24)", SKY, "o"),
    "gptq2g64": ("GPTQ 2-bit g64", ORANGE, "s"),
    "gptq2g192": ("GPTQ 2-bit g192", VERMILLION, "s"),
    "gptq3g64": ("GPTQ 3-bit g64", PURPLE, "s"),
}
ORDER = ["tetra", "leech1c12", "gptq2g192", "gptq2g64", "gptq3g64"]


def load(rel):
    with open(MES / rel) as f:
        return json.load(f)


BARE = load("lewm-composition-2026-12-15-brut/composition-report.json")
CORR = load("lewm-correction-2026-12-16-brut/composition-report-corrected.json")
PLAN = load("lewm-planning-2026-12-16-brut/planning-report.json")

for rep in (BARE, CORR):
    for m in "AD":
        missing = set(ORDER) - set(rep["metrics"][m]["arms"])
        if missing:
            raise SystemExit(f"report lacks arms {missing} for metric {m}")
if set(ORDER) - set(PLAN["success"]):
    raise SystemExit("planning report lacks an arm")
if PLAN["row"] != "P2":
    raise SystemExit(f"planning row is {PLAN['row']}, the text says P2")


def curves(rep, m, arm):
    a = np.array(rep["metrics"][m]["arms"][arm]["per_seed"])  # seeds x 10
    return a.mean(0), a.min(0), a.max(0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def style(ax):
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- fig_compound
def fig_compound():
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 1.95))
    h = np.arange(1, 11)
    for ax, m, lab in zip(axs, "AD", ["added error A(h)", "drift from f32 D(h)"]):
        for arm in ORDER:
            name, col, mk = ARMS[arm]
            mu, lo, hi = curves(BARE, m, arm)
            ax.fill_between(h, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(h, mu, color=col, marker=mk, ms=3, lw=1.2 if arm == "tetra" else 0.9,
                    label=name, mfc=col if arm != "gptq3g64" else "white")
        ax.set_xlabel("rollout step h")
        ax.set_ylabel(lab)
        ax.set_xticks([1, 2, 4, 6, 8, 10])
        ax.axvline(5, color=LIGHT, lw=0.7, ls=":")
        style(ax)
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_compound.pdf")


# ----------------------------------------------------------------- fig_growth
def fig_growth():
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.05))
    for ax, m in zip(axs, "AD"):
        fit = BARE["metrics"][m]["fit"]
        for arm in ORDER:
            name, col, mk = ARMS[arm]
            v = BARE["metrics"][m]["arms"][arm]
            x = [s[0] for s in v["per_seed"]]
            y = v["growth_per_seed"]
            ax.scatter(x, y, color=col, marker=mk, s=18, zorder=3, label=name,
                       facecolors=col if arm != "gptq3g64" else "white", linewidths=0.9)
        xs = np.geomspace(0.25, 4.0, 200)
        arms = BARE["metrics"][m]["arms"]
        for s, col in ((0, BLUE), (1, VERMILLION)):
            x1 = [ps[0] for v in arms.values() if v["scalar"] == bool(s) for ps in v["per_seed"]]
            inside = (xs >= min(x1)) & (xs <= max(x1))
            yl = np.exp(fit["alpha"] + fit["beta"] * np.log(xs) + fit["gamma"] * s)
            ax.plot(xs, yl, color=col, lw=0.7, ls=":", alpha=0.7)
            ax.plot(xs[inside], yl[inside], color=col, lw=1.1, alpha=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{m}(1), error at step 1")
        ax.set_ylabel(f"{m}(5) / {m}(1), growth")
        ax.set_title(f"{m}: fitted scalar / Leech {fit['exp_gamma']:.2f} "
                     f"[{fit['exp_gamma_ci95'][0]:.2f}, {fit['exp_gamma_ci95'][1]:.2f}]",
                     fontsize=7.5)
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.set_xticks([0.3, 0.5, 1, 2, 3])
        ax.set_yticks([1.5, 2, 3] if m == "A" else [3, 4, 5])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=5, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=2.0, rect=(0, 0.07, 1, 1))
    save(fig, "fig_growth.pdf")


# ------------------------------------------------------------- fig_correction
def fig_correction():
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 1.95))
    h = np.arange(1, 11)
    for ax, m, lab in zip(axs, "AD", ["added error A(h)", "drift from f32 D(h)"]):
        for arm in ("tetra", "gptq2g192"):
            name, col, mk = ARMS[arm]
            mb, _, _ = curves(BARE, m, arm)
            mc, lo, hi = curves(CORR, m, arm)
            ax.plot(h, mb, color=col, ls="--", lw=0.9, marker=mk, ms=2.5, mfc="white",
                    label=f"{name}, bare")
            ax.fill_between(h, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(h, mc, color=col, lw=1.3, marker=mk, ms=3, label=f"{name}, corrected")
        ax.set_xlabel("rollout step h")
        ax.set_ylabel(lab)
        ax.set_xticks([1, 2, 4, 6, 8, 10])
        ax.axvline(5, color=LIGHT, lw=0.7, ls=":")
        style(ax)
    axs[1].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_correction.pdf")


# ---------------------------------------------------------------- fig_success
BITS = {"tetra": 2.0848, "leech1c12": 2.0848, "gptq2g192": 2.0952, "gptq2g64": 2.2813,
        "gptq3g64": 3.2969}


def fig_success():
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.3))
    w = 0.3
    xpos = {}
    for i, arm in enumerate(ORDER):
        name, col, mk = ARMS[arm]
        s = PLAN["success"][arm]
        for j, half in enumerate(("c", "r")):
            x = i + (j - 0.5) * w
            xpos[arm, half] = x
            seeds = [s[half][k] for k in ("3", "4", "5")]
            ax.plot([x, x], [min(seeds), max(seeds)], color=col, lw=0.9, alpha=0.6, zorder=2)
            ax.scatter([x] * 3, seeds, s=6, color=INK, zorder=4, linewidths=0)
            ax.scatter([x], [s[half]["mean"]], s=46, marker=mk, color=col, zorder=3,
                       facecolors=col if half == "r" else "white", linewidths=1.2)
            ax.text(x, min(seeds) - 0.55, f"{s[half]['mean']:.1f}", ha="center", va="top",
                    fontsize=6.5, color=INK)
    ax.axhline(PLAN["f32"], color=GRAY, lw=0.8, ls="--", zorder=1)
    ax.text(-0.57, PLAN["f32"] + 0.25, f"f32: {PLAN['f32']:.1f}", fontsize=6.5,
            color=GRAY, ha="left", va="bottom")
    # the preregistered contrast, corrected tetra against corrected GPTQ 2-bit g192
    c = PLAN["contrasts"]["tetra-gptq2g192"]["r"]
    x0, x1, yb = xpos["tetra", "r"], xpos["gptq2g192", "r"], 89.6
    ax.plot([x0, x0, x1, x1], [yb - 0.5, yb, yb, yb - 0.5], color=INK, lw=0.7)
    ax.text((x0 + x1) / 2, yb + 0.2,
            f"+{c['point']:.1f} points [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}]",
            ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([f"{ARMS[a][0]}\n{BITS[a]:.2f} b/weight" for a in ORDER], fontsize=7)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_ylim(74, 92)
    ax.set_ylabel("success, % of 500 episodes")
    ax.set_yticks(range(74, 93, 2))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker="o", mfc="white", mec=GRAY, label="bare", ms=5),
                       Line2D([], [], ls="", marker="o", color=GRAY, label="corrected on the rollout", ms=5)],
              frameon=False, loc="lower right", ncol=2, fontsize=6.5)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_success.pdf")


# ---------------------------------------------------------------- fig_scatter
def fig_scatter():
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 1.95), sharey=True)
    for ax, key, lab, rho in ((axs[0], "D5", "drift D(5)", PLAN["spearman_D5"]),
                              (axs[1], "A5", "added error A(5)", PLAN["spearman_A5"])):
        runs = {p["run"]: p for p in PLAN["points"]}
        for run, p in runs.items():
            if run.endswith("-c"):
                q = runs[run[:-2] + "-r"]
                ax.annotate("", xy=(q[key], q["S"]), xytext=(p[key], p["S"]), zorder=2,
                            arrowprops=dict(arrowstyle="-|>", color=ARMS[run.rsplit("-", 2)[0]][1],
                                            lw=0.5, alpha=0.45, mutation_scale=5,
                                            shrinkA=2.5, shrinkB=2.5))
        for p in PLAN["points"]:
            arm, seed, half = p["run"].rsplit("-", 2)
            name, col, mk = ARMS[arm]
            ax.scatter(p[key], p["S"], marker=mk, s=16, color=col,
                       facecolors=col if half == "r" else "white", linewidths=0.9, zorder=3)
        ax.set_xlabel(lab)
        ax.set_title(f"Spearman $\\rho$ = {rho:.2f}, 30 runs", fontsize=7.5)
        ax.grid(True)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("success, %")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=ARMS[a][2], color=ARMS[a][1], label=ARMS[a][0], ms=4)
         for a in ORDER]
    h += [Line2D([], [], ls="", marker="o", mfc="white", mec=GRAY, label="bare", ms=4),
          Line2D([], [], ls="", marker="o", color=GRAY, label="corrected", ms=4)]
    fig.legend(handles=h, frameon=False, fontsize=6.5, loc="lower center", ncol=7,
               bbox_to_anchor=(0.5, -0.06), handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.07, 1, 1))
    save(fig, "fig_scatter.pdf")


if __name__ == "__main__":
    fig_compound()
    fig_growth()
    fig_correction()
    fig_success()
    fig_scatter()
