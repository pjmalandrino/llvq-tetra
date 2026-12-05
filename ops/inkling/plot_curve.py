# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
"""The size ladder of Inkling 2 Mini as one figure: top-1 agreement with the native model against file size.

    uv run plot_curve.py <curve.csv> <out.png> [native_text_gb]

Reads the CSV `curve.py report` writes. Two series: unsloth's GGUF files and our rungs. Ours is the best measured point at each
size (operator, 2026-12-05); the CSV keeps every rung. Our served file is drawn filled; every other rung of ours is a
configuration read in the reference forward pass, drawn hollow. Colors are
slots 1 and 2 of the reference categorical palette of the dataviz method, validated together.
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS, THEIRS = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    native_gb = float(sys.argv[3]) if len(sys.argv) > 3 else 18.889
    for r in rows:
        r["size_gb"], r["top1_pct"] = float(r["size_gb"]), float(r["top1_pct"])
    ours = sorted((r for r in rows if r["who"] == "ours"), key=lambda r: r["size_gb"])
    theirs = [r for r in rows if r["who"] == "unsloth"]
    # a rung not read again yet keeps its row of 2026-11-22, drawn hollow
    old = [r for r in rows if r["who"] == "unsloth-2026-11-22"
           and r["name"].replace(" (2026-11-22)", "") not in {t["name"] for t in theirs}]
    theirs = sorted(theirs + old, key=lambda r: r["size_gb"])
    rows = ours + theirs

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # ours: the best measured point at each size (a rung that a smaller one beats is left to the table)
    main, best = [], -1.0
    for r in sorted(ours, key=lambda r: (round(r["size_gb"], 2), -r["top1_pct"])):
        if r["top1_pct"] > best:
            main.append(r)
            best = r["top1_pct"]
    has_b = False
    ax.plot([r["size_gb"] for r in theirs if r not in old], [r["top1_pct"] for r in theirs if r not in old], linestyle="none")
    ax.plot([r["size_gb"] for r in theirs], [r["top1_pct"] for r in theirs], color=THEIRS, linewidth=2, marker="o",
            markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label="unsloth GGUF (files on the Hub)", zorder=3)
    ax.plot([r["size_gb"] for r in old], [r["top1_pct"] for r in old], linestyle="none", marker="o", markersize=7,
            markerfacecolor=SURFACE, markeredgecolor=THEIRS, markeredgewidth=1.8, zorder=4,
            label="unsloth, the file of 2026-11-22" if old else None)
    ax.plot([r["size_gb"] for r in main], [r["top1_pct"] for r in main], color=OURS, linewidth=2, zorder=4)
    hollow = [r for r in main if r["name"] != "k00"]
    ax.plot([r["size_gb"] for r in hollow], [r["top1_pct"] for r in hollow], linestyle="none", marker="o", markersize=6.5,
            markerfacecolor=SURFACE, markeredgecolor=OURS, markeredgewidth=1.8, zorder=5,
            label="LLVQ Tetra, configurations read, not shipped")
    served = [r for r in ours if r["name"] == "k00"]
    ax.plot([r["size_gb"] for r in served], [r["top1_pct"] for r in served], linestyle="none", marker="o", markersize=10,
            markerfacecolor=OURS, markeredgecolor=SURFACE, markeredgewidth=2, zorder=6, label="LLVQ Tetra, the served file")
    ax.plot([native_gb], [100], linestyle="none", marker="D", markersize=7, color=TEXT2, zorder=3,
            label="native model, by definition")

    # direct labels: every unsloth rung by name, below the curve; ours carry their size and score in the table
    for r in theirs:
        ax.annotate(r["name"].replace("unsloth UD-", "").replace(" (2026-11-22)", ""), (r["size_gb"], r["top1_pct"]), textcoords="offset points",
                    xytext=(6, -12), fontsize=7.5, color=TEXT2)
    if served:
        r = served[0]
        ax.annotate(f"served, {r['size_gb']:.2f} GB\n{r['top1_pct']:.1f} %", (r["size_gb"], r["top1_pct"]),
                    textcoords="offset points", xytext=(0, 16), ha="center", fontsize=8.5, color=TEXT)
    ax.annotate(f"native\n{native_gb:.1f} GB", (native_gb, 100), textcoords="offset points", xytext=(8, -4),
                fontsize=8, color=TEXT2, va="top")

    ax.set_xlabel("file size, text model (GB)")
    ax.set_ylabel("top-1 agreement with the native model (%)")
    lo = min(r["top1_pct"] for r in rows)
    ax.set_ylim(int(lo) - 1, 100.6)
    ax.set_xlim(6.5, max(native_gb, max(r["size_gb"] for r in rows)) + 1.4)
    fig.suptitle("Inkling 2 Mini: agreement with the native model against file size", x=0.07, y=0.965, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT)
    ax.set_title("WikiText-2 test, 8 windows of 2,048 tokens, 16,376 positions; every file read through the same "
                 "reference forward pass; measured 2026-12-05", loc="left", fontsize=8, color=TEXT2, pad=10)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(sys.argv[2], facecolor=SURFACE)
    print(f"wrote {sys.argv[2]}: {len(ours)} points of ours, {len(theirs)} of unsloth")


if __name__ == "__main__":
    main()
