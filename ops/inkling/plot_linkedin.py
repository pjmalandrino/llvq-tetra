# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The small end of Inkling 2 Mini's size ladder as a square card for a post, in the Tetra brand.

    uv run plot_linkedin.py <curve.csv> <out.svg> [en|fr]

Reads the CSV `curve.py report` writes and draws the files under 9.4 GB: ours, the best measured point at each
size, against unsloth's GGUF files. The card says in its footnote what it leaves out: only one point of ours is a
published file, and above 9 GB unsloth's larger files lead. Colours: the brand's ink, paper and terracotta
(`docs/brand/LOGO.md`), and a blue for the second series validated with it on the ink ground by the dataviz
method's `validate_palette.js`. The SVG is 1200 by 1200; a browser turns it into a PNG.
"""

import csv
import pathlib
import re
import sys

INK, PAPER, MUTED, GRID, AXIS = "#17171B", "#F2F1ED", "#A3A19B", "#2C2C31", "#4A4A52"
OURS, THEIRS = "#B4502D", "#5A8FE0"
SANS = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, monospace"
W = H = 1200
X0, X1, Y0, Y1 = 140, 1128, 452, 950
XLIM, YLIM = (7.0, 9.4), (86.5, 90.6)
SERVED = "k00"
# where each unsloth file's name goes around its point: dx, dy, text-anchor
NAME_AT = {"IQ1_S": (12, 26, "start"), "IQ1_M": (12, 26, "start"), "IQ2_XXS": (12, 26, "start"),
           "Q2_K_XL": (-12, -14, "end")}

TEXT = {
    "en": {
        "title": ["Under 8.5 GB, Tetra stays closest", "to the original model."],
        "sub": ["Inkling 2 Mini, quantized. Share of next-token choices identical",
                "to the original model's, by file size."],
        "ours": "Tetra", "theirs": "unsloth GGUF", "served": "published file", "gb": "GB",
        "xaxis": "file size (GB)", "dec": ".",
        "foot": ["Top-1 agreement with the native model on WikiText-2, 16,376 positions, every file read through",
                 "the same forward pass. {dot} published file   {ring} lab configuration, not shipped.",
                 "Above 9 GB, unsloth's larger files lead. Measured 2026-12-05."],
    },
    "fr": {
        "title": ["Sous 8,5 Go, Tetra reste le plus fidèle", "au modèle d'origine."],
        "sub": ["Inkling 2 Mini, quantifié. Part des prochains mots identiques",
                "à ceux du modèle d'origine, selon la taille du fichier."],
        "ours": "Tetra", "theirs": "unsloth GGUF", "served": "fichier publié", "gb": "Go",
        "xaxis": "taille du fichier (Go)", "dec": ",",
        "foot": ["Accord top-1 avec le modèle natif sur WikiText-2, 16 376 positions, tous les fichiers lus par",
                 "la même passe. {dot} fichier publié   {ring} configuration de labo, non livrée.",
                 "Au-dessus de 9 Go, les fichiers plus gros d'unsloth passent devant. Mesuré le 2026-12-05."],
    },
}


def sx(x):
    return X0 + (x - XLIM[0]) / (XLIM[1] - XLIM[0]) * (X1 - X0)


def sy(y):
    return Y1 - (y - YLIM[0]) / (YLIM[1] - YLIM[0]) * (Y1 - Y0)


def envelope(rows):
    """The best measured point at each size: a rung that a smaller or equal one beats is dropped."""
    out, best = [], -1.0
    for r in sorted(rows, key=lambda r: (round(r["size_gb"], 2), -r["top1_pct"])):
        if r["top1_pct"] > best:
            out.append(r)
            best = r["top1_pct"]
    return out


def lockup(x, y, height):
    """The brand's lockup for dark grounds, its paths taken as the file holds them."""
    src = (pathlib.Path(__file__).resolve().parents[2] / "docs/brand/svg/tetra-lockup-on-dark.svg").read_text()
    paths = "".join(re.findall(r"<path[^>]*>(?:</path>)?", src))
    return f'<g transform="translate({x},{y}) scale({height / 24})">{paths}</g>'


def main():
    t = TEXT[sys.argv[3] if len(sys.argv) > 3 else "en"]
    rows = list(csv.DictReader(open(sys.argv[1])))
    for r in rows:
        r["size_gb"], r["top1_pct"] = float(r["size_gb"]), float(r["top1_pct"])
    ours = envelope([r for r in rows if r["who"] == "ours"])
    theirs = sorted((r for r in rows if r["who"] == "unsloth"), key=lambda r: r["size_gb"])

    def num(v, nd):
        return f"{v:.{nd}f}".replace(".", t["dec"])

    def shown(rs):
        return [r for r in rs if XLIM[0] <= r["size_gb"] <= XLIM[1]]

    def line(rs, color, width):
        # one point past the right edge, so the line leaves the frame where the data says it does
        keep = shown(rs) + [r for r in rs if r["size_gb"] > XLIM[1]][:1]
        pts = " ".join(f"{sx(r['size_gb']):.1f},{sy(r['top1_pct']):.1f}" for r in keep)
        return (f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
                f'stroke-linejoin="round" stroke-linecap="round" clip-path="url(#plot)"/>')

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<defs><clipPath id="plot"><rect x="{X0}" y="{Y0 - 8}" width="{X1 - X0}" height="{Y1 - Y0 + 8}"/></clipPath></defs>',
         f'<rect width="{W}" height="{H}" fill="{INK}"/>',
         lockup(72, 64, 46),
         f'<text x="{X1}" y="98" text-anchor="end" font-family="{MONO}" font-size="19" fill="{MUTED}">Inkling 2 Mini</text>']
    for i, s in enumerate(t["title"]):
        o.append(f'<text x="72" y="{214 + 62 * i}" font-family="{SANS}" font-size="51" font-weight="600" '
                 f'letter-spacing="-0.8" fill="{PAPER}">{s}</text>')
    for i, s in enumerate(t["sub"]):
        o.append(f'<text x="72" y="{330 + 31 * i}" font-family="{SANS}" font-size="22" fill="{MUTED}">{s}</text>')

    # legend: one row above the plot, a mark then a name in the text ink
    lx = 72
    for name, color in ((t["ours"], OURS), (t["theirs"], THEIRS)):
        o.append(f'<line x1="{lx}" y1="414" x2="{lx + 34}" y2="414" stroke="{color}" stroke-width="4" stroke-linecap="round"/>')
        o.append(f'<text x="{lx + 46}" y="421" font-family="{SANS}" font-size="20" font-weight="600" fill="{PAPER}">{name}</text>')
        lx += 46 + 12.5 * len(name) + 44

    # grid and axes, recessive
    for y in range(87, 91):
        o.append(f'<line x1="{X0}" y1="{sy(y):.1f}" x2="{X1}" y2="{sy(y):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        o.append(f'<text x="{X0 - 16}" y="{sy(y) + 6:.1f}" text-anchor="end" font-family="{MONO}" font-size="17" '
                 f'fill="{MUTED}">{y} %</text>')
    o.append(f'<line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}" stroke="{AXIS}" stroke-width="1.5"/>')
    for x in (7.0, 7.5, 8.0, 8.5, 9.0):
        o.append(f'<text x="{sx(x):.1f}" y="{Y1 + 30}" text-anchor="middle" font-family="{MONO}" font-size="17" '
                 f'fill="{MUTED}">{num(x, 1)}</text>')
    o.append(f'<text x="{X1}" y="{Y1 + 58}" text-anchor="end" font-family="{SANS}" font-size="17" '
             f'fill="{MUTED}">{t["xaxis"]}</text>')

    o.append(line(theirs, THEIRS, 3.5))
    o.append(line(ours, OURS, 4.5))
    for r in shown(theirs):
        x, y = sx(r["size_gb"]), sy(r["top1_pct"])
        name = r["name"].replace("unsloth UD-", "")
        dx, dy, anchor = NAME_AT.get(name, (12, 26, "start"))
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{THEIRS}" stroke="{INK}" stroke-width="2.5"/>')
        o.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" font-family="{MONO}" font-size="15" '
                 f'fill="{MUTED}">{name}</text>')
    for r in shown(ours):
        x, y = sx(r["size_gb"]), sy(r["top1_pct"])
        if r["name"] == SERVED:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="{OURS}" stroke="{INK}" stroke-width="3"/>')
            o.append(f'<text x="{x - 20:.1f}" y="{y - 40:.1f}" text-anchor="end" font-family="{SANS}" font-size="20" '
                     f'font-weight="600" fill="{PAPER}">{t["served"]}</text>')
            o.append(f'<text x="{x - 20:.1f}" y="{y - 16:.1f}" text-anchor="end" font-family="{MONO}" font-size="16" '
                     f'fill="{MUTED}">{num(r["size_gb"], 2)} {t["gb"]} · {num(r["top1_pct"], 1)} %</text>')
        else:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{INK}" stroke="{OURS}" stroke-width="3"/>')

    marks = {"dot": f'<tspan fill="{OURS}">●</tspan>', "ring": f'<tspan fill="{OURS}">○</tspan>'}
    for i, s in enumerate(t["foot"]):
        o.append(f'<text x="72" y="{1052 + 26 * i}" font-family="{SANS}" font-size="16.5" fill="{MUTED}" '
                 f'xml:space="preserve">{s.format(**marks)}</text>')
    o.append(f'<text x="{X1}" y="1152" text-anchor="end" font-family="{MONO}" font-size="16" '
             f'fill="{MUTED}">github.com/pjmalandrino/llvq-tetra</text>')
    o.append("</svg>")
    pathlib.Path(sys.argv[2]).write_text("\n".join(o) + "\n")
    print(f"wrote {sys.argv[2]}: {len(shown(ours))} points of ours, {len(shown(theirs))} of unsloth")


if __name__ == "__main__":
    main()
