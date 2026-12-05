# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""A square card for a post on Inkling 2 Mini, in the Tetra brand on its light ground.

    uv run plot_linkedin.py <curve.csv> <out.svg>

The layout follows the announcement the operator showed on 2026-12-05: a headline, two short paragraphs, what the
file needs on the left, and on the right the small end of the size ladder, ours against unsloth's GGUF files. The
curve reads the CSV `curve.py report` writes and keeps the files under 9.4 GB, ours as the best measured point at
each size. The figures of the text and of the left panel are copies of the published card,
`docs/hub/inkling2-mini-tetra.md`, and of the journal `docs/mesures/inkling-curve-2026-12-05.txt` for the native
text model. The footnote says what the card leaves out: only one point of ours is a published file, and above 9 GB
unsloth's larger files lead. Colours: the brand's ink, paper and terracotta (`docs/brand/LOGO.md`), and a blue for
the second series validated with it on the white plot by the dataviz method's `validate_palette.js`. The SVG is
1200 by 1200; a browser turns it into a PNG.
"""

import csv
import pathlib
import re
import sys

INK, PAPER, WHITE, MUTED, LINE, TRACK = "#17171B", "#F2F1ED", "#FFFFFF", "#6B6A66", "#DDDBD4", "#E1DFD8"
GRID, NEUTRAL = "#ECEAE4", "#A3A19B"
OURS, THEIRS = "#B4502D", "#2F6FD0"
SANS = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, monospace"
W = H = 1200
M = 64
X0, X1, Y0, Y1 = 596, 1136, 486, 958
XLIM, YLIM = (7.0, 9.4), (86.5, 90.6)
SERVED = "k00"
# where each unsloth file's name goes around its point: dx, dy, text-anchor
NAME_AT = {"Q2_K_XL": (-10, -12, "end")}

HEAD = "Run Inkling 2 Mini"
SUB = "Run the 26B Inkling 2 Mini model locally from an 8 GB file."
PARAS = [
    ["Inkling 2 Mini is Thinking Machines' 26B mixture-of-experts model. LLVQ Tetra stores its 3,072 experts",
     "as <b>Leech-lattice codes</b>, 48 bits for a block of 24 weights: <b>2.47 bits per parameter</b>, tables included."],
    ["The weights stay compressed in GPU memory: one CUDA kernel decodes and multiplies them. <b>72 tokens/s</b>",
     "on an L40S and <b>37</b> on an L4, with an OpenAI-compatible API and tool calls. Nothing was trained."],
]
# label, GB, shown value, ours or not; the scale of the bars is 0 to 20 GB
BARS = [("download", 8.15, "8.15 GB", True), ("GPU, loaded", 8.4, "8.4 GB", True),
        ("GPU, 9k prompt", 12.0, "12.0 GB", True), ("native file", 18.889, "18.9 GB", False)]
SPEEDS = [("72", "tokens/s · L40S"), ("37", "tokens/s · L4")]
COMMAND = "llvq run inkling2:mini"
FOOT = ["Agreement with the native model: WikiText-2, 16,376 positions, every file read through the same forward pass,",
        "measured 2026-12-05. {dot} published file   {ring} lab configuration, not shipped. Above 9 GB, unsloth's larger files lead.",
        "Sizes are the text model's. GPU memory on an L40S, at its peak for the 9,000-token prompt. Speeds after a 32-token prompt, batch 1."]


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
    """The brand's lockup for light grounds, its paths taken as the file holds them."""
    src = (pathlib.Path(__file__).resolve().parents[2] / "docs/brand/svg/tetra-lockup.svg").read_text()
    paths = "".join(re.findall(r"<path[^>]*>(?:</path>)?", src))
    return f'<g transform="translate({x},{y}) scale({height / 24})">{paths}</g>'


def rich(s):
    return s.replace("<b>", '<tspan font-weight="700">').replace("</b>", "</tspan>").replace("'", "’")


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    for r in rows:
        r["size_gb"], r["top1_pct"] = float(r["size_gb"]), float(r["top1_pct"])
    ours = envelope([r for r in rows if r["who"] == "ours"])
    theirs = sorted((r for r in rows if r["who"] == "unsloth"), key=lambda r: r["size_gb"])

    def shown(rs):
        return [r for r in rs if XLIM[0] <= r["size_gb"] <= XLIM[1]]

    def line(rs, color, width):
        # one point past the right edge, so the line leaves the frame where the data says it does
        keep = shown(rs) + [r for r in rs if r["size_gb"] > XLIM[1]][:1]
        pts = " ".join(f"{sx(r['size_gb']):.1f},{sy(r['top1_pct']):.1f}" for r in keep)
        return (f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
                f'stroke-linejoin="round" stroke-linecap="round" clip-path="url(#plot)"/>')

    def text(x, y, s, size, fill=INK, weight=400, family=SANS, anchor="start", extra=""):
        return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                f'text-anchor="{anchor}" xml:space="preserve" {extra}>{s}</text>')

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<defs><clipPath id="plot"><rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}"/></clipPath></defs>',
         f'<rect width="{W}" height="{H}" fill="{PAPER}"/>',
         text(M - 4, 160, HEAD, 96, weight=700, extra='letter-spacing="-3"'),
         text(M, 226, rich(SUB), 30)]
    y = 286
    for para in PARAS:
        for s in para:
            o.append(text(M, y, rich(s), 20.5))
            y += 29
        y += 12

    # left: what the published file needs, as bars on one scale of gigabytes
    px1 = 470
    o.append(text(M, 482, "Inkling 2 Mini hardware requirements", 21.5, weight=700))
    o.append(text(M, 507, "LLVQ Tetra · one NVIDIA card, RTX 40 generation or newer", 14.5, fill=MUTED))
    o.append(f'<line x1="{M}" y1="526" x2="{px1}" y2="526" stroke="{LINE}" stroke-width="1.5"/>')
    bx0, bx1 = 218, 376
    for i, (label, gb, value, mine) in enumerate(BARS):
        by = 562 + 42 * i
        o.append(text(M, by + 5, label, 16, family=MONO))
        o.append(f'<rect x="{bx0}" y="{by - 5}" width="{bx1 - bx0}" height="10" rx="5" fill="{TRACK}"/>')
        o.append(f'<rect x="{bx0}" y="{by - 5}" width="{(bx1 - bx0) * gb / 20:.1f}" height="10" rx="5" '
                 f'fill="{OURS if mine else NEUTRAL}"/>')
        o.append(text(px1, by + 6, value, 17, weight=700 if mine else 400, fill=INK if mine else MUTED, anchor="end"))
    o.append(f'<line x1="{M}" y1="716" x2="{px1}" y2="716" stroke="{LINE}" stroke-width="1.5"/>')
    for i, (value, label) in enumerate(SPEEDS):
        tx = M + 206 * i
        o.append(text(tx, 790, value, 58, weight=700, extra='letter-spacing="-1.5"'))
        o.append(text(tx, 818, label, 15, fill=MUTED))
    o.append(f'<rect x="{M}" y="866" width="{px1 - M}" height="58" rx="8" fill="{WHITE}" stroke="{LINE}" stroke-width="1.5"/>')
    o.append(text(M + 22, 901, f'<tspan fill="{OURS}">$</tspan> {COMMAND}', 18, family=MONO))

    # right: the curve, framed, with the lockup inside it
    o.append(text((X0 + X1) / 2, 468, "Inkling 2 Mini: top-1 agreement vs file size", 15, anchor="middle"))
    o.append(f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" fill="{WHITE}"/>')
    for yv in range(87, 91):
        o.append(f'<line x1="{X0}" y1="{sy(yv):.1f}" x2="{X1}" y2="{sy(yv):.1f}" stroke="{GRID}" stroke-width="1.2"/>')
        o.append(text(X0 - 10, f"{sy(yv) + 5:.1f}", str(yv), 14, fill=MUTED, family=MONO, anchor="end"))
    for xv in (7.0, 7.5, 8.0, 8.5, 9.0):
        o.append(text(f"{sx(xv):.1f}", Y1 + 24, f"{xv:.1f}", 14, fill=MUTED, family=MONO, anchor="middle"))
    o.append(text((X0 + X1) / 2, Y1 + 52, "File size (GB)", 14.5, fill=MUTED, anchor="middle"))
    o.append(text(0, 0, "Top-1 token agreement with the native model (%)", 14.5, fill=MUTED, anchor="middle",
                  extra=f'transform="translate({X0 - 48},{(Y0 + Y1) / 2}) rotate(-90)"'))
    o.append(lockup(X1 - 168, Y1 - 76, 44))
    o.append(line(theirs, THEIRS, 3))
    o.append(line(ours, OURS, 4))
    o.append(f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
    for i, (name, color) in enumerate((("LLVQ Tetra", OURS), ("unsloth GGUF", THEIRS))):
        ly = Y0 + 34 + 28 * i
        o.append(f'<line x1="{X0 + 22}" y1="{ly}" x2="{X0 + 50}" y2="{ly}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>')
        o.append(text(X0 + 62, ly + 6, name, 16.5, weight=600))
    for r in shown(theirs):
        x, y = sx(r["size_gb"]), sy(r["top1_pct"])
        name = r["name"].replace("unsloth UD-", "")
        dx, dy, anchor = NAME_AT.get(name, (11, 21, "start"))
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{THEIRS}" stroke="{WHITE}" stroke-width="2"/>')
        o.append(text(f"{x + dx:.1f}", f"{y + dy:.1f}", name, 13, fill=MUTED, family=MONO, anchor=anchor))
    for r in shown(ours):
        x, y = sx(r["size_gb"]), sy(r["top1_pct"])
        if r["name"] == SERVED:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="{OURS}" stroke="{WHITE}" stroke-width="2.5"/>')
            o.append(text(f"{x - 16:.1f}", f"{y - 33:.1f}", "published file", 16.5, weight=700, anchor="end"))
            o.append(text(f"{x - 16:.1f}", f"{y - 13:.1f}", f"{r['size_gb']:.1f} GB · {r['top1_pct']:.1f} %", 13.5,
                          fill=MUTED, family=MONO, anchor="end"))
        else:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{WHITE}" stroke="{OURS}" stroke-width="2.5"/>')

    marks = {"dot": f'<tspan fill="{OURS}">●</tspan>', "ring": f'<tspan fill="{OURS}">○</tspan>'}
    for i, s in enumerate(FOOT):
        o.append(text(M, 1078 + 23 * i, rich(s).format(**marks), 14.5, fill=MUTED))
    o.append(text(X1, 1160, "github.com/pjmalandrino/llvq-tetra", 15, fill=MUTED, family=MONO, anchor="end"))
    o.append("</svg>")
    pathlib.Path(sys.argv[2]).write_text("\n".join(o) + "\n")
    print(f"wrote {sys.argv[2]}: {len(shown(ours))} points of ours, {len(shown(theirs))} of unsloth")


if __name__ == "__main__":
    main()
