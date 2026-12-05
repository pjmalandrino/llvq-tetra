# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""A square card for a post on Inkling 2 Mini, in the Tetra brand on its light ground.

    uv run plot_linkedin.py <curve.csv> <out.svg> [2bit]

The layout follows the announcement the operator showed on 2026-12-05: a headline, two short paragraphs, a ladder
of files with their sizes on the left, and on the right the whole curve, top-1 agreement with the native model
against file size, ours against unsloth's GGUF files. Our line passes through the best measured point at each
size; six of those points carry a size name, `LLVQ_XS` to `LLVQ_XXL` (operator, 2026-12-05). Only `LLVQ_S` is a
published file: the card draws it filled and every other rung hollow, and says so twice. The figures of the text
are copies of the published card, `docs/hub/inkling2-mini-tetra.md`. Colours: the brand's ink, paper and
terracotta (`docs/brand/LOGO.md`), and a blue for the second series validated with it on the white plot by the
dataviz method's `validate_palette.js`. The SVG is 1200 by 1200; a browser turns it into a PNG.

With `2bit` the card keeps the 2-bit class alone (operator, 2026-12-05): our four rungs whose experts are all
lattice codes, against unsloth's four files under 2.9 bits per parameter. Their two `IQ1` files are in it, at 2.38
and 2.46 bits per parameter. A second scale on top of the frame reads the same sizes in bits per parameter of the
text model, the table's own column: it is the file size times one constant, not a second measure. The published
file reads 2.50 on that scale and 2.47 in the text, which is the published card's figure for the whole download.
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
X0, X1, Y0, Y1 = 524, 1136, 486, 958
XLIM, YLIM = (6.5, 19.5), (85.4, 100.8)
SERVED = "k00"
NATIVE_GB = 18.889
# the rungs that carry a size name, and where the name goes around its point: dx, dy, text-anchor
RUNGS = {"whole": ("LLVQ_XS", 0, 18, "middle"), "k00": ("LLVQ_S", -8, -7, "end"), "b06": ("LLVQ_M", 8, 14, "start"),
         "b11": ("LLVQ_L", 8, 14, "start"), "b18": ("LLVQ_XL", 8, 14, "start"), "t24": ("LLVQ_XXL", 0, -10, "middle")}
# unsloth's names sit under the curve before the two lines cross, and over it after
NAME_AT = {"IQ1_S": (7, 13, "start"), "IQ1_M": (7, 13, "start"), "IQ2_XXS": (7, 13, "start"),
           "Q2_K_XL": (-7, -6, "end"), "IQ3_XXS": (-7, -6, "end"), "Q3_K_XL": (-7, -6, "end"),
           "IQ4_XS": (-7, -6, "end"), "Q4_K_XL": (7, 14, "start")}

HEAD = "Run Inkling 2 Mini"
SUB = "Run the 26B Inkling 2 Mini model locally from an 8 GB file."
PARAS = [
    ["Inkling 2 Mini is Thinking Machines' 26B mixture-of-experts model. LLVQ Tetra stores its 3,072 experts",
     "as <b>Leech-lattice codes</b>, 48 bits for a block of 24 weights: <b>2.47 bits per parameter</b>, tables included."],
    ["The weights stay compressed in GPU memory: one CUDA kernel decodes and multiplies them. <b>72 tokens/s</b>",
     "on an L40S and <b>37</b> on an L4, with an OpenAI-compatible API and tool calls. Nothing was trained."],
]
COMMAND = "llvq run inkling2:mini"
TINT = "#E3B9A6"
# the 2-bit card: our rungs with every expert in lattice codes, and the files of unsloth's up to this size
TWO_BIT = ("whole", "attn_int4", "attn_lattice", "k00")
TWO_BIT_MAX_GB = 9.3
XLIM_2, YLIM_2 = (6.3, 9.5), (86.3, 90.5)
OURS_AT_2 = {"whole": (-8, -8, "end"), "attn_int4": (-8, -6, "end"), "attn_lattice": (-8, -7, "end"),
             "k00": (-9, -8, "end")}
NAME_AT_2 = {"IQ1_S": (9, 15, "start"), "IQ1_M": (9, 14, "start"), "IQ2_XXS": (9, 14, "start"),
             "Q2_K_XL": (-9, -8, "end")}
FOOT_2 = ["Top-1 agreement with the native model: WikiText-2, 16,376 positions, every file read through the same forward pass,",
          "measured 2026-12-05. {dot} published file   {ring} lab configuration, measured and not released, its size computed.",
          "2-bit class: the files under 2.9 bits per parameter of the text model, tables included. unsloth: its UD GGUF files",
          "on the Hub, the IQ1 ones included, at 2.38 and 2.46. Speeds after a 32-token prompt, one card, batch 1."]
FOOT = ["Top-1 agreement with the native model: WikiText-2, 16,376 positions, every file read through the same forward pass,",
        "measured 2026-12-05. {dot} published file   {ring} lab configuration, measured and not released, its size computed.",
        "unsloth: its UD GGUF files on the Hub. Sizes are the text model's. Speeds after a 32-token prompt, one card, batch 1."]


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
    global XLIM, YLIM
    two = len(sys.argv) > 3 and sys.argv[3] == "2bit"
    rows = list(csv.DictReader(open(sys.argv[1])))
    for r in rows:
        r["size_gb"], r["top1_pct"] = float(r["size_gb"]), float(r["top1_pct"])
        r["bits_per_param"] = float(r["bits_per_param"])
    ours = envelope([r for r in rows if r["who"] == "ours"])
    theirs = sorted((r for r in rows if r["who"] == "unsloth"), key=lambda r: r["size_gb"])
    if two:
        XLIM, YLIM = XLIM_2, YLIM_2
        ours = [r for r in ours if r["name"] in TWO_BIT]
        theirs = [r for r in theirs if r["size_gb"] <= TWO_BIT_MAX_GB]
        assert len(ours) == len(TWO_BIT) and len(theirs) == len(NAME_AT_2)

    def shown(rs):
        return [r for r in rs if XLIM[0] <= r["size_gb"] <= XLIM[1]]

    def line(rs, color, width):
        # one point past the right edge, so the line leaves the frame where the data says it does
        keep = shown(rs) + ([] if two else [r for r in rs if r["size_gb"] > XLIM[1]][:1])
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

    named = {r["name"]: r for r in ours if r["name"] in RUNGS}

    # left: the ladder, one row a named rung, its size as a bar on one scale of gigabytes
    px1 = 414
    o.append(text(M, 482, "Inkling 2 Mini at 2 bits" if two else "Inkling 2 Mini size ladder", 21.5, weight=700))
    o.append(text(M, 507, "file size, text model" if two else "LLVQ Tetra · file size, text model", 14.5, fill=MUTED))
    o.append(f'<line x1="{M}" y1="526" x2="{px1}" y2="526" stroke="{LINE}" stroke-width="1.5"/>')
    bx0, bx1 = 178, 322
    if two:  # the named files of the class, ours and theirs, by size, on one scale of 10 GB
        ladder = sorted([(RUNGS[k][0], named[k], OURS if k == SERVED else TINT, k == SERVED) for k in named]
                        + [(r["name"].replace("unsloth UD-", ""), r, THEIRS, False) for r in theirs],
                        key=lambda t: t[1]["size_gb"])
        full = 10
    else:
        ladder = [(name, named[key], OURS if key == SERVED else TINT, key == SERVED) for key, (name, *_) in RUNGS.items()]
        full = 20
    for i, (name, r, color, mine) in enumerate(ladder):
        by = 562 + 41 * i
        o.append(text(M, by + 5, name, 16, family=MONO, weight=700 if mine else 400))
        o.append(f'<rect x="{bx0}" y="{by - 5}" width="{bx1 - bx0}" height="10" rx="5" fill="{TRACK}"/>')
        o.append(f'<rect x="{bx0}" y="{by - 5}" width="{(bx1 - bx0) * r["size_gb"] / full:.1f}" height="10" rx="5" '
                 f'fill="{color}"/>')
        o.append(text(px1, by + 6, f"{r['size_gb']:.1f} GB", 17, weight=700 if mine else 400, anchor="end"))
    o.append(f'<rect x="{M}" y="800" width="20" height="10" rx="5" fill="{OURS}"/>')
    o.append(text(M + 28, 810, "published", 14, fill=MUTED))
    o.append(f'<rect x="{M + 108}" y="800" width="20" height="10" rx="5" fill="{TINT}"/>')
    if two:
        o.append(text(M + 136, 810, "lab, not released", 14, fill=MUTED))
        o.append(f'<rect x="{M + 262}" y="800" width="20" height="10" rx="5" fill="{THEIRS}"/>')
        o.append(text(M + 290, 810, "unsloth", 14, fill=MUTED))
    else:
        o.append(text(M + 136, 810, "in the lab, not released", 14, fill=MUTED))
    o.append(f'<line x1="{M}" y1="836" x2="{px1}" y2="836" stroke="{LINE}" stroke-width="1.5"/>')
    o.append(text(M, 866, "LLVQ_S runs today, with one command", 14.5, fill=MUTED))
    o.append(f'<rect x="{M}" y="882" width="{px1 - M}" height="56" rx="8" fill="{WHITE}" stroke="{LINE}" stroke-width="1.5"/>')
    o.append(text(M + 20, 916, f'<tspan fill="{OURS}">$</tspan> {COMMAND}', 17.5, family=MONO))

    # right: the whole curve, framed, with the lockup inside it
    if two:
        o.append(text((X0 + X1) / 2, 424, "Inkling 2 Mini at 2 bits: top-1 agreement vs file size", 15, anchor="middle"))
        o.append(text((X0 + X1) / 2, 452, "Bits per parameter of the text model", 14.5, fill=MUTED, anchor="middle"))
        yticks = [(86.5 + 0.5 * i, i % 2 == 1) for i in range(9)]   # a line every half point, a label every point
        xticks = [(6.5 + 0.25 * i, i % 2 == 0) for i in range(12)]  # a line every quarter GB, a label every half
    else:
        o.append(text((X0 + X1) / 2, 468, "Inkling 2 Mini: top-1 agreement vs file size", 15, anchor="middle"))
        yticks = [(yv, yv % 2 == 0) for yv in range(86, 101)]
        xticks = [(xv, xv % 2 == 0) for xv in range(7, 20)]
    o.append(f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" fill="{WHITE}"/>')
    for yv, major in yticks:
        o.append(f'<line x1="{X0}" y1="{sy(yv):.1f}" x2="{X1}" y2="{sy(yv):.1f}" stroke="{GRID}" '
                 f'stroke-width="{1.2 if major else 0.6}"/>')
        if major:
            o.append(f'<line x1="{X0 - 5}" y1="{sy(yv):.1f}" x2="{X0}" y2="{sy(yv):.1f}" stroke="{LINE}" stroke-width="1.5"/>')
            o.append(text(X0 - 10, f"{sy(yv) + 5:.1f}", f"{yv:g}", 13.5, fill=MUTED, family=MONO, anchor="end"))
    for xv, major in xticks:
        o.append(f'<line x1="{sx(xv):.1f}" y1="{Y0}" x2="{sx(xv):.1f}" y2="{Y1}" stroke="{GRID}" '
                 f'stroke-width="{1.2 if major else 0.6}"/>')
        if major:
            o.append(f'<line x1="{sx(xv):.1f}" y1="{Y1}" x2="{sx(xv):.1f}" y2="{Y1 + 5}" stroke="{LINE}" stroke-width="1.5"/>')
            o.append(text(f"{sx(xv):.1f}", Y1 + 24, f"{xv:.1f}" if two else str(xv), 13.5, fill=MUTED, family=MONO,
                          anchor="middle"))
    if two:  # the same sizes read in bits per parameter: one constant, taken from the table itself
        gb_per_bit = sum(r["size_gb"] / r["bits_per_param"] for r in ours + theirs) / len(ours + theirs)
        assert all(abs(r["size_gb"] / r["bits_per_param"] / gb_per_bit - 1) < 2e-3 for r in ours + theirs)
        for b in (2.0, 2.2, 2.4, 2.6, 2.8, 3.0):
            x = sx(b * gb_per_bit)
            if X0 <= x <= X1:
                o.append(f'<line x1="{x:.1f}" y1="{Y0 - 5}" x2="{x:.1f}" y2="{Y0}" stroke="{LINE}" stroke-width="1.5"/>')
                o.append(text(f"{x:.1f}", Y0 - 11, f"{b:.1f}", 13.5, fill=MUTED, family=MONO, anchor="middle"))
    o.append(text((X0 + X1) / 2, Y1 + 52, "File size (GB)", 14.5, fill=MUTED, anchor="middle"))
    o.append(text(0, 0, "Top-1 token agreement with the native model (%)", 14.5, fill=MUTED, anchor="middle",
                  extra=f'transform="translate({X0 - 48},{(Y0 + Y1) / 2}) rotate(-90)"'))
    o.append(lockup(X1 - 170, Y1 - 78, 44))
    o.append(line(theirs, THEIRS, 1.8))
    o.append(line(ours, OURS, 2.2))
    o.append(f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
    for i, (name, color) in enumerate((("LLVQ Tetra", OURS), ("unsloth GGUF", THEIRS))):
        ly = Y0 + 34 + 28 * i
        o.append(f'<line x1="{X0 + 22}" y1="{ly}" x2="{X0 + 50}" y2="{ly}" stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>')
        o.append(f'<circle cx="{X0 + 36}" cy="{ly}" r="4" fill="{color}" stroke="{WHITE}" stroke-width="1.2"/>')
        o.append(text(X0 + 62, ly + 5, name, 15, weight=600))
    if not two:
        nx, ny = sx(NATIVE_GB), sy(100)
        o.append(f'<rect x="{nx - 5:.1f}" y="{ny - 5:.1f}" width="10" height="10" fill="{NEUTRAL}" transform="rotate(45 {nx:.1f} {ny:.1f})"/>')
        o.append(text(f"{nx - 12:.1f}", f"{ny + 4:.1f}", "native", 12.5, fill=MUTED, family=MONO, anchor="end"))
    size = 12.5 if two else 11.5  # the 2-bit card has the room to write each point's figure beside its name
    for r in shown(theirs):
        x, y = sx(r["size_gb"]), sy(r["top1_pct"])
        name = r["name"].replace("unsloth UD-", "")
        dx, dy, anchor = (NAME_AT_2 if two else NAME_AT)[name]
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{THEIRS}" stroke="{WHITE}" stroke-width="1.2"/>')
        o.append(text(f"{x + dx:.1f}", f"{y + dy:.1f}", f"{name} · {r['top1_pct']:.2f} %" if two else name, size,
                      fill=MUTED, family=MONO, anchor=anchor))
    for r in shown(ours):  # every measured point of the line is drawn; the rungs without a name are smaller
        if r["name"] not in RUNGS:
            x, y = sx(r["size_gb"]), sy(r["top1_pct"])
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3.5 if two else 3}" fill="{WHITE}" '
                     f'stroke="{OURS}" stroke-width="1.6"/>')
            if two:
                dx, dy, anchor = OURS_AT_2[r["name"]]
                o.append(text(f"{x + dx:.1f}", f"{y + dy:.1f}", f"{r['top1_pct']:.2f} %", size, family=MONO, anchor=anchor))
    for key, (name, dx, dy, anchor) in RUNGS.items():
        if key not in named:
            continue
        r = named[key]
        x, y = sx(r["size_gb"]), sy(r["top1_pct"])
        if two:
            dx, dy, anchor = OURS_AT_2[key]
            name = f"{name} · {r['top1_pct']:.2f} %"
        if key == SERVED:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{OURS}" stroke="{WHITE}" stroke-width="1.5"/>')
        else:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{WHITE}" stroke="{OURS}" stroke-width="1.8"/>')
        o.append(text(f"{x + dx:.1f}", f"{y + dy:.1f}", name, size, family=MONO, weight=700, anchor=anchor))

    marks = {"dot": f'<tspan fill="{OURS}">●</tspan>', "ring": f'<tspan fill="{OURS}">○</tspan>'}
    foot = FOOT_2 if two else FOOT
    for i, s in enumerate(foot):
        o.append(text(M, (1066 if two else 1078) + 23 * i, rich(s).format(**marks), 14.5, fill=MUTED))
    o.append(text(X1, 1160, "github.com/pjmalandrino/llvq-tetra", 15, fill=MUTED, family=MONO, anchor="end"))
    o.append("</svg>")
    pathlib.Path(sys.argv[2]).write_text("\n".join(o) + "\n")
    print(f"wrote {sys.argv[2]}: {len(shown(ours))} points of ours, {len(shown(theirs))} of unsloth")


if __name__ == "__main__":
    main()
