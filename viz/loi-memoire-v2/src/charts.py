# Chart and diagram generators for the page. Pure functions that return inline SVG strings.
import html

INK = "#1b1d22"
MUT = "#5c606a"
GRID = "#e9e6df"
AXIS = "#bdbab1"
WASH = "#f4f2ec"
COL = {"law": "#257de0", "pub": "#e0611f", "riv": "#8a8f98"}
NAME = {"law": "forme de la loi du labo", "pub": "méthode publiée ou connue", "riv": "rival simple, mesure directe ou hasard"}

NARROW = set("iljtfr.,:;'’!|()[] ·")
WIDE = set("mwMWÉABCDEFGHKNOPQRSUVXYZ%×")


def est(s, size=12.0):
    """Rough advance width of a string in a system sans, in px."""
    w = 0.0
    for ch in s:
        if ch in NARROW:
            w += 0.31
        elif ch in WIDE:
            w += 0.72
        elif ch.isdigit():
            w += 0.58
        else:
            w += 0.54
    return w * size


def esc(s):
    return html.escape(s, quote=True)


def bar_path(x0, x1, y, h, r=4):
    """Bar from the baseline x0 to the data end x1, rounded at the data end only."""
    w = abs(x1 - x0)
    if w < 5:
        xa, xb = sorted((x0, x1))
        if w < 3:
            if x1 >= x0:
                xb = xa + 3
            else:
                xa = xb - 3
        return f'<rect x="{xa:.1f}" y="{y:.1f}" width="{xb - xa:.1f}" height="{h}"/>'
    s = 1 if x1 > x0 else -1
    return (f'<path d="M{x0:.1f} {y:.1f}H{x1 - s * r:.1f}Q{x1:.1f} {y:.1f} {x1:.1f} {y + r:.1f}'
            f'V{y + h - r:.1f}Q{x1:.1f} {y + h:.1f} {x1 - s * r:.1f} {y + h:.1f}H{x0:.1f}Z"/>')


def bars(rows, vmin, vmax, ticks, axis, aria, W=324, left=4, right=52, whisker=None):
    """Horizontal bars. rows: (label or [lines], value, display string, colour key, tooltip)."""
    x_lo, x_hi = left, W - right

    def X(v):
        return x_lo + (v - vmin) / (vmax - vmin) * (x_hi - x_lo)

    out = []
    y = 4
    marks = []
    top = None
    for i, (label, val, disp, key, tip) in enumerate(rows):
        lines = label if isinstance(label, list) else [label]
        for ln in lines:
            if ln.startswith("§"):  # bold group header above a pair of bars
                ln = ln[1:]
                y += 18 if marks else 14
                assert est(ln, 12.5) * 1.08 <= W - 2, (ln, est(ln, 12.5) * 1.08)
                marks.append(f'<text x="0" y="{y}" class="lbb">{esc(ln)}</text>')
                continue
            y += 14
            assert est(ln) <= W - 2, (ln, est(ln))
            marks.append(f'<text x="0" y="{y}" class="lb">{esc(ln)}</text>')
        by = y + 5
        if top is None:
            top = by - 3
        x0, x1 = X(0), X(val)
        g = [f'<g><title>{esc(tip)}</title>']
        if whisker and whisker[0] == i:
            a, b = X(whisker[1]), X(whisker[2])
            cy = by + 5
            g.append(f'<path d="M{a:.1f} {cy}H{b:.1f}M{a:.1f} {cy - 4}v8M{b:.1f} {cy - 4}v8" fill="none" stroke="{MUT}" stroke-width="1.2"/>')
        g.append(f'<g fill="{COL[key]}">{bar_path(x0, x1, by, 10)}</g>')
        if val >= 0:
            tx = max(x1, x0) + 6
            if whisker and whisker[0] == i:
                tx = X(whisker[2]) + 6
            assert tx + est(disp) <= W + 1, (disp, tx + est(disp))
            g.append(f'<text x="{tx:.1f}" y="{by + 9}" class="vl">{esc(disp)}</text>')
        else:
            tx = x1 - 6
            assert tx - est(disp) >= -1, (disp, tx - est(disp))
            g.append(f'<text x="{tx:.1f}" y="{by + 9}" class="vl" text-anchor="end">{esc(disp)}</text>')
        g.append('</g>')
        marks.append("".join(g))
        y = by + 10 + 8
    bottom = y - 4
    grid = []
    for t, tl in ticks:
        xt = X(t)
        colr = AXIS if t == 0 else GRID
        grid.append(f'<path d="M{xt:.1f} {top}V{bottom}" stroke="{colr}" stroke-width="1"/>')
        grid.append(f'<text x="{xt:.1f}" y="{bottom + 13}" class="tk" text-anchor="middle">{esc(tl)}</text>')
    H = bottom + 13 + 16
    assert est(axis, 10.5) <= W, axis
    grid.append(f'<text x="0" y="{H - 3}" class="tk">{esc(axis)}</text>')
    out.append(f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">')
    out.extend(grid)
    out.extend(marks)
    out.append('</svg>')
    return "".join(out)


def legend(keys):
    items = "".join(f'<span><i class="sw" style="background:{COL[k]}"></i>{NAME[k]}</span>' for k in keys)
    return f'<p class="leg">{items}</p>'


def legend_named(items):
    """Legend with its own wording: items are (colour key, text)."""
    out = "".join(f'<span><i class="sw" style="background:{COL[k]}"></i>{t}</span>' for k, t in items)
    return f'<p class="leg">{out}</p>'


# ---------------------------------------------------------------- diagrams

def diagram_stream():
    blocks = [(44, "bloc 1"), (116, "bloc 2"), (188, "bloc 3"), (276, "bloc N")]
    s = ['<svg viewBox="0 0 360 214" role="img" aria-label="Deux flux partent du même point. Le flux du modèle compressé s’écarte un peu plus du flux d’origine à chaque bloc. L’écart final se lit comme une divergence KL.">']
    # legend line
    s.append(f'<path d="M2 12H26" stroke="{INK}" stroke-width="2.5"/><text x="32" y="16" class="lb">flux d’origine <tspan font-style="italic">h</tspan></text>')
    s.append(f'<path d="M172 12H196" stroke="{MUT}" stroke-width="2.5"/><text x="202" y="16" class="lb">flux compressé <tspan font-style="italic">h</tspan> + <tspan font-style="italic">d</tspan></text>')
    for x, name in blocks:
        s.append(f'<rect x="{x}" y="34" width="44" height="150" rx="6" fill="{WASH}" stroke="{AXIS}"/>')
        s.append(f'<text x="{x + 22}" y="50" class="tk" text-anchor="middle">{name}</text>')
    s.append(f'<text x="254" y="72" class="lb" text-anchor="middle">…</text>')
    comp = "M8 84H44C66 84 66 94 88 94H116C138 94 138 112 160 112H188C210 112 210 134 232 134H276C298 134 298 168 320 168H344"
    s.append(f'<path d="{comp}V84H8Z" fill="#efe7cf" fill-opacity=".75"/>')
    s.append(f'<path d="M8 84H346" fill="none" stroke="{INK}" stroke-width="2.5" marker-end="url(#ah)"/>')
    s.append(f'<path d="{comp}" fill="none" stroke="{MUT}" stroke-width="2.5" marker-end="url(#ahm)"/>')
    s.append(f'<circle cx="8" cy="84" r="3.5" fill="{INK}"/>')
    # gap marks
    s.append(f'<path d="M102 85V93" stroke="{INK}" stroke-width="1.2"/>')
    for x, y1 in ((174, 110), (254, 132)):
        s.append(f'<path d="M{x} 87V{y1 - 1}" stroke="{INK}" stroke-width="1.2" marker-start="url(#ah)" marker-end="url(#ah)"/>')
    s.append(f'<path d="M334 87V165" stroke="{INK}" stroke-width="1.2" marker-start="url(#ah)" marker-end="url(#ah)"/>')
    for x, y, sub in ((98, 108, "1"), (164, 128, "2"), (240, 150, "3")):
        s.append(f'<text x="{x}" y="{y}" class="lb"><tspan font-style="italic">d</tspan><tspan dy="3" font-size="9">{sub}</tspan></text>')
    s.append(f'<text x="341" y="130" class="lb"><tspan font-style="italic">d</tspan><tspan dy="3" font-size="9">N</tspan></text>')
    s.append(f'<text x="4" y="104" class="tk">même entrée :</text><text x="4" y="117" class="tk"><tspan font-style="italic">d</tspan> = 0</text>')
    s.append(f'<text x="358" y="206" class="lb" text-anchor="end">écart final, lu comme une divergence KL</text>')
    s.append('</svg>')
    return "".join(s)


def diagram_square():
    s = ['<svg viewBox="0 0 360 250" role="img" aria-label="Un carré à quatre coins : le bloc d’origine et le bloc compressé, chacun lu sur le flux propre et sur le flux abîmé. Le côté du haut est la réponse G. Le côté gauche est l’erreur propre e. Le côté droit est l’erreur relue sur le flux abîmé, e plus I.">']
    s.append(f'<text x="58" y="18" class="tk" text-anchor="middle">sur le flux propre <tspan font-style="italic">h</tspan></text>')
    s.append(f'<text x="228" y="18" class="tk" text-anchor="middle">sur le flux abîmé <tspan font-style="italic">h</tspan> + <tspan font-style="italic">d</tspan></text>')

    def node(x, y, top, sub):
        return (f'<rect x="{x}" y="{y}" width="96" height="46" rx="6" fill="{WASH}" stroke="{AXIS}"/>'
                f'<text x="{x + 48}" y="{y + 20}" class="nd" text-anchor="middle">{top}</text>'
                f'<text x="{x + 48}" y="{y + 36}" class="tk" text-anchor="middle">{sub}</text>')
    I = '<tspan font-style="italic">'
    s.append(node(10, 30, f'{I}F</tspan>({I}h</tspan>)', "bloc d’origine"))
    s.append(node(180, 30, f'{I}F</tspan>({I}h</tspan> + {I}d</tspan>)', "bloc d’origine"))
    s.append(node(10, 160, f'{I}F\u0302</tspan>({I}h</tspan>)', "bloc compressé"))
    s.append(node(180, 160, f'{I}F\u0302</tspan>({I}h</tspan> + {I}d</tspan>)', "bloc compressé"))
    s.append(f'<path d="M110 53H176" stroke="{INK}" stroke-width="2" marker-end="url(#ah)"/>')
    s.append(f'<text x="143" y="45" class="nd" text-anchor="middle">{I}G</tspan></text><text x="143" y="69" class="tk" text-anchor="middle">la réponse</text>')
    s.append(f'<path d="M58 80V156" stroke="{INK}" stroke-width="2" marker-end="url(#ah)"/>')
    s.append(f'<text x="68" y="114" class="nd">{I}e</tspan></text><text x="68" y="130" class="tk">l’erreur propre</text>')
    s.append(f'<path d="M228 80V156" stroke="{INK}" stroke-width="2" marker-end="url(#ah)"/>')
    s.append(f'<text x="238" y="114" class="nd">{I}e</tspan> + {I}I</tspan></text><text x="238" y="130" class="tk">l’erreur relue sur</text><text x="238" y="143" class="tk">le flux abîmé</text>')
    s.append(f'<text x="0" y="230" class="lb">{I}F\u0302</tspan>({I}h</tspan> + {I}d</tspan>) − {I}F</tspan>({I}h</tspan>) = {I}G</tspan> + {I}e</tspan> + {I}I</tspan></text>')
    s.append(f'<text x="0" y="245" class="tk">ce que le bloc ajoute à l’écart, d’un coin à l’autre du carré</text>')
    s.append('</svg>')
    return "".join(s)


def diagram_tension():
    s = ['<svg viewBox="0 0 360 150" role="img" aria-label="Un axe du nombre de classes changées d’un coup, sur du texte courant : 1, 3, 6, 11 et 16. Pour 1 et 3 changements, les prix lus au modèle existant choisissent le mieux. À partir de 6, ce sont les prix lus du côté de l’original. Le croisement est entre 3 et 6.">']
    s.append(f'<rect x="20" y="6" width="130" height="78" fill="{WASH}"/>')
    s.append(f'<path d="M150 6V96" stroke="{MUT}" stroke-width="1.2" stroke-dasharray="5 4"/>')
    s.append(f'<path d="M20 84H346" stroke="{INK}" stroke-width="1.5" marker-end="url(#ah)"/>')
    for x, k in ((50, "1"), (110, "3"), (190, "6"), (260, "11"), (320, "16")):
        s.append(f'<circle cx="{x}" cy="84" r="4.5" fill="{INK}" stroke="#fff" stroke-width="2"/>')
        s.append(f'<text x="{x}" y="104" class="tk" text-anchor="middle">{k}</text>')
    s.append(f'<text x="26" y="24" class="lbb">1 et 3 changements</text>')
    s.append(f'<text x="26" y="42" class="lb">gagnent : les prix lus</text><text x="26" y="57" class="lb">au modèle existant</text>')
    s.append(f'<text x="340" y="24" class="lbb" text-anchor="end">6 changements et plus</text>')
    s.append(f'<text x="340" y="42" class="lb" text-anchor="end">gagnent : les prix lus</text><text x="340" y="57" class="lb" text-anchor="end">du côté de l’original</text>')
    s.append(f'<text x="150" y="122" class="lb" text-anchor="middle">croisement entre 3 et 6</text>')
    s.append(f'<text x="180" y="144" class="tk" text-anchor="middle">nombre de classes changées d’un coup, sur du texte courant</text>')
    s.append('</svg>')
    return "".join(s)
