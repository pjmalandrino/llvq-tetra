"""Stage 0 budget of the L4 job, and the same table for the L40S from its own rows job, never divided across cards.

Run from the repository root: python3 -I docs/mesures/inkling-l4-base-2026-12-13-brut/l4-analysis.py
Every number printed is read from a raw file of this directory or of inkling-rows-2026-12-13-brut, or computed from
them. Floors use each card's datasheet bandwidth, an assumption: L4 300 GB/s, L40S 864 GB/s.
"""
import json
import os

D = "docs/mesures/inkling-l4-base-2026-12-13-brut"
L40S_ROWS = "docs/mesures/inkling-rows-2026-12-13-brut/inkrun-rows.json"
BW = {"L4": 300e9, "L40S": 864e9}


def family(k):
    # The job's own grouping (ops/jobs/inkling-l4-base.sh), copied.
    if "commit" in k:
        return "commits"
    if "pack" in k:
        return "packs"
    if k.startswith("glue"):
        return "glue"
    if k.startswith("moe"):
        for part, f in (("rot", "experts rotations"), ("act", "experts act"), ("union", "experts union"),
                        ("gu", "experts gate/up"), ("down", "experts down")):
            if part in k:
                return f
        return "experts other"
    for pre, f in (("attn-dense-products", "attention products"), ("attn-dense-widen", "attention products"),
                   ("attn_row", "attention scores"), ("attn-dense-out", "attention out"),
                   ("attn-dense-finish", "attention finish"), ("tv_emb", "head")):
        if k.startswith(pre):
            return f
    return "other"


def fams(kernels, per):
    out = {}
    for x in kernels:
        a = out.setdefault(family(x["kernel"]), [0.0, 0.0])
        a[0] += x["launches"] / per
        a[1] += 1e3 * x["seconds"] / per
    return out


L4 = json.load(open(os.path.join(D, "inkrun-rows.json")))
L40 = json.load(open(L40S_ROWS))
up = json.load(open(os.path.join(D, "inkrun-census-500.json")))["upload"]
cfg = json.load(open(os.path.join(D, "config.json")))
topk = cfg["num_experts_per_tok"]
head_bytes = int(open(os.path.join(D, "head-table-bytes.txt")).read())
q8 = L4["provenance"]["attention_q8_bytes_per_token"]
assert q8 == L40["provenance"]["attention_q8_bytes_per_token"], "the two jobs read different attention bytes"
per_expert = sum(u["matrix_bytes"] / u["experts"] for u in up) / len(up)


def ctx(R, c):
    return next(x for x in R["contexts"] if x["context"] == c)


def table(card, R, c):
    C = ctx(R, c)
    f = fams(C["census"]["dseq"]["kernels"], 8)
    visits = f["experts gate/up"][0]
    eb = per_expert * topk * visits
    by = {"experts gate/up": eb * 2 / 3, "experts down": eb / 3, "head": head_bytes,
          "attention products": q8[0], "attention out": q8[1]}
    dseq = 1e3 * next(a["median_seconds"] for a in C["arms"] if a["arm"] == "dseq")
    tot = sum(v[1] for v in f.values())
    print(f"== {card}, context {c}: one-row step (rows-ab dseq, drained census of 8 steps, per step); wall {dseq:.2f} ms a step")
    print(f"   {'family':22s} {'ms':>7s} {'share':>6s} {'MB read':>8s} {'floor ms':>8s} {'gap ms':>7s} {'floor/ms':>8s}")
    fl = 0.0
    for name, (n, ms) in sorted(f.items(), key=lambda kv: -kv[1][1]):
        b = by.get(name)
        if b:
            flo = 1e3 * b / BW[card]
            fl += flo
            print(f"   {name:22s} {ms:7.3f} {100 * ms / tot:5.1f}% {b / 1e6:8.1f} {flo:8.3f} {ms - flo:7.3f} {flo / ms:8.2f}")
        else:
            print(f"   {name:22s} {ms:7.3f} {100 * ms / tot:5.1f}%")
    print(f"   {'sum of the kernels':22s} {tot:7.3f}   glue {f['glue'][1]:.3f} ms = {100 * f['glue'][1] / tot:.1f}% of the sum,"
          f" {100 * f['glue'][1] / dseq:.1f}% of the wall step")
    print(f"   floors known: {fl:.3f} ms = {100 * fl / dseq:.1f}% of the wall step")
    return dseq


def rows(card, R, c, dseq):
    C = ctx(R, c)
    arms = {a["arm"]: 1e3 * a["median_seconds"] for a in C["arms"]}
    print(f"== {card}, context {c}: wide rows pass, wall a call (median), in the card's own one-row steps, and the cost a row added")
    prev = None
    for r in (1, 2, 4, 8):
        w = arms[f"w{r}"]
        f = fams(C["census"][f"w{r}"]["kernels"], 1)
        ex = f["experts gate/up"][1] + f["experts down"][1]
        at = f["attention products"][1] + f["attention scores"][1] + f["attention out"][1]
        line = f"   w{r}  {w:6.2f} ms  {w / dseq:5.3f} steps   census: experts gate/up+down {ex:6.3f}, attention products+scores+out {at:6.3f}"
        if prev:
            pr, pw, pex, pat = prev
            d = r - pr
            line += (f"   a row from w{pr}: {(w - pw) / d:5.2f} ms = {(w - pw) / d / dseq:5.3f} steps"
                     f" (experts {(ex - pex) / d:5.2f}, attention {(at - pat) / d:5.2f})")
        print(line)
        prev = (r, w, ex, at)


for card, R in (("L4", L4), ("L40S", L40)):
    for c in (500, 2000):
        d = table(card, R, c)
        rows(card, R, c, d)
        print()
