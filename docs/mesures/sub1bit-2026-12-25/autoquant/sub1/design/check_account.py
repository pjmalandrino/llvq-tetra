"""Byte account of recipe_ch.py --channels (Qwen3-0.6B shapes), from the formulas alone. CPU, no model.
Prints the uniform HAND account, which must be 427198208, and writes options.json. Bits are *computed*."""
import json, math
from pathlib import Path
H, W, KV, QD, NB, S, GROUP, WORD, REP = 1024, 3072, 1024, 2048, 28, 3, 24, 48, 2
HAND_BITS, WEIGHTS = 427_198_208, 28 * (2048*1024 + 2*1024*1024 + 1024*2048 + 3*3072*1024)
w = lambda x: math.ceil(x / GROUP) * WORD                       # bits of the codes of one row of x values
F16 = 16
def product(n, m, r): return dict(codes=r*w(m) + n*w(r), scales=F16*(r+n), constants=64, indices=0)
def v_line(c): return dict(codes=c*w(H), scales=F16*c, constants=32, indices=KV if c < KV else 0)
def o_line(c): return dict(codes=H*w(REP*c), scales=F16*(H+REP*c), constants=32, indices=0)
def wide(n): return dict(codes=n*w(H), scales=F16*n, constants=32, indices=0)
def down(n): return dict(codes=H*w(n), scales=F16*H, constants=32, indices=12*n if n < W else 0)
def first(L, c): return (F16*(H + c) if L >= S else 0) + (F16*H if L == NB-1 else 0)
tot = lambda *d: sum(sum(x.values()) for x in d)
def qk(q, k): return tot(product(QD, H, q), product(KV, H, k))
def vo(L, c): return tot(v_line(c), o_line(c)) + F16*c*(L >= S)   # the stored value vector follows the channels
def mlp(n): return tot(wide(n), wide(n), down(n))
FIXED = sum(F16*H*(L >= S) + F16*H*(L == NB-1) for L in range(NB))
HAND = {"qk": (336, 240), "vo": 480, "mlp": 1464}
LEVELS = {"qk": [(240, 168), (336, 240), (480, 336)], "vo": [360, 480, 600, 720], "mlp": [1128, 1464, 1848, 2280]}
def cost(L, g, x): return qk(*x) if g == "qk" else vo(L, x) if g == "vo" else mlp(x)
def total(alloc): return FIXED + sum(cost(L, g, alloc[L][g]) for L in range(NB) for g in LEVELS)
if __name__ == "__main__":
    rows = {"q": product(QD, H, 336), "k": product(KV, H, 240), "v": v_line(480), "o": o_line(480),
            "gate": wide(1464), "up": wide(1464), "down": down(1464)}
    for t, r in rows.items(): print(f"{t:5s} x28 " + " ".join(f"{c} {NB*r[c]:>11d}" for c in r) + f"  sum {NB*tot(r):>11d}")
    print("first position", sum(first(L, 480) for L in range(NB)))
    T = total([HAND]*NB); print("HAND total", T, "b/w %.6f" % (T/WEIGHTS)); assert T == HAND_BITS
    print("budget at --bpw 0.973", int(.973*WEIGHTS), "left unused by HAND", int(.973*WEIGHTS) - T)
    for g, xs in LEVELS.items():
        for x in xs: print(f"{g:3s} {str(x):11s} blocks 0-2 {cost(0,g,x):>9d}  blocks 3-27 {cost(3,g,x):>9d}  against HAND {cost(3,g,x)-cost(3,g,HAND[g]):>+9d}")
    inc = [cost(L, g, x) - min(cost(L, g, y) for y in LEVELS[g]) for L in (0, 3) for g in LEVELS for x in LEVELS[g]]
    unit = math.gcd(*inc); lo = total([{g: v[0] for g, v in LEVELS.items()}]*NB); hi = total([{g: v[-1] for g, v in LEVELS.items()}]*NB)
    cells = NB*sum(map(len, LEVELS.values()))
    print("all lowest", lo, "all highest", hi, "gcd of increments", unit, "DP states", (HAND_BITS-lo)//unit + 1, "groups", 3*NB, "cells", cells)
    json.dump(dict(label="computed", cap_bits=HAND_BITS, fixed_bits=FIXED, unit_bits=unit, groups=3*NB, cells=cells, hand=HAND,
        accounting="codes 48 bits a word of 24, f16 scales, constants, indices, stored first position (S=3)",
        levels={g: [dict(level=x, hand=x == HAND[g], bits_blocks_0_2=cost(0,g,x), bits_blocks_3_27=cost(3,g,x)) for x in xs] for g, xs in LEVELS.items()}),
        open(Path(__file__).with_name("options.json"), "w"), indent=1)
