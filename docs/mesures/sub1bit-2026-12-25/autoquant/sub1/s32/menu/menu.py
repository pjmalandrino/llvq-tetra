"""The extended menu: levels, bits (design/check_account.py's formulas, imported), options_menu.json. CPU, no model.
usage: menu.py            writes options_menu.json (every codable candidate) and prints the bits"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; SUB = H.parents[1]; sys.path.insert(0, str(SUB / "design"))
import check_account as CA
OLD = json.loads((SUB / "design/options.json").read_text()); KINDS = ("qk", "vo", "mlp")
NEW = {"qk": [(144, 96), (192, 144), (576, 408)], "vo": [840, 960, 1020], "mlp": [2664, 3048]}
PLAN = {("qk", (192, 144)): range(1, 28), ("qk", (144, 96)): range(1, 28), ("qk", (576, 408)): [0],      # the blocks each new level is priced in
        ("vo", 840): [0, 4, 25], ("vo", 960): [0], ("vo", 1020): [0], ("mlp", 2664): [0, 2, 3, 4, 26, 27], ("mlp", 3048): [26, 27]}
LEVELS = {g: sorted([tuple(c["level"]) if g == "qk" else c["level"] for c in OLD["levels"][g]] + NEW[g]) for g in KINDS}
HAND = {g: LEVELS[g].index(CA.HAND[g]) for g in KINDS}
def bits(L, g, x): return CA.cost(L, g, x)
def options():
    lv = {g: [dict(level=x, hand=x == CA.HAND[g], new=x in NEW[g], bits_blocks_0_2=bits(0, g, x), bits_blocks_3_27=bits(3, g, x)) for x in LEVELS[g]] for g in KINDS}
    for g in KINDS:                         # the old levels keep the sealed bits
        for c in OLD["levels"][g]:
            m = next(d for d in lv[g] if d["level"] == (tuple(c["level"]) if g == "qk" else c["level"])); assert all(m[k] == c[k] for k in c if k != "level"), c
    return dict(OLD, label="computed, extended menu", cells=28 * sum(map(len, lv.values())), levels=lv)
if __name__ == "__main__":
    O = options(); (H / "options_menu.json").write_text(json.dumps(O, indent=1))
    for g in KINDS:
        for c in O["levels"][g]: print(g, c["level"], "new" if c["new"] else "", f"{c['bits_blocks_0_2']:,} {c['bits_blocks_3_27']:,}")
