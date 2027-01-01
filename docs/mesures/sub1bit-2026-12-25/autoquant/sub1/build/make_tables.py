"""Tables for the gates: the uniform one, three non-uniform ones on levels of design/options.json, and one over the cap. CPU."""
import json, random
from pathlib import Path
H = Path(__file__).parent; O = json.loads((H.parent/"design/options.json").read_text()); V = O["levels"]
HAND = [{"q": 336, "k": 240, "c": 480, "n": 1464} for _ in range(28)]
def bits(t):
    s = O["fixed_bits"]
    for L, r in enumerate(t):
        for g, x in (("qk", [r["q"], r["k"]]), ("vo", r["c"]), ("mlp", r["n"])):
            s += next(c for c in V[g] if c["level"] == x)["bits_blocks_0_2" if L < 3 else "bits_blocks_3_27"]
    return s
def draw(seed):
    rng = random.Random(seed)
    while True:
        t = [dict(zip("qkcn", (*rng.choice(V["qk"])["level"], rng.choice(V["vo"])["level"], rng.choice(V["mlp"])["level"]))) for _ in range(28)]
        if O["cap_bits"] - 30_000_000 < bits(t) <= O["cap_bits"]: return t
low = lambda: {"q": 240, "k": 168, "c": 360, "n": 1128}
edge = [dict(r) for r in HAND]
for L in (0, 1, 27): edge[L]["n"] = 1848
for L in (10, 11, 12, 13): edge[L]["n"] = 1128
edge[2]["c"], edge[20]["q"], edge[20]["k"], edge[21]["q"], edge[21]["k"] = 720, 480, 336, 240, 168
edge[5]["c"] = edge[6]["c"] = edge[7]["c"] = 360
over = [dict(r) for r in HAND]; over[9]["c"] = 600
T = dict(uniform=HAND, nu_edge=edge, nu_draw1=draw(1), nu_draw2=draw(2), over=over)
(H/"tables").mkdir(exist_ok=True)
for n, t in T.items(): (H/f"tables/{n}.json").write_text(json.dumps(t, indent=0)); print(n, bits(t))
(H/"tables/expected.json").write_text(json.dumps({n: bits(t) for n, t in T.items()}))
