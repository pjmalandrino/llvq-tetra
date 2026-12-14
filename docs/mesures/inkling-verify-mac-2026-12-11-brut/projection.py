"""Projection of the chain draft route on this Mac (computed): speedup(K) = tokens per pass(K) / (c(K+1) + drafter(K)).
c from verify.json (median round ratio), drafter from drafter-cost*.json over the d1 median of d1-*.json (quotient of
medians, the two stacks cannot share a process), linear in K between the measured K = 3 and K = 7."""
import json, statistics, sys
B = sys.argv[1]
v = json.load(open(f"{B}/verify.json")); a = json.load(open(f"{B}/accept.json"))
d1 = statistics.median([c["arms"]["d1"]["ms_median"] for i in (1, 2) for c in json.load(open(f"{B}/d1-{i}.json"))["contexts"]])
dc = [json.load(open(f"{B}/drafter-cost-{i}.json"))["res"] for i in (1, 2)]
d3 = statistics.median([r["ctx500_K3"]["ms_median"] for r in dc]); d7 = statistics.median([r["ctx500_K7"]["ms_median"] for r in dc])
def drafter(K): return (d3 + (K - 3) * (d7 - d3) / 4) / d1
out = {"d1_ms": d1, "drafter_ms_K3": d3, "drafter_ms_K7": d7, "rows": []}
print(f"d1 {d1:.1f} ms, drafter K3 {d3:.1f} ms ({d3/d1:.3f} step), K7 {d7:.1f} ms ({d7/d1:.3f} step)")
for ctx in v["contexts"]:
    c = {k: x["ratio_median"] for k, x in ctx["arms"].items()}
    for kind, s in a["summary"].items():
        for K in range(1, 8):
            T = s[f"K{K}"]["tokens_per_pass_walk"][0]; dk = drafter(K); cv = c[f"v{K+1}"]
            row = {"ctx": ctx["ctx"], "kind": kind, "K": K, "tokens_per_pass": T, "c_verify": cv, "drafter_steps": dk,
                   "speedup": T / (cv + dk), "c_for_x1.2": T / 1.2 - dk, "c_for_x1.5": T / 1.5 - dk}
            out["rows"].append(row)
            print(f"ctx {ctx['ctx']:5d} {kind:9s} K{K}: T {T:.3f} c(K+1) {cv:.3f} drafter {dk:.3f} -> x{row['speedup']:.3f};"
                  f" c needed x1.2 {row['c_for_x1.2']:.2f}, x1.5 {row['c_for_x1.5']:.2f}")
json.dump(out, open(f"{B}/projection.json", "w"), indent=1)
