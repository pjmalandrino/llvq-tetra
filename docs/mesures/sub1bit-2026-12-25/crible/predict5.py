"""predict5.py <full map.csv> <first-restored map.csv> <out.md> <bpw>: numbers of PREDICTION-fourth-family-budgets.md."""
import csv, sys
def rd(p): return {(int(r["block"]), r["group"], r["candidate"], r["kind"]): float(r["kl"]) for r in csv.DictReader(open(p))}
a, f, out, b = rd(sys.argv[1]), rd(sys.argv[2]), sys.argv[3], sys.argv[4]
n = max(k[0] for k in a) + 1
row = lambda L, g, c: f.get((L, g, c, "coded"), a[(L, g, c, "coded")])
mlp = [row(L, "mlp", "neurons") for L in range(n)]; att = [row(L, "attn", "product") for L in range(n)]
S = sum(mlp) + sum(att); A0 = f[(0, "attn", "product", "coded")]; z = 0.94 * (S - A0)
g = lambda x: x / (1.12 + 0.18 * x); fin = g(z); big = max(mlp + att)
cands = sorted({k[2] for k in a if k[1] == "mlp" and k[3] == "coded"})
wins = sum(1 for L in range(3, n) if min(cands, key=lambda c: a[(L, "mlp", c, "coded")]) == "neurons")
ac = sorted({k[2] for k in a if k[1] == "attn" and k[3] == "coded"})
aw = sum(1 for L in range(n) if a[(L, "attn", "product", "coded")] < min(a[(L, "attn", c, "coded")] for c in ac if c != "product"))
t = f"""# Numbers of the fourth-family prediction at {b} b/w, from the map, before the zero-step run
blocks {n}; S = {S:.4f} nat (MLP {sum(mlp):.4f}, attention {sum(att):.4f}); A0 = {A0:.4f}; largest single group {big:.4f} nat ({'OUT OF DOMAIN for lines 1 and 3' if big > 0.4 else 'inside the domain'})
1. Z0 predicted {z:.4f} nat; refuted outside {0.91*z:.4f} to {1.09*z:.4f}.
2. final = Z0 / (1.12 + 0.18 Z0) within 6 %, Z0 measured. Rival: 0.72 Z0, ratio inside 0.68 to 0.77.
3. final predicted {fin:.4f} nat; refuted outside {0.88*fin:.4f} to {1.12*fin:.4f}. Rival 0.72 z = {0.72*z:.4f}.
4. read on the map: neurons win {wins} of {n-3} blocks 3 to {n-1}; products win {aw} of {n} attentions.
"""
open(out, "w").write(t); print(t)
