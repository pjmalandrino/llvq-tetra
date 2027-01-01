"""GPU seconds of energy.py one, ESTIMATED: the clock of cost.py (seconds a window-pass and group, from frozen/log/s1.log) times the exact count of passes"""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from cost import *
r = f(28) / 28; tot = np.zeros(3); n = 0
for i in ids:
    q = PPn[i]; P = sorted(tuple(sorted((q[a], q[b]))) for a, b in ("ab", "ac", "db", "dc")); tot += [56 - min(q.values()), sum(2 * (max(k for j, k in P if j == s) - s) for s in {j for j, _ in P}), sum(8 * (55 - k) for _, k in P)]; n += 1 + 2 * 2 + 32
W = 16 * 4; lg = 8 * W * 4 * 5 * 2 * 256 * 1024 * 151936 / 1e12
print(f"energy one: group evaluations a window and node summed over 8 panels (node, transport of x, pushes) {tot.astype(int).tolist()}; {8 * W} node forwards, {8 * W * 4} partial passes for x, {8 * W * 32} partial passes for the pushes (4 vectors, 2 signs, 4 pairs), = {tot.sum() * W / 56:.0f} full-forward equivalents, no backward: {tot.sum() * W * r:.0f} s; logits {lg:.0f} T flop, {lg / 2:.0f} s at a guessed 2 T flop/s; total {tot.sum() * W * r + lg / 2:.0f} s. Gate: one node, 4 windows, 6 rounds + 4 pairs of backwards + one split: about {6 * (tot.sum() * r + lg / 2 / W) / 8 * 4 / 1 * 1.5:.0f} s")
