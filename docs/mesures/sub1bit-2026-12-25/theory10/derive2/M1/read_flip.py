import numpy as np
rows = list(np.load("pairs_flip.npy", allow_pickle=True)); S = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
print("pair mean by (sign of upstream error j, sign of downstream error k); context unchanged. share of negative means, signed mean / rms")
for kd in dict.fromkeys(r["kind"] for r in rows):
    Z = [r for r in rows if r["kind"] == kd]
    for ci, c in enumerate(("total", "own", "up", "rest")): print("%-8s %-6s" % (kd, c), "  ".join("(%+d,%+d) %.2f %+.2f" % (*s, np.mean([r["r"][s][ci] < 0 for r in Z]), np.mean([r["r"][s][ci] for r in Z]) / np.sqrt(np.mean([r["r"][s][ci] ** 2 for r in Z]))) for s in S))
