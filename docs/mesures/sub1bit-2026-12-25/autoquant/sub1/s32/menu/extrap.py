"""How good is the extrapolator on levels already measured: predicts an end level from the two next ones. stored prices only"""
import numpy as np, solve_menu as S; M = S.M; P = S.old()
for g, x, near in [("qk",(240,168),[(336,240),(480,336)]),("qk",(480,336),[(336,240),(240,168)]),("vo",360,[480,600]),("vo",720,[600,480]),("mlp",1128,[1464,1848]),("mlp",2280,[1848,1464])]:
    r = np.array([S.extrapolate(P, L, g, x, near) / P[L, g, x][0] for L in range(28)]); print(f"{g} {x} predicted / measured: median {np.median(r):.3f} range {r.min():.3f} to {r.max():.3f}")
