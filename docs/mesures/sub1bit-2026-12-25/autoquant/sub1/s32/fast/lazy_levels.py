"""Levels measured on demand: start from a few levels, read the others on the log-log line, solve the three tables, measure what they use, repeat."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from alloc_study import *
lb, ls = np.log(np.where(ok, b, 1)), np.log(np.where(ok, S0, 1)); hi = np.where(kind == 0, 2, 3)
def fill(M):
    S = np.where(ok, S0, np.nan)
    for i in range(84):
        kp = np.flatnonzero(M[i])
        for j in range(hi[i] + 1):
            if not M[i, j]:
                lo = kp[kp < j]; up = kp[kp > j]; n = (lo[-1], up[0]) if len(lo) and len(up) else (kp[:2] if not len(lo) else kp[-2:]); f = (lb[i, j] - lb[i, n[0]]) / (lb[i, n[1]] - lb[i, n[0]]); S[i, j] = np.exp(ls[i, n[0]] + f * (ls[i, n[1]] - ls[i, n[0]]))
    return S
for name, st0 in (("q+k 0 1, v+o and MLP 0 1 3", ((0, 1), (0, 1, 3), (0, 1, 3))), ("q+k 0 1, v+o and MLP 0 2 (hand read on the line except q+k)", ((0, 1), (0, 2), (0, 2))), ("q+k 0 1, v+o and MLP 0 1", ((0, 1), (0, 1), (0, 1))), ("q+k 0 1, v+o and MLP 1 3", ((0, 1), (1, 3), (1, 3))), ("q+k 0 1, v+o 0 1 2 3, MLP 0 1 2 3", ((0, 1), (0, 1, 2, 3), (0, 1, 2, 3)))):
    M = np.zeros((84, 4), bool); [M.__setitem__((i, list(st0[kind[i]])), True) for i in range(84)]; M[:, 1] |= kind == 0; n0 = int(M.sum())
    for step in range(8):
        S = fill(M); t = tables(S); need = np.zeros_like(M); [need.__setitem__((rows, x), True) for x in t.values()]
        if step == 0: report(f"start  {name}: {n0} of 308 cells", [t])
        if not (need & ~M).any(): break
        M |= need
    c = [int((M & (kind == q)[:, None]).sum()) for q in range(3)]; report(f"  end, {step} returns, {int(M.sum())} cells (q+k, v+o, MLP {c})", [t])
