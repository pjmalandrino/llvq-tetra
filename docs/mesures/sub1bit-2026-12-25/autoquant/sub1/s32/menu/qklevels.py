"""Which two q+k levels under 240/168: pairs compared on extrapolated prices (estimated), ceilings as planned. python -I"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent)); sys.dont_write_bytecode = True
import solve_menu as S; M = S.M; r = S.rows; up = (576, 408); ceil = {k: v for k, v in M.PLAN.items() if k[0] != "qk" or k[1] == up}
Q, c, _, k = S.build(only=[]); *_, own, _ = S.solve(Q, c, k); ox = S.solve(Q, c, k)[0]; g0 = {n: (p[r, k] - p[r, ox]).sum() for n, p in Q.items()}; old = [x for x in M.LEVELS["qk"] if x not in M.NEW["qk"]]
for lv in ([], [(168, 120)], [(192, 144)], [(168, 120), (120, 72)], [(168, 120), (120, 96)], [(192, 144), (144, 96)], [(192, 144), (144, 96), (96, 72)], [(192, 144), (168, 120), (144, 96), (120, 72)]):
    M.NEW["qk"] = lv + [up]; M.LEVELS["qk"] = sorted(old + M.NEW["qk"]); M.HAND["qk"] = M.LEVELS["qk"].index((336, 240)); M.PLAN.clear(); M.PLAN.update(ceil | {("qk", x): range(28) for x in lv})
    S.TAG.update({("qk", x): f"qk{x[0]}" for x in lv})
    for nm, den in (("own", None), ("old", own)):
        P, b, s, h = S.build(None, True, None, True); x = S.solve(P, b, h, den)[0]
        print(nm, lv, {m: f"{(p[r, h] - p[r, x]).sum() / g0[m] - 1:+.1%}" for m, p in P.items()}, {M.LEVELS["qk"][j][0]: int((x[::3] == j).sum()) for j in range(len(M.LEVELS["qk"]))}, flush=True)
