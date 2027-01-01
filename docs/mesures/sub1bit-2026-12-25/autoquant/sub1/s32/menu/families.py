"""What each family of new levels is worth alone, by price; estimated prices unless --cells DIR. run with python -I"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent)); sys.dont_write_bytecode = True
import solve_menu as S
r = S.rows; cells = sys.argv[1] if len(sys.argv) > 1 else None
F = {"q+k 192": ["qk192"], "q+k 192 and 144": ["qk192", "qk144"], "v+o 840 to 1020": ["vo840", "vo960", "vo1020"], "q+k 576 (block 0)": ["qk576"], "MLP 2664, 3048": ["mlp2664", "mlp3048"], "every ceiling": ["vo840", "vo960", "vo1020", "qk576", "mlp2664", "mlp3048"], "all planned": None}
Q, c, _, k = S.build(only=[]); ox = S.solve(Q, c, k)[0]; g0 = {n: (p[r, k] - p[r, ox]).sum() for n, p in Q.items()}
for n, o in F.items():
    P, b, s, h = S.build(cells, cells is None, o, True); x = S.solve(P, b, h)[0]
    print(f"{n:20s} gain over HAND against S3ROB's", {m: f"{(p[r, h] - p[r, x]).sum() / g0[m] - 1:+.1%}" for m, p in P.items()}, "new cells used", int(((s[r, x] != "stored")).sum()), flush=True)
