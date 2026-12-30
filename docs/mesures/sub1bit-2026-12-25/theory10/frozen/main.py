"""sealed stages: s1 (real model), s2 (map model), s3 (cross, first 8 windows, the map's node states read back from s2's cache)."""
from frozen import *
st = sys.argv[1]; seal = (TOP / "SEAL.sha256").read_text()
for f in ("LINES.md", "PREDICT.md", "frozen.py", "main.py", "readout.py", "run.sh", "numerics.json"): assert sha(TOP / f) in seal, f"{f} not sealed"
assert sha(FZ.parent / "curv/curv.py") in seal and not (TOP / f"{st}.npz").exists(); HH = float(json.loads((TOP / "numerics.json").read_text())["h"])
def tick(m): 
    with open(TOP / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
assert sum(int(l.split()[0]) for l in (TOP / "gpu_seconds.txt").read_text().splitlines()) < dict(s1=2600, s2=3700, s3=4980)[st], "lock budget"
load_anchor("A"); W = 8 if st == "s3" else 16; X = windows("EVAL", W); A = torch.load(IT / "maps-A.pt")["A"].to(DEV); tick(f"{st} opened"); t0 = time.perf_counter(); (TOP / "cache").mkdir(exist_ok=True)
old = np.load(FZ.parent / f"curv/{dict(s1='ra12-A', s2='rm-A', s3='rk-A')[st]}.npz"); assert [str(x) for x in old["ids"]] == P12
if st in ("s1", "s2"): O = np.full((12, 4, W, NPOS, 5), np.nan); G5 = np.full((12, 4, W), np.nan); KL = np.full((12, 4, W), np.nan)
else: O = np.full((12, 4, W, NPOS, 4), np.nan)                                                    # <q_x - p, Z_y>: AA, A0, 0A, 00 with x first
for i in range(0, W, BS):
    c = with_maps(clean_pass(X[i:i + BS]), A)
    for pi, id_ in enumerate(P12):
        p = PP[id_]; q, T_ = p["q"], ctx(p)
        if st == "s1": O[pi, :, i:i + BS], G5[pi, :, i:i + BS], KL[pi, :, i:i + BS] = split_panel(c, q, T_, "real", h=HH)
        elif st == "s2":
            P = Panel(c, q, T_, "map")
            for ni, (u, v) in enumerate(NODES):
                f, Z, (fu, fv), G5[pi, ni, i:i + BS] = node_split(P, u, v, HH)
                if i < 8: torch.save((f.cpu(), Z["full"].cpu()), TOP / f"cache/{pi}_{ni}_{i}.pt")
                for w in range(BS):
                    d, qq = weight(c, w, f); O[pi, ni, i + w] = np.stack([covp(qq, fu[w] @ E.T, fv[w] @ E.T)] + [inner(d, Z[m], w) for m in ("full", "T", "F", "F2")], -1); lp = c["lp"][w]; KL[pi, ni, i + w] = float((lp.exp() * (lp - qq.log())).sum(-1).mean())
        else:
            P = Panel(c, q, T_, "k0")
            for ni, (u, v) in enumerate(NODES):
                f0, Z0, _, _ = node_split(P, u, v, HH, modes=()); fA, ZA = (x.to(DEV) for x in torch.load(TOP / f"cache/{pi}_{ni}_{i}.pt"))
                for w in range(BS): dA, d0 = weight(c, w, fA)[0], weight(c, w, f0)[0]; O[pi, ni, i + w] = np.stack([inner(dA, ZA, w), inner(dA, Z0["full"], w), inner(d0, ZA, w), inner(d0, Z0["full"], w)], -1)
        x = O[pi, :, i:i + BS].mean(2); j = 1 if st != "s3" else 3; g = np.abs(x[..., j] - old["O"][pi, :, i:i + BS, 1]).max(); say(st, id_, "windows", i + BS, "largest node-window gap of NL to curv's array", f"{g:.1e}"); assert HH != .2 or g < 1e-3
    del c; empty(); np.savez(TOP / f"{st}.partial.npz", O=O, done=i + BS)
np.savez(TOP / f"{st}.npz", ids=P12, O=O, **({} if st == "s3" else dict(g5=G5, KL=KL))); (TOP / f"{st}.partial.npz").unlink(); tick(f"{st}.npz written {sha(TOP / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
