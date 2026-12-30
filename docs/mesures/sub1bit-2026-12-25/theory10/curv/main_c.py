"""sealed stages: rb-A rb-C rb-B ra12-A rm-A ra20-A rc-C rc-B re-A rd-A rw-A. EVAL = yesterday's validation chunks 64-95. Output <stage>.npz"""
from path import *
st = sys.argv[1]; stage, ANC = st.split("-"); seal = (TOP / "SEAL.sha256").read_text() + (TOP / "SEAL-ADDENDUM-2.sha256").read_text(); NUM = json.loads((TOP / "numerics.json").read_text()); H_ = float(NUM["h"]); NQ_ = int(NUM["nq"])
for f in ("LINES.md", "PREDICT.md", "curv.py", "path.py", "main_c.py", "sets.json", "numerics.json", "run.sh"): assert sha(TOP / f) in seal, f"{f} not sealed"
assert not (TOP / f"{st}.npz").exists()
used = sum(int(l.split()[0]) for l in (TOP / "gpu_seconds.txt").read_text().splitlines()); assert used < (10200), f"lock budget: {used} s used"
load_anchor(ANC); SETS = json.loads((TOP / "sets.json").read_text()); PP = {p["id"]: p for p in PAN["panels"]}; X = torch.from_numpy(lot("EVAL")).to(DEV); clock(f"{st} opened"); t0 = time.perf_counter()
def tm(T_, q, s=1.): return {k: s for k in range(1, N)} | dict.fromkeys(T_, 0) | {q[x]: s for x in "abcd"}
def ctx(p): return [g for g in p["alloc"]["ab"] if g not in p["q"].values()]
def nodes_s(c, q, tmap, path, dirs, s, h):
    X_ = GL[NQ_][0]; out = np.zeros((NQ_ ** 2, c["B"], 5)); S = [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for i, (u, v) in enumerate((u, v) for u in X_ for v in X_):
        f = stream(c, tmap, [{k: s * t for k, t in pt(q, u + h * x, v + h * y).items()} for x, y in S], path)
        fu = (f[1] + f[2] - f[3] - f[4]) / (4 * h); fv = (f[1] - f[2] + f[3] - f[4]) / (4 * h); fuv = (f[1] - f[2] - f[3] + f[4]) / (4 * h * h)
        for w in range(c["B"]): out[i, w] = split(c, w, f[0, w], fu[w], fv[w], fuv[w], (dirs[0][w] @ E.T, dirs[1][w] @ E.T))
    return out
def run(panels, W, path, s=1., do=("corner", "nodes"), h=H_):
    """panels: list of (id, q, T). returns corners panel x 4 x window x 3, nodes panel x nq^2 x window x 5, a0 panel x window (all derivatives with respect to u, v, so they carry s^2)"""
    K = np.full((len(panels), 4, W, 3), np.nan); O = np.full((len(panels), NQ_ ** 2, W, 5), np.nan); A = np.full((len(panels), W), np.nan)
    for i in range(0, W, BS):
        c = clean_pass(X[i:i + BS]); dirs = {}; n_ = c["B"]
        if path == "m": add_map(c, torch.load(IT / "maps-A.pt")["A"].to(DEV) * (0. if stage == "rk" else 1.))
        for pi, (id_, q, T_) in enumerate(panels):
            key_ = tuple(q.values()); t_ = tm(T_, q, s)
            if "corner" in do: f = stream(c, t_, [dict(zip((q["a"], q["b"], q["c"], q["d"]), [s * x for x in y])) for y in CORNERS], path); K[pi, :, i:i + n_] = np.stack([kl3(c, f[j]) for j in range(4)])
            if "a0" in do or "nodes" in do:
                if key_ not in dirs: dirs[key_] = intact_dirs(c, q, "w" if path == "w" else "o")
                dr = tuple(s * x for x in dirs[key_]); A[pi, i:i + n_] = a0(c, dr)
            if "nodes" in do: O[pi, :, i:i + n_] = nodes_s(c, q, t_, path, dr, s, h)
        del c, dirs; empty(); say(st, path, f"s {s}", "windows", i + n_, "of", W)
    return K, O, A
L = lambda ids_: [(i, PP[i]["q"], ctx(PP[i])) for i in ids_]
if stage == "rb":
    if ANC == "C":
        c = clean_pass(torch.from_numpy(lot("CHECK")[:4]).to(DEV)); h = c["H"][1]
        for k in range(1, N): h = fix0(h + raw(cod, k, h), c["c0"][k + 1])
        g_ = np.abs(kl3(c, org.norm(h)[:, ix])[:, 0] - np.load(RR / "theory10/mask/windows/run_q_neurons.npz")["joint"].reshape(32, -1)[:4, 0]).max(); say("1.0 b/w container against the stored run, 4 windows, gap", g_); assert g_ < 1e-3
    R_ = {}
    for path in "ow":
        o = []
        for i in range(0, 16, BS): c = clean_pass(X[i:i + BS]); o.append(second(c, states(c, path))); del c; empty(); say(st, path, i + BS)
        R_[path] = np.concatenate(o)
    np.savez(TOP / f"{st}.npz", **R_)
elif stage == "rd":
    R_ = {"ids": SETS["S6"], "ids12": SETS["beyond"]}
    R_["K0.125"], _, R_["A12"] = run(L(SETS["beyond"]), 16, "o", .125, ("corner", "a0"))
    for s in (.25, .5): R_[f"K{s}"], R_[f"O{s}"], R_[f"A{s}"] = run(L(SETS["S6"]), 16, "o", s)
    R_["K0.75"] = run(L(SETS["S6"]), 16, "o", .75, ("corner",))[0]
    np.savez(TOP / f"{st}.npz", **R_)
else:
    P_, W, path, do = {"ra12": (L(SETS["beyond"]), 32, "o", ("corner", "nodes")), "ra20": (L(SETS["others"]), 8, "o", ("corner", "nodes")), "rm": (L(SETS["beyond"]), 16, "m", ("corner", "nodes")), "rk": (L(SETS["beyond"]), 8, "m", ("corner", "nodes")), "rc": (L(SETS["S8"]), 16, "o", ("corner", "nodes")),
                       "rw": (L(SETS["W1"]), 8, "w", ("corner", "nodes")), "re": ([(c["id"], c["q"], c["T"]) for c in SETS["RE"]], 32, "o", ("corner",))}[stage]
    K, O, A = run(P_, W, path, do=do); np.savez(TOP / f"{st}.npz", ids=[p[0] for p in P_], K=K, O=O, A=A)
clock(f"{st}.npz written {sha(TOP / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
