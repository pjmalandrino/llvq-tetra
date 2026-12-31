"""CPU dry check of energy.py on dry.py's tiny random Qwen3 (toy, no real weights, no text). usage: dry_energy.py checks | main"""
import sys; STAGE_KEEP = STAGE = sys.argv[1]; sys.argv[1] = "none"; from dry import *; import curv as _cv, energy; from energy import *; energy.empty = lambda: None; ei = {n: i for i, n in enumerate(ECOL)}; fl = lambda x: (1e6 * np.asarray(x)).round(3).tolist()
rms = lambda a, b: float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))
if STAGE == "checks":
    c = clean_pass(X); u, v = NODES[1]
    say("SIGN CODE, fitted A"); G = energy.gate(c, "q13s", A, s); assert max(G.values()) < .10
    q, T_ = PP["q13s"]["q"], ctx(PP["q13s"]); nd = Node(c, q, T_, u, v); a0 = energies(nd, A)[0]; old = energy.fix0; bad = lambda f: max(gap(f[..., ei[n]], a0[..., ei[n]]) for n in ("XE", "FE"))
    energy.legs, keep = (lambda n, j, ks, eta: {k: (x + f, f, e) for k, (x, f, e) in keep(n, j, ks, eta).items()}), energy.legs; say("planted bug, k's own jump left in x: XE, FE move by", f"{bad(energies(nd, A)[0]):.2f}"); energy.legs = keep
    st = {k: nd.g[k] for k in nd.g}; nd.g = st | {max(q.values()): 0.}; say("planted bug, the last gated group at gate 0 in the transports after k: moves by", f"{bad(energies(nd, A)[0]):.2f}"); nd.g = st
    a = .05; W0 = {(l, t): cod.layers[l].get_submodule(p_).weight.data.clone() for l in range(28) for t, p_ in PATHS.items()}
    for l in range(28):
        for p_ in PATHS.values(): cod.layers[l].get_submodule(p_).weight.data = org.layers[l].get_submodule(p_).weight.data.clone()
    for nm, sg in (("contraction", -1), ("expansion", 1)):
        for k in range(1, N): t = "o" if k % 2 == 0 else "down"; cod.layers[k // 2].get_submodule(PATHS[t]).weight.data = (1 + sg * a) * org.layers[k // 2].get_submodule(PATHS[t]).weight.data
        for id_ in ("q13s", "q08s"):
            q, T_ = PP[id_]["q"], ctx(PP[id_]); nd = Node(c, q, T_, u, v); I = torch.stack([sg * a * torch.eye(D)] * 55); Y, g = energies(nd, I, 1.); y = lambda n: Y[..., ei[n]]; S = square(nd, 1.); prs = pairs_of(q); sq = np.stack([S[p] for p in prs]); Yp = pair_rows(nd, operators(q.values(), I, torch.full((55,), sg * a)), 1.)[0][..., COL.index("E_up")]; lin = g[:, None] * (y("XE") + y("FE"))
            r = dict(FE_is_bFF=rms(y("FE"), sg * a * y("FF")), XE_is_bXF=rms(y("XE"), sg * a * y("XF")), AFE_is_bFF=rms(y("AFE"), sg * a * y("FF")), polarised=rms(lin, sg * a / 2 * g[:, None] * ((y("XX") + 2 * y("XF") + y("FF")) - y("XX") + y("FF"))), gFE_is_square=rms(g[:, None] * y("FE"), sq[..., 0]), UP_is_square_plus_align=rms(lin, sq.sum(-1)), UP_against_E_up=rms(lin, Yp)); say("PLANTED", nm, id_, prs, "rms gaps", {k: f"{x:.1e}" for k, x in r.items()})
            rho = -y("XF").sum(1) / y("FF").sum(1); say("   rho a pair", rho.round(3).tolist(), "|Jx|/|x|", np.sqrt(y("FF").sum(1) / y("XX").sum(1)).round(3).tolist(), "linearised UP (1e-6)", fl(lin.mean(1)), "E_up", fl(Yp.mean(1))); assert max(x for k, x in r.items() if k != "UP_against_E_up") < .02 and r["UP_against_E_up"] < .10 and ((lin.sum(1) * sg > 0) == (rho < 1)).all()
    say("ALL CHECKS PASS")
else:
    import tempfile, shutil; tmp = Path(tempfile.mkdtemp())
    def refused():
        try: check_energy_seal(tmp); return "accepted"
        except SystemExit as e: return "REFUSED: " + str(e)
    say("real folder:", end_ := (lambda: refused())()); [shutil.copy(PD / f, tmp / f) for f in EHERE if f != "ENERGY-LINES.md"]; (tmp / "ENERGY-LINES.md").write_text("x"); (tmp / "ENERGY-SEAL.sha256").write_text("\n".join([f"{sha(tmp / f)}  {f}" for f in EHERE] + [f"{sha(f)}  {f}" for f in OUTSIDE])); say("complete seal:", refused()); (tmp / "swap.py").write_text("x"); say("swap.py changed:", refused())
    toks = np.random.default_rng(0).integers(0, 211, (40, 2048)); ch = [3, 5, 7, 9, 11, 13, 15, 17]; lot = dict(split="train", chunks=ch, sha256=hashlib.sha256(toks[np.array(ch)][:, :T].astype(np.int64).tobytes()).hexdigest()); (tmp / "lot.json").write_text(json.dumps(lot)); energy.OUT = _cv.TOP = tmp; energy.NW = 8; energy.sb = types.SimpleNamespace(grid=lambda a, n: toks); energy.ids = lambda sp: None; energy.load_anchor = lambda a: None; energy.windows = lambda n, w: FITX[:w]; energy.read_lot = lambda g, p_, nw: read_lot(g, tmp / "lot.json", nw)
    energy.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")}); energy.torch.load = lambda f: dict(A=A, s=s); swap.Q8 = ["q12s", "q07s"]
    try: energy.main("one"); say("stage one without a gate pass: ACCEPTED (wrong)")
    except (FileNotFoundError, AssertionError): say("stage one without a gate pass: refused")
    energy.main("gate"); energy.main("one"); z = np.load(tmp / "energy.npz"); full = z["Y"].copy(); say({k: z[k].shape for k in z.files}, "NaN", int(np.isnan(z["Y"]).sum())); Y = full.copy(); Y[:, :, :, 4:] = np.nan; np.savez(tmp / "energy.partial.npz", done=4, Y=Y, g=z["g"]); (tmp / "energy.npz").unlink(); energy.main("one"); say("restart at window 4 gives the same file:", bool((np.load(tmp / "energy.npz")["Y"] == full).all())); import read_energy; read_energy.read(np.load(tmp / "energy.npz")); shutil.rmtree(tmp)
