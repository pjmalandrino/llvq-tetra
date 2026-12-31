"""Confirmation of ../S/ on new windows, two other structures of the coder's size, plain and with answers scaled to the size of CUT's, and the interaction before and after the head. .5 b/w container. Definitions: SPEC.md. Forward passes only.
usage (under the GPU lock, through run_v.sh):  confirm.py build   (the builder's float pass on its own 32 calibration windows: no lot, no fit window, no loss. Writes w/parts/ and build.json)
                                               confirm.py gate    (after build; 2 train windows outside every lot: identities, sizes, times, never a loss, a distance nor J)
                                               confirm.py fit     (after the seal: the 8 train windows of ../G/fit_lot.json, writes fit.npz)
                                               confirm.py run     (after fit: the 16 train windows of lot2.json, writes confirm.npz)
../S/structure.py, ../S/build_float.py, ../H/derived.py and what they import are used unchanged; nothing is written in their folders."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "4"          # as ../S/build_float.py, before numpy
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
import json, subprocess, time, copy, hashlib, inspect, shutil
from pathlib import Path
VD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/V"); D2 = VD.parent; SD = D2 / "S"; sys.path[:0] = [str(VD), str(SD)]
import numpy as np, torch, structure as st, derived as dv, gain, fixed; from structure import answer, standin, recon, gram, div; from derived import members, real, probe, direction, CONF; from fixed import sha; from gain import no_term, logq, metrics
HERE = ("LINES.md", "SPEC.md", "confirm.py", "read_confirm.py", "run_v.sh", "draw_lot2.py", "lot2.json", "build.json", "gate.pass"); SFILES = tuple(SD / f for f in ("structure.py", "build_float.py", "build.json")); OUTSIDE = SFILES + (SD / "fit.npz",) + st.CHAIN
CODE = lambda: "".join(sha(p) for p in (VD / "confirm.py", VD / "lot2.json", VD / "build.json") + SFILES + st.CHAIN)
def check_seal():
    for f in ("LINES.md", "SEAL.sha256"):
        if not (VD / f).exists(): raise SystemExit(f"NOT SEALED: {f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (VD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in [VD / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == VD else str(f)
        if not f.exists() or seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent, absent from SEAL.sha256, or changed")
    if json.loads((VD / "gate.pass").read_text())["code"] != CODE(): raise SystemExit("the gate has not passed on this code")

# ---- the random structures: one draw a block and a matrix, fixed by SEED
SEED = 20261231; ATT = "qkvo"; ALT = ("perm", "next")
def perm_neurons(l, width, n): return np.sort(np.random.default_rng([SEED, l, 0]).choice(width, n, replace=False))
def perm_basis(l, t, n, r):
    """n x r, orthonormal columns: the span of r Gaussian vectors is a uniform random subspace of the output space R^n"""
    return np.linalg.qr(np.random.default_rng([SEED, l, 1 + ATT.index(t)]).standard_normal((n, r)))[0]

# ---- stage build: the builder's own float pass, once more, to get its score of the neurons and its decomposition of the attention matrices
def builder(b):
    ca, fd = b.ca, b.fd; rel, num, f32 = b.rel, b.num, b.f32
    class Alt(b.Float):
        """b.Float runs the builder's own Map and forms the parts of ../S/; it is not changed. Added: the alternatives, in the same coordinates"""
        parts = VD / "w/parts"; old = SD / "w/parts"; rebuild = (); proj = ()
        def write(s, L): pass                                                     # b.Float writes the parts of ../S/ here: they exist already, and are compared instead
        def mlp(s, L, S, Ys, V, Yv, f, want):
            block = s.model.layers[L]; W = num(block.get_submodule(ca.ch.PATHS["down"]).weight); e = 0                                  # the score, as Map.mlp computes it
            for h, y in zip(S, Ys):
                x = block.post_attention_layernorm(h + block.self_attn(hidden_states=block.input_layernorm(h), attention_mask=None, position_embeddings=s.pe)[0])[0]
                e = e + (s.last_input(block, "mlp", x, {}) * y[0].square().sum(-1, keepdim=True).rsqrt())[1:].square().mean(0)
            s.score = e.cpu().double().numpy() * np.square(W).sum(0); super().mlp(L, S, Ys, V, Yv, f, want)
        def save(s, L): assert all(bool(torch.isfinite(t).all()) for t in s.alt.values()); s.parts.mkdir(parents=True, exist_ok=True); b.save_file(s.alt, str(s.parts / f"{L:02d}.safetensors"))
        def read(s, L, group, V, Yv, final, built):
            super().read(L, group, V, Yv, final, built); old = b.load_file(str(s.old / f"{L:02d}.safetensors"))
            if group == "mlp":
                I = s.part["I"].numpy(); n = len(I); o = np.argsort(-s.score, kind="stable"); alt = dict(perm=perm_neurons(L, len(o), n), next=np.sort(o[n:2 * n])); assert len(alt["next"]) == n
                s.note("MLP: neurons of S/w/parts not found here, or the reverse, worst block", len(set(I) ^ set(old["I"].numpy())), .5); s.note("MLP: the first neurons by the score computed here are not the coder's, worst block", len(set(o[:n]) ^ set(I)), .5); s.note("MLP: down of REFIT against S/w/parts, relative, worst block", rel(s.part["down"], old["down"]), 1e-6)
                s.alt = {f"I_{a}": torch.from_numpy(i.astype(np.int64)) for a, i in alt.items()} | dict(share_mlp=torch.tensor([s.score[i].sum() / s.score.sum() for i in (I, *alt.values())])); return s.save(L) if not L else None
            for t, u in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "o_cut")): s.note(f"attention: {t} of CUT against S/w/parts, relative, worst block", rel(s.part[u], old[u]), 1e-6)
            mod = lambda t: num(s.model.layers[L].get_submodule(ca.ch.PATHS[t]).weight); A, d, G, _ = b._keep.last; hs = s.heads; ev, U = torch.linalg.eigh(G); M, Mi = ((U * ev.sqrt()[:, None]) @ U.mT).numpy(), ((U / ev.sqrt()[:, None]) @ U.mT).numpy()
            w = {t: np.sqrt(d[t] / d[t].mean())[:, None] for t in "qk"}; C, o1 = s.solve[0]; gv = lambda g, x: np.einsum("gij,gjb->gib", g, x.reshape(hs.nk, hs.hd, -1)).reshape(hs.shape["v"]); go = lambda x: np.einsum("aghi,gij->aghj", x.reshape(-1, hs.nk, hs.rep, hs.hd), M).reshape(hs.shape["o"])
            X = dict(q=w["q"] * mod("q"), k=w["k"] * mod("k"), v=gv(M, mod("v")), o=o1); Z = dict(q=A["q"], k=A["k"], v=A["v"], o=C); back = dict(q=lambda x: x / w["q"], k=lambda x: x / w["k"], v=lambda x: gv(Mi, x), o=go); share = []         # the coder's coordinates, its metrics, the way back
            for t in ATT:
                r = s.ranks[t]; mat = ca.sb.KeepMat(X[t], fd.GroupCtx(Z[t], Z[t], (0,)), (t,)); P = mat.spectrum()[0]; assert P.shape[1] >= 2 * r; Hd = mat.ctx.Hd
                pr = lambda Q: Q @ (Q.T @ X[t]); y = dict(cut=pr(P[:, :r]), perm=pr(perm_basis(L, t, len(P), r)), next=pr(P[:, r:2 * r])); e = lambda x: float(np.sum((x @ Hd) * x)); share.append([e(x) / e(X[t]) for x in y.values()])
                s.note(f"attention: {t}, the projection on directions 1 to r of the decomposition used here, against CUT, relative, worst block", rel(back[t](y["cut"]), s.part["o_cut" if t == "o" else t]), 1e-5); s.note("attention: directions 1 to 2r orthonormal, largest gap", np.abs(P[:, :2 * r].T @ P[:, :2 * r] - np.eye(2 * r)).max(), 1e-6)
                s.note("attention: the way back gives the original matrix, relative, worst", rel(back[t](X[t]), mod(t)), 1e-6); s.alt |= {f"{t}_{a}": f32(back[t](y[a])) for a in ALT}
            s.alt["share_att"] = torch.tensor(share); s.save(L)
    return Alt
BUILDER = lambda: hashlib.sha256("".join(inspect.getsource(f) for f in (perm_neurons, perm_basis, builder, do_build)).encode()).hexdigest()          # a later edit of the networks does not void the build
def do_build():
    import build_float as b; out = VD / "build.json"; assert not out.exists(), f"{out} exists"; t0 = time.perf_counter(); torch.set_num_threads(4); js = json.loads((SD / "build.json").read_text()); assert all(sha(SD / "w/parts" / f) == h for f, h in js["parts"].items()), "S/w/parts changed"
    a = b.ca.parse_args(["--model", b.ID, "--revision", b.REV, "--device", "mps", "--threads", "4", "--cache", str(b.RUNS / "cache"), "--calib", "32", "--kl-windows", "2", "--bpw", "0.5", "--candidates", "product,neurons", "--out", str(VD / "w"), "--tag", "float"])      # the line of ../S/build_float.py
    cal = js["calibration_chunks"]; assert not set(cal) & set(json.loads((VD / "lot2.json").read_text())["chunks"]); m = builder(b)(a); m.res = {}
    try:
        mine, theirs = (json.loads((d / "run.json").read_text()) for d in (m.out, b.CON)); assert mine == theirs, "the builder's settings are not those of the container"
        m.run(); assert len(list(m.parts.glob("*.safetensors"))) == 28
    finally: shutil.rmtree(m.tmp, ignore_errors=True)
    bad = [k for k, x in m.res.items() if not all(v < tol for v, tol in x)]; lines = [("FAIL" if k in bad else "ok  ") + f" {k}: {max(v for v, _ in x):.2e} (tolerance {x[0][1]:.0e})" for k, x in m.res.items()]
    for x in lines: print("build", x, flush=True)
    print("BUILD", "FAIL" if bad else "PASS", flush=True)
    if bad: raise SystemExit(1)
    out.write_text(json.dumps(dict(code=b.CODE(), builder=BUILDER(), s_build=sha(SD / "build.json"), ranks=m.ranks, cut_gap=max(v for k, x in m.res.items() if "S/w/parts, relative" in k for v, _ in x), parts={p.name: sha(p) for p in sorted(m.parts.glob("*.safetensors"))}, seed=SEED, checks=lines, seconds=round(time.perf_counter() - t0)), indent=1))

# ---- the networks. Group kinds: 0 = F original, 1 = Q coded, 2 = CUT, 3 = CUT_perm, 4 = CUT_next
NETS = ("REAL", "FS", "CUT", "RECON", "CUT_perm", "CUT_next", "CUT_perm_s", "CUT_next_s"); KIND = ("F", "Q", "CUT", "CUT_perm", "CUT_next"); STAND = KIND[2:]; NK = len(KIND); PROBES = st.PROBES; TOL = 1e-5; TOLG = 1e-3     # nat; gain
def nets(net, H, src, val, on, c=None):
    """the last streams, in the order of NETS. REAL and FS are the functions of ../H/derived.py. c: 2 x N, the factors of CUT_perm_s and CUT_next_s; without c the last two are not formed"""
    yield real(net, H, on); yield dv.forward(net, H, src, no_term, on); yield answer(net, H, *standin(net, val, 2), on); yield answer(net, H, *recon(net, val), on)
    for j in (3, 4): yield answer(net, H, *standin(net, val, j), on)
    if c is not None:
        for j in (3, 4): yield answer(net, H, *standin(net, val, j, c[j - 3] - 1), on)          # ../S/structure.py multiplies by 1 + g
def measure(net, H, val, H2, w):
    """-> PROBES x N x 5 x 5: ../S/structure.py's sums, with the two new kinds. Same probes, same seeds; first position left out"""
    S = np.zeros((len(PROBES), net.N, NK, NK))
    for k in range(1, net.N):
        S[0, k] = gram(net, [val[j][k] for j in range(NK)])
        for i, kind in enumerate(("ISO", "NAT")): h = H[k] + probe(net, k, H[k], direction(kind, k, H, H2, w), .5); S[1 + i, k] = gram(net, [net.raw(j, k, h) - val[j][k] for j in range(NK)])
    return S
def gains(S): """<dR - dF, dF> / <dF, dF> for Q and the three stand-ins"""; return div(S[..., 1:, 0], S[..., 0, 0][..., None]) - 1
def size(S): """|dR| / |dF|, same order"""; d = np.diagonal(S, axis1=-2, axis2=-1); return np.sqrt(div(d[..., 1:], d[..., :1]))
def match(S):
    """c_k = |dCUT| / |dR| for CUT_perm and CUT_next, under each probe: PROBES x 2 x N. 1 for group 1 (its input is clean in every network) and for the unused group 0"""
    d = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1)); c = np.moveaxis(div(np.repeat(d[..., 2:3], 2, -1), d[..., 3:]), -1, -2).copy(); c[..., :2] = 1; return c
NAT = PROBES.index("NAT_0.5"); ISO = PROBES.index("ISO_0.5")
PC = ("Ladd", "klRadd", "defect", "num", "den"); FOUR = ("REAL", "FS", "CUT", "RECON")
def addition(net, c, f, step=64):
    """f: network -> scored normed states, NPOS x D. Logits z = f E^T are formed `step` positions at a time and dropped. z_add = z_CUT + z_RECON - z_FS.
    -> the five arrays of PC a position; KL(original || X) of the four networks by the same slices, for the check"""
    kl, cen = lambda a, b: (a.exp() * (a - b)).sum(-1), lambda x: x - x.mean(-1, keepdim=True); A, B = [], []
    for s in range(0, len(f["REAL"]), step):
        z = {v: f[v][s:s + step] @ net.E.T for v in FOUR}; add = z["CUT"] + z["RECON"] - z["FS"]; lp, la, lr = c["lp"][0][s:s + step], add.log_softmax(-1), z["REAL"].log_softmax(-1); n, d = cen(add - z["REAL"]).norm(dim=-1), cen(z["FS"] - z["REAL"]).norm(dim=-1)
        A.append(torch.stack([kl(lp, la), kl(lr, la), n / d, n, d]).cpu().double()); B.append(torch.stack([kl(lp, z[v].log_softmax(-1)) for v in FOUR]).cpu().double()); del z, add
    return torch.cat(A, 1).numpy(), torch.cat(B, 1).numpy()
def split(L, Ladd): """L: REAL, FS, CUT, RECON on the first axis. -> J, its part after the head, its part before the head"""; return (L[2] - L[0]) - (L[1] - L[3]), L[2] + L[3] - L[1] - Ladd, Ladd - L[0]

# ---- the real model
def load():
    global L; L = st.load(); st.L = L; return L
def attach(ps, pv):
    """CUT is built by ../S/structure.py from ../S/w/parts. The two others: the original's blocks with other weights"""
    global CUT, PERM, NEXT; st.attach(ps); CUT = st.CUT; del st.REF; PERM, NEXT = (st.types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)) for _ in ALT)
    for l, p in pv.items():
        o = lambda t: L.org.layers[l].get_submodule(L.PATHS[t]).weight.data
        for M, a in ((PERM, "perm"), (NEXT, "next")):
            put = lambda t, x: setattr(M.layers[l].get_submodule(L.PATHS[t]).weight, "data", x); I = p[f"I_{a}"].to(L.DEV)
            for t in ("gate", "up"): x = torch.zeros_like(o(t)); x[I] = o(t)[I]; put(t, x)
            x = torch.zeros_like(o("down")); x[:, I] = o("down")[:, I]; put("down", x)
            if l: [put(t, p[f"{t}_{a}"].to(L.DEV)) for t in ATT]
def parts():
    from safetensors.torch import load_file; ps, js = st.parts(); j = json.loads((VD / "build.json").read_text()); d = VD / "w/parts"; assert j["builder"] == BUILDER() and all(sha(f) == h for f, h in j["code"].items()), "the builder's code changed since the build"; assert j["s_build"] == sha(SD / "build.json")
    assert len(j["parts"]) == 28 and all(sha(d / f) == h for f, h in j["parts"].items()), "w/parts changed since the build"; return ps, {int(f[:2]): load_file(str(d / f)) for f in j["parts"]}, j
def note(m):
    with open(VD / "clock.txt", "a") as f: f.write(f"{subprocess.run(['date'], capture_output=True, text=True).stdout.strip()} {m}\n")
def empty():
    if L.DEV == "mps": L.empty()
def setup(X):
    c, net, src, oH = gain.setup(X); H = c["H"]; net.M = (L.org, L.cod, CUT, PERM, NEXT); return c, net, src, {0: oH} | {j: {k: net.raw(j, k, H[k]) for k in range(1, net.N)} for j in range(1, NK)}
def lot2_windows():
    rec = json.loads((VD / "lot2.json").read_text()); other = {c for f in (D2 / "N/lot.json", D2 / "G/fit_lot.json") for c in json.loads(f.read_text())["chunks"]} | set(json.loads((SD / "build.json").read_text())["calibration_chunks"]) | set(json.loads((L.IT / "lots.json").read_text())["FIT"]["chunks"]); assert rec["split"] == "train" and len(set(rec["chunks"])) == 16 and not set(rec["chunks"]) & other
    x = L.sb.grid(L.ids("train"), 2048)[np.array(rec["chunks"])][:, :L.T].astype(np.int64); assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"], "lot2 changed"; return x
def sizes(ranks):
    """what each stand-in keeps, read on the weights in use. -> neurons a block (-1: gate, up and down disagree), 3 x 28; singular value r + 1 over value r, 3 x 27 x 4"""
    w = lambda M, l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data; n = np.zeros((3, 28)); q = np.zeros((3, 27, 4))
    for i, M in enumerate((CUT, PERM, NEXT)):
        for l in range(28):
            a, b, d = (w(M, l, "gate") != 0).any(1), (w(M, l, "up") != 0).any(1), (w(M, l, "down") != 0).any(0); n[i, l] = int(a.sum()) if bool((a == b).all() and (a == d).all()) else -1
            if l:
                for u, t in enumerate(ATT): s = st.spectrum(w(M, l, t), ranks[t]); q[i, l - 1, u] = s[ranks[t]] / s[ranks[t] - 1]
    return n, q
def structure(ps, pv, ranks):
    """gaps and counts only"""
    G = {}; w = lambda M, l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data; n, q = sizes(ranks); want = np.array([len(p["I"]) for _, p in sorted(ps.items())]); say = L.say; say("sizes: neurons a block", sorted(set(n.ravel().astype(int).tolist())), "ranks", ranks); bad = bads = over = 0; a, z, o = [], [], []
    G["MLP: blocks where CUT, CUT_perm or CUT_next does not keep the coder's number of neurons, the same in gate, up and down"] = (float((n != want).sum()), .5); G["attention, 27 blocks, three stand-ins: singular value r + 1 over value r, worst of 324"] = (float(q.max()), 1e-2)
    for l, p in pv.items():
        I = {CUT_: set(x.tolist()) for CUT_, x in (("cut", ps[l]["I"]), ("perm", p["I_perm"]), ("next", p["I_next"]))}; bad += int(I["cut"] != set(torch.nonzero((w(L.cod, l, "gate") != 0).any(1))[:, 0].tolist())); over += len(I["cut"] & I["next"]); bads += int(I["perm"] != set(perm_neurons(l, len(w(L.org, l, "gate")), len(I["cut"])).tolist()))
        for M, i in ((CUT, "cut"), (PERM, "perm"), (NEXT, "next")):
            keep = torch.zeros(len(w(L.org, l, "gate")), dtype=torch.bool, device=L.DEV); keep[torch.tensor(sorted(I[i]), device=L.DEV)] = True
            for t in ("gate", "up", "down"): x, y = (w(N_, l, t) if t != "down" else w(N_, l, t).T for N_ in (M, L.org)); a.append(float((x[keep] - y[keep]).abs().max())); z.append(float(x[~keep].abs().max()))
        if l: Q = perm_basis(l, "o", len(w(L.org, l, "o")), ranks["o"]); y = w(L.org, l, "o").cpu().double().numpy(); o.append(float(np.linalg.norm(w(PERM, l, "o").cpu().double().numpy() - Q @ (Q.T @ y)) / np.linalg.norm(Q.T @ y)))
    G["MLP: blocks where CUT keeps other neurons than the coded model"] = (float(bad), .5); G["MLP: neurons common to CUT and CUT_next, 28 blocks"] = (float(over), .5); G["MLP: blocks where CUT_perm is not the draw of the seed"] = (float(bads), .5); G["MLP: kept weights of the three against the original's, largest difference"] = (max(a), 1e-30); G["MLP: removed weights of the three, largest value"] = (max(z), 1e-30); G["attention: o of CUT_perm against Q Q^T of the original o, relative, worst block"] = (max(o), 1e-5); return G
def gate(X, X2, ps, pv, ranks, cut_gap):
    """gaps between two routes to one number, never the number. Every network is computed, none of its losses, distances or J is printed or saved. -> checks, notes"""
    say = L.say; t0 = time.perf_counter(); G = structure(ps, pv, ranks); G["CUT rebuilt by the builder against S/w/parts, relative, worst"] = (float(cut_gap), 1e-6); say("structure", f"{time.perf_counter() - t0:.0f} s"); c, net, src, val = setup(X); H = c["H"]; H2 = dv.clean(X2); N = net.N; m = lambda h: fixed.metrics(net, c, h)[0].mean(); on = {v: members(v, N) for v in CONF}; R = []
    for v in CONF:
        r, f = m(real(net, H, on[v])), m(dv.forward(net, H, src, no_term, on[v])); md = lambda q: ["o"] + [q if k in on[v] else "o" for k in range(1, N)]
        G[f"{v}: REAL and FS against the modes of F/fixed.py, worst, nat"] = (max(abs(r - m(fixed.forward(net, H, md("r"), src))), abs(f - m(fixed.forward(net, H, md("f"), src)))), 1e-6)
        G[f"{v}: R = Q against REAL of H/derived.py, nat"] = (abs(m(answer(net, H, *standin(net, val, 1), on[v])) - r), 1e-6); G[f"{v}: R = F against FS of H/derived.py, nat"] = (abs(m(answer(net, H, *standin(net, val, 0), on[v])) - f), 1e-6)
    # part C on this window: two routes, and the planted case
    st_ = lambda h: net.pick(net.head(h))[0]; hs = [h for _, h in zip(FOUR, nets(net, H, src, val, on["full"]))]; f = {v: st_(h) for v, h in zip(FOUR, hs)}; M = np.stack([fixed.metrics(net, c, h)[0] for h in hs]); A, B = addition(net, c, f); fa = f["CUT"] + f["RECON"] - f["FS"]; lq = (fa @ net.E.T).log_softmax(-1); lp = c["lp"][0]
    J, after, before = split(M.mean(-1), A[0].mean()); G["part C: the split of J closes, slices against the losses of the networks, nat"] = (abs(sum(split(B.mean(-1), A[0].mean())[1:]) - J), 1e-5); G["part C: the four losses by slices, worst position, nat"] = (float(np.abs(B - M).max()), 1e-4)
    G["part C: L_add by the sum of logits against L_add by the sum of normed states, nat"] = (abs(float((lp.exp() * (lp - lq)).sum(-1).mean()) - A[0].mean()), 1e-4); G["part C: slices of 64 against slices of 37, worst entry, relative"] = (float(np.abs(addition(net, c, f, 37)[0] / np.maximum(np.abs(A), 1e-3) - A / np.maximum(np.abs(A), 1e-3)).max()), 1e-2); del f, hs, fa, lq, J, after, before
    Pn = copy.copy(net); Pn.raw = lambda w, k, h: L.raw((L.org, CUT, CUT)[w], k, h); pv_ = dict(val) | {1: val[2]}; psrc = {k: val[2][k] - val[0][k] for k in val[2]}; e = []
    for v in CONF: q = [m(h) for _, h in zip(FOUR, nets(Pn, H, psrc, pv_, on[v]))]; e.append(max(abs(q[2] - q[0]), abs(q[3] - q[1]), abs(split(q, 0.)[0])))
    G["planted, coded = CUT: CUT against REAL, RECON against FS, J against 0, five sets, worst, nat"] = (max(e), 1e-5); f = {v: st_(h) for v, h in zip(FOUR, nets(Pn, H, psrc, pv_, on["full"]))}; A, B = addition(Pn, c, f); G["planted, coded = CUT: L_add against L_REAL, KL(REAL || add), worst, nat"] = (max(abs(A[0].mean() - B[0].mean()), abs(A[1].mean())), 1e-4); G["planted, coded = CUT: logit defect of z_add, worst position"] = (float(A[2].max()), 1e-2); del f, A, B, Pn
    m2 = [m(h) for h in nets(net, H, src, val, on["full"], np.ones((2, N)))]; G["CUT_perm_s and CUT_next_s with c = 1 against CUT_perm and CUT_next, full, worst, nat"] = (max(abs(m2[6] - m2[4]), abs(m2[7] - m2[5])), 1e-6); del m2; empty(); L.sync(); t = time.perf_counter(); S = measure(net, H, val, H2, 0); L.sync(); cs = match(S)[NAT]; G["block-local: the factors c finite and positive, 1 for group 1 (0 = yes)"] = (float(not (np.isfinite(cs).all() and (cs > 0).all() and (cs[:, 1] == 1).all())), .5); say("time, block-local sums on 55 groups", f"{time.perf_counter() - t:.2f} s")
    ds = dv.measure(net, H, src, val[0], H2, 0); dm = dv.gains(ds)[0]; G["block-local: gains of the coded groups against H/derived.py's own measure, three probes, worst of 165"] = (float(np.abs(gains(S)[:, 1:, 0] - dm[[dv.SETS.index(x) for x in st.H_SET]][:, 1:]).max()), TOLG); G["block-local: gains and sizes finite on groups 1 to 55 (0 = yes)"] = (float(not (np.isfinite(gains(S)[:, 1:]).all() and np.isfinite(size(S)[:, 1:]).all())), .5)
    L.sync(); t = time.perf_counter()
    for v in CONF:
        fin = [bool(torch.isfinite(dv.metrics_t(net, c, h)).all()) for h in nets(net, H, src, val, on[v], cs)]; assert len(fin) == len(NETS); G[f"{v}: REAL and FS run to the end, outputs finite (0 = yes)"] = (float(not all(fin[:2])), .5); R.append(f"note {v}: run to the end; " + ", ".join(f"{n} {'finite' if x else 'NOT finite'}" for n, x in zip(NETS, fin)))
    L.sync(); say("time, the 40 networks", f"{time.perf_counter() - t:.1f} s"); say("MPS memory, GB", round(torch.mps.driver_allocated_memory() / 1e9, 1) if L.DEV == "mps" else "n/a"); return G, R
def do_fit(X):
    out = VD / "fit.npz"; assert not out.exists(), f"{out} exists"; old = np.load(SD / "fit.npz")["S"]; assert len(old) == len(X); S = []; gap = 0.; t0 = time.perf_counter(); x = lambda w: torch.from_numpy(X[w % len(X)][None]).to(L.DEV); g3 = lambda s: gains(s)[:, 1:, :2]
    for w in range(len(X)):
        c, net, src, val = setup(x(w)); s = measure(net, c["H"], val, dv.clean(x(w + 1)), w); S.append(s); e = float(np.abs(g3(s) - g3(old[w])).max()); gap = max(gap, e); L.say("fit window", w, f"{time.perf_counter() - t0:.0f} s, gains of the coded groups and of CUT against S/fit.npz, worst {e:.1e}")
        if not e < TOLG: raise SystemExit("the gains are not those of S/fit.npz: other probes or other weights. Nothing is written")
        del c, net, src, val; empty()
    S = np.stack(S); T = S.sum(0); M = match(T); assert np.isfinite(S).all() and np.isfinite(M).all() and (M > 0).all()
    np.savez(out, probes=PROBES, kinds=KIND, S=S, gains=gains(T), size=size(T), c=M[NAT], c_iso=M[ISO], sgap=gap, code=CODE(), sfit_sha=sha(SD / "fit.npz")); note(f"fit.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE fit")
CHK = ("R = Q - REAL", "R = F - FS", "plain coded forward of F/fixed.py - REAL", "fixed sources of F/fixed.py - FS")
def run(X, pv, j):
    out = VD / "confirm.npz"; assert not out.exists(), f"{out} exists"; ft = np.load(VD / "fit.npz"); assert str(ft["code"]) == CODE(), "fit.npz comes from another code"; cs = ft["c"]; t0 = time.perf_counter(); W = len(X); n, q = sizes(j["ranks"]); R = np.zeros((W, len(CONF), len(NETS), 5, L.NPOS)); chk = np.zeros((W, len(CONF), len(CHK))); C = np.full((W, len(PC), L.NPOS), np.nan); D = np.full((W, 4), np.nan)
    for w in range(W):
        c, net, src, val = setup(torch.from_numpy(X[w:w + 1]).to(L.DEV)); H = c["H"]
        for i, v in enumerate(CONF):
            on = members(v, net.N); lr = None; f = {}; md = lambda q_: ["o"] + [q_ if k in on else "o" for k in range(1, net.N)]
            for a, h in enumerate(nets(net, H, src, val, on, cs)):
                lq = logq(net, h); lr = lq if a == 0 else lr; R[w, i, a] = metrics(c, lq, lr)
                if v == "full" and a < 4: f[NETS[a]] = net.pick(net.head(h))[0]
                del h, lq
            alt = (answer(net, H, *standin(net, val, 1), on), answer(net, H, *standin(net, val, 0), on), fixed.forward(net, H, md("r"), src), fixed.forward(net, H, md("f"), src)); chk[w, i] = [abs(fixed.metrics(net, c, h)[0].mean() - R[w, i, b, 0].mean()) for h, b in zip(alt, (0, 1, 0, 1))]; del alt
            if not (chk[w, i] < TOL).all(): raise SystemExit(f"window {w}, {v}: an identity is off, gaps {chk[w, i]}. Nothing is written")
            if f: C[w], B = addition(net, c, f); D[w] = np.abs(B - R[w, i, :4, 0]).max(-1); del f
        L.say("window", w, f"{time.perf_counter() - t0:.0f} s, largest identity gap {chk[w].max():.1e} nat, finite {bool(np.isfinite(R[w]).all() and np.isfinite(C[w]).all())}"); del c, net, src, val, H, lr; empty()
    P = [p for _, p in sorted(pv.items())]
    np.savez(out, conf=CONF, nets=NETS, **{x: R[:, :, :, a] for a, x in enumerate(("kl", "top1", "ce", "klR", "top1R"))}, **{x: C[:, a] for a, x in enumerate(PC)}, chk=chk, chk_names=CHK, slices=D, kept_n=n, rank_ratio=q, coder_n=[len(p["I"]) for _, p in sorted(PS.items())], ranks=[j["ranks"][t] for t in ATT], cut_gap=j["cut_gap"], c=cs, fit_sha=sha(VD / "fit.npz"), seed=SEED, I_cut=np.stack([p["I"].numpy() for _, p in sorted(PS.items())]), I_perm=np.stack([p["I_perm"].numpy() for p in P]), I_next=np.stack([p["I_next"].numpy() for p in P]),
             share_mlp=np.stack([p["share_mlp"].numpy() for p in P]), share_att=np.stack([p["share_att"].numpy() for p in P[1:]]), code=CODE(), build_sha=sha(VD / "build.json"), lot_sha=sha(VD / "lot2.json"), sbuild_sha=sha(SD / "build.json")); note(f"confirm.npz written {sha(out)[:16]}, {time.perf_counter() - t0:.0f} s"); L.say("DONE run")
def main(s):
    global PS
    if s not in ("build", "gate", "fit", "run"): raise SystemExit(__doc__)
    if s in ("fit", "run"): check_seal()
    if s == "build": note("build opened"); return do_build()
    if not (VD / "build.json").exists(): raise SystemExit("build.json is missing: run the stage build first")
    if s == "run" and not (VD / "fit.npz").exists(): raise SystemExit("fit.npz is missing: run the stage fit first")
    load(); PS, pv, j = parts(); attach(PS, pv); note(f"{s} opened on {L.DEV}")
    if s == "fit": return do_fit(gain.fit_windows())
    if s == "run": return run(lot2_windows(), pv, j)
    w = json.loads((L.IT / "lots.json").read_text())["FIT"]["chunks"][:2]; assert not set(w) & set(json.loads((VD / "lot2.json").read_text())["chunks"]); G, R = gate(*dv.gate_windows(), PS, pv, j["ranks"], j["cut_gap"]); bad = [k for k, (v, tol) in G.items() if not v < tol]; lines = ["(build) " + x for x in j["checks"]] + [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in G.items()] + R
    for x in lines: L.say("gate", x)
    L.say("GATE", "FAIL" if bad else "PASS", "on", L.DEV); assert not bad
    if L.DEV == "mps": (VD / "gate.pass").write_text(json.dumps(dict(code=CODE(), checks=lines), indent=1))          # a CPU gate checks the code and unlocks nothing
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "")
