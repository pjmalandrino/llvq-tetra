"""The builder of the container, with its own code (ops/sub1bit/carto.py) and its own calibration windows, stopped before the quantizer. Writes w/parts/NN.safetensors: what the stand-ins CUT and REFIT need. Definitions: SPEC.md.
usage (under the GPU lock, through run_s.sh): build_float.py     no lot window, no fit window, no loss: Map.read, the only part of the builder that reads a KL, is replaced
Nothing is written outside this directory. The builder is imported and never edited; mask/build_sub1.py, which wrote the container, subclasses it in the same way."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "4"          # as mask/build_sub1.py
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
import json, hashlib, shutil, subprocess, time
from pathlib import Path
SD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S"); D2 = SD.parent; TH = D2.parent; RUNS = TH.parent; CON = D2 / "N/w/q_n0.5"
W = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"); sys.path.insert(0, str(W))
import carto as ca, carto_any as cy, numpy as np, torch
from safetensors.torch import save_file, load_file
fd, mt = ca.fd, ca.mt; ca.ch.load_model = cy.load_model                         # as mask/build_sub1.py
BUILDER = [W / f for f in ("carto.py", "carto_any.py", "neurons.py", "metric.py", "metric_ls.py", "sandbox.py", "factor_duel.py", "channels.py")] + [TH / "mask/build_sub1.py"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
CODE = lambda: {str(p): sha(p) for p in [SD / "build_float.py"] + BUILDER}
REBUILD = (1,); PROJ = (1, 14, 27)                                              # blocks coded again and compared with the container; blocks whose truncations are recomputed by another route
ID, REV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
def rel(a, b): a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64); return float(np.linalg.norm(a - b) / np.linalg.norm(b))
num = lambda x: (x.detach().cpu().double().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64))
f32 = lambda x: torch.from_numpy(np.array(x, dtype=np.float32)).contiguous()

_metrics = mt.MetricBox.metrics
def _keep(box, block): _keep.last = _metrics(box, block); return _keep.last       # Map.attn asks for the metric once a block: a copy of the answer is kept, nothing is changed
mt.MetricBox.metrics = _keep

class Float(ca.Map):
    """Map.run, Map.mlp and Map.attn are the builder's own. Only the wanted kinds and what is done with the weights differ"""
    con = CON; parts = SD / "w/parts"; rebuild = REBUILD; proj = PROJ
    def kinds(s, c, L): return [(c, "float")] + ([(c, "coded")] if L in s.rebuild else [])
    def mlp(s, L, S, Ys, V, Yv, f, want): super().mlp(L, S, Ys, V, Yv, f, s.kinds("neurons", L))
    def attn(s, L, S, Ys, V, Yv, f, want):
        s.solve = []
        if L: super().attn(L, S, Ys, V, Yv, f, s.kinds("product", L))             # block 0's attention is group 0: never coded in these experiments
    def moments(s, L, Y, W0, new, at, cols=slice(None)):
        C, O = super().moments(L, Y, W0, new, at, cols)
        if at == "attn": s.solve.append((C, W0["o"]))                             # the first entry belongs to the float kind: Map.attn takes it first
        return C, O
    def note(s, name, v, tol): s.res.setdefault(name, []).append((float(v), tol))
    def read(s, L, group, V, Yv, final, built):
        """in place of the KL"""
        c = "neurons" if group == "mlp" else "product"; x = {t: num(y) for t, y in built[c, "float"][0].items()}; con = {t: num(y) for t, y in load_file(str(s.con / f"{L:02d}.{'mlp' if group == 'mlp' else 'attn'}.{c}.safetensors")).items()}; mod = lambda t: num(s.model.layers[L].get_submodule(ca.ch.PATHS[t]).weight)
        if (c, "coded") in built:
            for t, y in built[c, "coded"][0].items(): s.note(f"block {L} {group}: {t} coded again against the container, relative", rel(np.float32(num(y)), con[t]), .05)
        if group == "mlp":
            I = np.flatnonzero((x["gate"] != 0).any(1)); s.note("MLP: neurons kept here and not in the container, or the reverse, worst block", len(set(I) ^ set(np.flatnonzero((con["gate"] != 0).any(1)))), .5)
            s.note("MLP: kept rows of gate and up are the original's, largest difference", max(np.abs(x[t][I] - mod(t)[I]).max() for t in ("gate", "up")), 1e-30); s.note("MLP: refitted down outside the kept neurons, largest value", np.abs(np.delete(x["down"], I, 1)).max(), 1e-30)
            s.part = dict(I=torch.from_numpy(I.astype(np.int64)), down=f32(x["down"][:, I])); return s.write(L) if not L else None
        A, d, G, _ = _keep.last; hs = s.heads; ev, U = torch.linalg.eigh(G); M, Mi = ((U * ev.sqrt()[:, None]) @ U.mT).numpy(), ((U / ev.sqrt()[:, None]) @ U.mT).numpy()          # as Map.attn
        w = {t: np.sqrt(d[t] / d[t].mean())[:, None] for t in "qk"}; C, o1 = s.solve[0]; r = {t: ca.product_bits(s.a.bpw, *hs.shape[t])[0] for t in "qkvo"}; s.ranks = r
        cut = num(ca.Coder(s.a, s.tmp, L).product({"o": o1}, C, False)[0]["o"])   # the ORIGINAL o (in the gauge of v) cut to the coder's rank in the coder's metric: no refit
        turn = lambda o: np.einsum("aghi,gij->aghj", o.reshape(-1, hs.nk, hs.rep, hs.hd), M).reshape(hs.shape["o"]); v = np.einsum("gij,gjb->gib", Mi, x["v"].reshape(hs.nk, hs.hd, -1)).reshape(hs.shape["v"])            # back to the original's own coordinates: one matrix a k/v head, the function is unchanged
        s.note("attention: the gauge undone on the uncut o gives the original o, relative, worst block", rel(turn(o1), mod("o")), 1e-6)
        if L in s.proj:
            v1 = np.einsum("gij,gjb->gib", M, mod("v").reshape(hs.nk, hs.hd, -1)).reshape(hs.shape["v"])
            for t, X, Y, Z in (("q", w["q"] * mod("q"), w["q"] * x["q"], A["q"]), ("k", w["k"] * mod("k"), w["k"] * x["k"], A["k"]), ("v", v1, x["v"], A["v"]), ("o", o1, cut, C)):
                P = np.linalg.svd(X @ np.linalg.cholesky(fd.damped(Z, fd.DAMP)), full_matrices=False)[0][:, :r[t]]; s.note(f"attention: {t} of CUT against P P^T W by a direct SVD, relative, worst of blocks {s.proj}", rel(Y, P @ (P.T @ X)), 1e-3)
        s.part |= dict(q=f32(x["q"]), k=f32(x["k"]), v=f32(v), o_cut=f32(turn(cut)), o_refit=f32(turn(x["o"]))); s.write(L)
    def write(s, L): assert all(bool(torch.isfinite(t).all()) for t in s.part.values()); s.parts.mkdir(parents=True, exist_ok=True); save_file(s.part, str(s.parts / f"{L:02d}.safetensors"))

def finish(m, out, code, extra):
    checks = {k: (max(v for v, _ in x), x[0][1]) for k, x in m.res.items()}; bad = [k for k, (v, tol) in checks.items() if not v < tol]; lines = [("ok  " if v < tol else "FAIL") + f" {k}: {v:.2e} (tolerance {tol:.0e})" for k, (v, tol) in checks.items()]
    for x in lines: print("build", x, flush=True)
    print("BUILD", "FAIL" if bad else "PASS", flush=True)
    if bad: raise SystemExit(1)
    out.write_text(json.dumps(dict(code=code, ranks=m.ranks, kept={p.name[:2]: len(load_file(str(p))["I"]) for p in sorted(m.parts.glob("*.safetensors"))}, parts={p.name: sha(p) for p in sorted(m.parts.glob("*.safetensors"))}, checks=lines) | extra, indent=1))
def main():
    out = SD / "build.json"; assert not out.exists(), f"{out} exists"; t0 = time.perf_counter(); torch.set_num_threads(4)
    a = ca.parse_args(["--model", ID, "--revision", REV, "--device", "mps", "--threads", "4", "--cache", str(RUNS / "cache"), "--calib", "32", "--kl-windows", "2", "--bpw", "0.5", "--candidates", "product,neurons", "--out", str(SD / "w"), "--tag", "float"])      # build_sub1.py's line for q 0.5 neurons, --no-float excepted
    cal = np.random.default_rng(0).permutation(len(ca.sb.grid(np.load(RUNS / f"cache/ids_{REV[:12]}_train.npy", mmap_mode="r"), 2048)))[:32].tolist(); used = {f: set(json.loads((D2 / f).read_text())["chunks"]) & set(cal) for f in ("N/lot.json", "G/fit_lot.json")}; assert not any(used.values()), used
    m = Float(a); m.res = {}
    try:
        mine, theirs = (json.loads((d / "run.json").read_text()) for d in (m.out, CON)); assert mine == theirs, "the builder's settings are not those of the container"
        m.run(); assert len(list(m.parts.glob("*.safetensors"))) == 28
    finally: shutil.rmtree(m.tmp, ignore_errors=True)
    finish(m, out, CODE(), dict(settings=theirs, calibration_chunks=cal, container={p.name: sha(p) for p in sorted(CON.glob("*.safetensors"))}, seconds=round(time.perf_counter() - t0)))
if __name__ == "__main__": main()
