"""brute-force check of the solver, and the four blindness tests with their mutant. CPU, no model."""
import re, sys, itertools, subprocess, textwrap, tempfile, os, importlib.util
import numpy as np, opt
SRC = open("opt.py").read(); BAD = re.compile(r"proj|attn|attention|mlp|\bq_|down|layer|block|gate_|up_|tetra|int4|qwen|HISTORICAL|recipe|open\(|import os|0\.6|\bharness\b|\baccount\b", re.I)
def scan(src): return [l for l in src.splitlines() if BAD.search(l)]
def table(seed, n=196):
    r = np.random.default_rng(seed); s0 = r.integers(100, 400, n) * 2048; size = np.stack([s0, 2 * s0], 1); pr = r.gamma(1., 1e-3, (32, n, 2)); pr[..., 1] *= .3; return pr, size
def shuffled(mod, pr, size, B, ok, tol, seed=5):
    n = len(size); p = np.random.default_rng(seed).permutation(n); a = mod.solve(pr.mean(0), size, B, ok, tol)["x"]; b = mod.solve(pr.mean(0)[p], size[p], B, ok[p], tol)["x"]; return (a[p] == b).all()
def main():
    for s in range(30):                                          # solver against enumeration, 2 and 3 options, forced and free
        r = np.random.default_rng(s); n, m = 7, 2 + s % 2; size = r.integers(1, 40, (n, m)) * 2048; price = r.normal(size=(n, m)); ok = np.ones((n, m), bool); ok[0, 0] = s % 3 > 0; B = int(size.sum(0).mean()); tol = 40 * 2048
        fo = None if s % 2 else (3, 1); best = min((sum(price[i, o] for i, o in enumerate(c)) for c in itertools.product(range(m), repeat=n) if all(ok[i, o] for i, o in enumerate(c)) and (fo is None or c[fo[0]] == fo[1]) and B - tol <= sum(size[i, o] for i, o in enumerate(c)) <= B), default=None); g = opt.solve(price, size, B, ok, tol, fo)
        assert (g is None) == (best is None) and (g is None or abs(g["value"] - best) < 1e-9), (s, g, best)
    print("solver = enumeration on 30 instances")
    for s in range(20):                                          # every forced re-solve against the solver with that option forced
        r = np.random.default_rng(100 + s); n, m = 25, 2 + s % 2; size = np.sort(r.integers(1, 60, (n, m)), 1) * 2048; pr = r.normal(size=(8, n, m)); ok = r.random((n, m)) > .1; ok[~ok.any(1)] = True; B = int(np.where(ok, size, 0).max(1).sum() * .6 + np.where(ok, size, 1 << 40).min(1).sum() * .4); tol = 3 * 2048; base, fo = opt.forced(pr, size, B, ok, tol)
        for e in fo:
            g = opt.solve(pr.mean(0), size, B, ok, tol, (e["row"], e["option"])); assert (g is None) == (e["x"] is None)
            if g is not None: assert abs(g["value"] - base["value"] - e["delta"]) < 1e-9 and e["x"][e["row"]] == e["option"] and B - tol <= size[np.arange(n), e["x"]].sum() <= B and ok[np.arange(n), e["x"]].all() and e["delta"] > -1e-9
    print("forced re-solves = solver with the option forced, on 20 instances, every option")
    pr, size = table(1); ok = np.ones_like(size, bool); lo, hi = size[:, 0].sum(), size[:, 1].sum(); B = int(lo + .2 * (hi - lo)); tol = int(.001 * B)
    assert not scan(SRC), scan(SRC); print("1 text scan: nothing")
    assert shuffled(opt, pr, size, B, ok, tol); print("2 shuffled ids: same allocation row by row")
    with tempfile.TemporaryDirectory() as d:                     # alone in a directory, file opening refused after import
        open(d + "/opt.py", "w").write(SRC); np.savez(d + "/t.npz", pr=pr, size=size, ok=ok)
        code = "import builtins,sys,numpy as np,opt,io\nz=np.load('t.npz'); a=[z[k] for k in ('pr','size','ok')]\ndef no(*a,**k): raise PermissionError(a)\nbuiltins.open=no; io.open=no\nimport os; os.open=no\n" + f"b,o=opt.forced(a[0][:, :40],a[1][:40],int(a[1][:40,0].sum()*1.2),a[2][:40],{tol}); print('ok',len(o))"
        q = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True); assert q.stdout.startswith("ok"), q.stderr
    print("3 alone, with file access refused: runs")
    # mutant: a bonus to a set of rows known by position, as a leaked recipe would give
    mut = SRC.replace("    n, m = price.shape; ok = ok.copy()", "    n, m = price.shape; ok = ok.copy(); price = price.copy(); price[2::7, 1] -= .01"); assert mut != SRC
    sp = importlib.util.spec_from_loader("mut", None); mm = importlib.util.module_from_spec(sp); exec(mut, mm.__dict__); assert not shuffled(mm, pr, size, B, ok, tol); print("4a mutant (bonus by position): KILLED by the shuffle test")
    mut2 = SRC + "\nBONUS = {'down_proj': .01}\n"; assert scan(mut2); print("4b mutant (bonus by name): KILLED by the text scan")
    print("GATE blindness PASS")
if __name__ == "__main__": main()
