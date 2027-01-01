"""The coder alone: codes at 1 and 2 threads, clock against rows and threads. Made-up W and H (the clock depends on shapes). usage: bench_coder.py 1,2"""
import sys, os, subprocess, tempfile, time, numpy as np
from pathlib import Path
from safetensors.numpy import save_file, load_file
M = "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/target/release/matquant"; rng = np.random.default_rng(0); first = {}
for rows, cols in ((1128, 1032), (2280, 1032), (1024, 2280)):
    X = rng.standard_normal((2 * cols, cols)) * np.linspace(.2, 2, cols) + rng.standard_normal((2 * cols, 1)); H = X.T @ X / len(X); W = rng.standard_normal((rows, cols)).astype(np.float32)
    for t in (int(x) for x in sys.argv[1].split(",")):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
            save_file({"a.weight": W, "a.hessian": (H + H.T) / 2}, d + "/i.safetensors"); t0 = time.perf_counter()
            r = subprocess.run([M, "--arm", "tetra", "--in", d + "/i.safetensors", "--out", d + "/o.safetensors", "--seed", "0"], env=dict(os.environ, LLVQ_THREADS=str(t)), capture_output=True, text=True); s = time.perf_counter() - t0; assert r.returncode == 0, r.stderr
            o = load_file(d + "/o.safetensors")["a.weight"]; same = np.array_equal(o, first.setdefault((rows, cols), o)); print(f"{rows} x {cols}, {t} threads: {s:.2f} s, same codes as the first {same}", flush=True)
