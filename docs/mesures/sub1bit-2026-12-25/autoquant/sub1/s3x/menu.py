"""Task 2: the reviewer's menu, with the builder's own account (recipe_alloc.py --account-only). CPU, no model."""
import json, re, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent; T = H / "tables"; hand = lambda: [dict(q=336, k=240, c=480, n=1464) for _ in range(28)]
OPT = "--channels --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --bpw 0.973 --product-word 48 --metric --ls-down --dose".split()
def run(tag, rows):
    f = T / f"menu_{tag}.json"; f.write_text(json.dumps(rows, indent=0)); p = subprocess.run([sys.executable, "-B", str(H.parent / "build/recipe_alloc.py"), "--account-only", "--alloc", str(f), *OPT], capture_output=True, text=True); s = p.stdout + p.stderr
    tot = int(re.search(r"^ +sum .*?(\d+) +[\d.]+$", s, re.M).group(1)); return tot, p.returncode, s.strip().splitlines()[-1]
def one(tag, **ch):
    r = hand()
    for k, v in ch.items(): r[int(k[1:])] |= v
    x = run(tag, r); print(f"{tag:28s} total {x[0]:,} rc {x[1]} | {x[2]}", flush=True); return x[0]
base = one("hand")
for L in (0, 1, 2, 3, 15, 27):
    a, b = one(f"b{L}_360", **{f"b{L}": dict(c=360)}), 0
    r = hand(); r[(L + 14) % 28]["c"] = 360; r[L]["c"] = 600; t = run(f"b{L}_600", r)            # another block pays, to stay under the cap
    r[L]["c"] = 480; u = run(f"b{L}_480ref", r); print(f"   block {L}: 480 minus 360 = {base - a:,}; 600 minus 480 = {t[0] - u[0]:,}", flush=True)
bad = 0
for i in range(3, 15):
    for a, b in ((360, 600), (600, 360)): bad += one(f"pair{i}_{a}_{b}", **{f"b{i}": dict(c=a), f"b{i+12}": dict(c=b)}) != 427198208
al = hand()
for i in range(3, 15): al[i]["c"], al[i + 12]["c"] = (360, 600) if i % 2 else (600, 360)
print("all 12 pairs moved at once, mixed orientations:", run("all12", al)); print("pairs off the HAND budget:", bad, "of 24")
one("mlp_1128", b3=dict(n=1128)); one("mlp_pair", b3=dict(n=1128), b15=dict(n=1848)); one("mlp_two_down_one_up", b3=dict(n=1128), b4=dict(n=1128), b15=dict(n=1848))
