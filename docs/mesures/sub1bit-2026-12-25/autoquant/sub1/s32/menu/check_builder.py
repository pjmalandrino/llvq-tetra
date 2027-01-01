"""The builder as it stands (build/recipe_alloc.py --account-only) on tables that hold every new level, against menu.py's bits; then what it refuses. CPU."""
import json, re, subprocess, sys
from pathlib import Path
import menu as M
PY = "/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python"; H = M.H; T = H / "gate"; T.mkdir(exist_ok=True)
OPT = "--channels --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --bpw 0.973 --product-word 48 --metric --ls-down --dose".split()
def run(tag, rows):
    f = T / f"{tag}.json"; f.write_text(json.dumps(rows, indent=0)); p = subprocess.run([PY, "-B", str(M.SUB / "build/recipe_alloc.py"), "--account-only", "--alloc", str(f), *OPT], capture_output=True, text=True); s = p.stdout + p.stderr
    m = re.search(r"^ +sum .*?(\d+) +[\d.]+$", s, re.M); return m and int(m.group(1)), p.returncode, s.strip().splitlines()[-1]
low = lambda: [dict(q=168, k=120, c=360, n=1128) for _ in range(28)]; ok = True
for g, x in [(g, x) for g in M.KINDS for x in M.NEW[g]]:
    for L in (0, 5):
        r = low(); r[L] |= dict(q=x[0], k=x[1]) if g == "qk" else dict(c=x) if g == "vo" else dict(n=x)
        want = M.CA.total([dict(qk=(a["q"], a["k"]), vo=a["c"], mlp=a["n"]) for a in r]); got, rc, last = run(f"{g}_{x if g != 'qk' else x[0]}_b{L}", r); good = got == want and rc == 0; ok &= good
        print("PASS" if good else "FAIL", g, x, "block", L, "| builder", got, "| menu", want, "| rc", rc)
for tag, ch in (("k84", dict(q=120, k=84)), ("c1024", dict(c=1024)), ("c850", dict(c=850)), ("q1024", dict(q=1024, k=408))):
    r = low(); r[5] |= ch; print("limit", ch, "->", run("limit_" + tag, r)[1:])
r = [dict(q=480, k=336, c=1020, n=2760) for _ in range(28)]; g = run("over", r); print("over the cap ->", g); ok &= g[1] != 0
for f in sys.argv[1:]: print(f, "->", run("arg_" + Path(f).stem, json.loads(Path(f).read_text())))
print("ALL PASS" if ok else "RED")
