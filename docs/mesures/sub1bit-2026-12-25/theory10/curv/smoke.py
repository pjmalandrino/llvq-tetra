"""pre-seal smoke test of main.py: the same source with the lot FIT (4 windows), NOISE panels only, outputs in smoke/, seal and clock off"""
import sys, re
from pathlib import Path
src = Path(__file__).with_name("main.py").read_text()
def sub(a, b, n=1):
    global src
    assert src.count(a) >= 1, a; src = src.replace(a, b)
sub('lot("EVAL")', 'lot("FIT")'); sub('TOP / f"{st}.npz"', 'TOP / "smoke" / f"{st}.npz"'); sub("range(0, 16, BS)", "range(0, 4, BS)"); sub(", 16, ", ", 4, "); sub(", 32, ", ", 4, "); sub('seal = (TOP / "SEAL.sha256").read_text()', 'seal = ""'); sub("assert sha(TOP / f) in seal, f\"{f} not sealed\"", "pass"); sub('clock(f"', 'say(f"')
sub('SETS = json.loads((TOP / "sets.json").read_text())', 'SETS = dict(S6=["q16h"], S8=["q16h"], beyond=["q16h"], W1=["q17h"], others=["q16h"], RE=[dict(id="x", q=PAN["quads"][16]["q"], T=PAN["quads"][16]["T"]["half"])])')
sub("TOP / f'{st}.npz'", "TOP / 'smoke' / f'{st}.npz'")
for s in ("rm-A", "rw-A", "re-A", "rb-C", "rc-B"): sys.argv = ["main.py", s]; exec(compile(src, "main-smoke", "exec"), {"__name__": "__main__"})
import numpy as np
W = np.ones(4) / 4; sg = [1, -1, -1, 1]
for s in ("rd-A", "rm-A", "rw-A", "rc-B"):
    z = np.load(Path(__file__).parent / "smoke" / f"{s}.npz"); 
    for t in ([".25", ".5"] if s == "rd-A" else [""]):
        t = "0" + t if t else ""; C = np.tensordot(sg, z["K" + t][0], 1)[:, 0]; o = np.tensordot(W, z["O" + t][0], 1); print(s, t, "C", C.round(6), "GN+NL", (o[:, 0] + o[:, 1]).round(6), "GN", o[:, 0].mean().round(6), "NL", o[:, 1].mean().round(6), "A0", z["A" + t][0].mean().round(6))
    if s == "rd-A": print("s .125: C/s2", (np.tensordot(sg, z["K0.125"][0], 1)[:, 0] * 64).round(5), "A0", (z["A12"][0] * 64).round(5))
