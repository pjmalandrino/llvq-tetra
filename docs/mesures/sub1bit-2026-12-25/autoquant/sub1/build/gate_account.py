"""G-account: the account printed by a recipe script against design/options.json. usage: gate_account.py [recipe_alloc.py]. CPU."""
import json, re, subprocess, sys
from pathlib import Path
H = Path(__file__).parent; script = Path(sys.argv[1]) if len(sys.argv) > 1 else H/"recipe_alloc.py"
E = json.loads((H/"tables/expected.json").read_text()); ok = True
BASE = [sys.executable, str(script), "--channels", "--account-only", "--model", "Qwen/Qwen3-0.6B-Base", "--revision", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "--bpw", "0.973", "--product-word", "48"]
def run(*a): r = subprocess.run(BASE + list(a), capture_output=True, text=True); return r.returncode, r.stdout, r.stderr
def total(out): m = re.search(r"^\s+sum .*?(\d+)\s+([\d.]+)$", out, re.M); return (int(m[1]), m[2]) if m else None
def gate(n, got, want):
    global ok; g = got == want; ok &= g; print("PASS" if g else "FAIL", n, "| observed", got, "| wanted", want)
for n in ("uniform", "nu_edge", "nu_draw1", "nu_draw2"):
    c, o, e = run("--alloc", str(H/f"tables/{n}.json")); t = total(o); gate(f"{n} total", t and t[0], E[n]); gate(f"{n} exit code", c, 0)
    if n == "uniform": uni = o
c, o, e = run("--alloc", str(H/"tables/over.json")); gate(f"over ({E['over']} bits) refused", (c != 0, "over the cap" in e), (True, True)); print("     ", e.strip()[-120:])
c, o, e = run(); gate("no --alloc total", total(o), (427198208, "0.970019"))
strip = lambda s: [l.rstrip() for l in re.findall(r"(?:account, whole model.*|    (?:q|k|v|o|gate|up|down|first|sum) .*)$", s, re.M)]
log = (H.parent/"hand/Z0_hand_s0.log").read_text(); log = re.sub(r"^\[ *[\d.]+\] ", "", log, flags=re.M)
hand = strip(log)[:10]; gate("no --alloc: ten account lines equal to HAND's log", strip(o)[:10] == hand and len(hand) == 10, True)
gate("uniform table: ten account lines equal to HAND's log", strip(uni)[:10] == hand, True)
each = lambda s: re.findall(r"^each .*$", s, re.M)[:2]; gate("no --alloc: size lines", each(o), each(log))
print("ALL PASS" if ok else "RED"); sys.exit(not ok)
