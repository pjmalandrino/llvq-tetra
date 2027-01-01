"""gates.py <log> <final job.log>: gates A1 and A2, and proof that no step ran. Never prints the perplexity."""
import re, sys
log, ref = (open(p, errors="replace").read() for p in sys.argv[1:3])
def one(pat, text):
    m = re.search(pat, text)
    return m.group(1).strip() if m else None
ok = True
def gate(name, got, want, good):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'} {name}: observed {got} | wanted {want}")
fp = one(r"\] FP perplexity ([\d.]+)", log)
gate("A1 FP perplexity", fp, "11.8176 to 1e-3", fp and abs(float(fp) - 11.8176) <= 1e-3)
for name, pat in (("spec line", r"\] (spec .*)"), ("S", r"\] (S = \d+)"), ("MLP", r"\] (each MLP: .*)"),
                  ("attention", r"\] (each attention: .*)"), ("account sum", r"\]     (sum .*)")):
    got, want = one(pat, log), one(pat, ref)
    gate("A2 " + name, got, "same as final run", got and got == want)
s = (one(r"\]     (sum .*)", log) or "").split()
gate("A2 total and rate", s[-2:], "427198208 0.970019", s[-2:] == ["427198208", "0.970019"])
sec = one(r"\] seconds (\{.*?\})", log)
train = one(r'"train": ([\d.]+)', sec or "")
gate("no step: train clock", train, "0.0", train is not None and float(train) == 0)
gate("no global stage: lines 'held-out KL a -> b' or 'perplexity before'", len(re.findall(r"perplexity before|held-out KL [\d.]+ ->", log)), 0,
     not re.search(r"perplexity before|held-out KL [\d.]+ ->", log))
gate("28 blocks done", len(re.findall(r"block \d+ done", log)), 28, len(re.findall(r"block \d+ done", log)) == 28)
print("ALL GATES PASS" if ok else "GATE FAILURE")
sys.exit(not ok)
