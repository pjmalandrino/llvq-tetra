"""pass-analysis.py DIR: the figures of docs/mesures/inkling-pass-2026-12-13.txt that the job's readings.txt does not
print, from the raw files with the standard library only: the plain server, each arm over it, the rows-ab arms and
the census of the commit and pack launches."""
import json, os, statistics, sys
o = sys.argv[1]
med = statistics.median
kinds = ("reasoning", "code", "chat", "edit")
S = {n: json.load(open(os.path.join(o, f"serve-{n}.json")))["answers"] for n in ("plain", "s0", "s1", "s2")}
def rate(n, kind, r):
    what = "timed edit" if kind == "edit" else "greedy"
    xs = [x for x in S[n] if x["what"] == what and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] for x in xs) / 1e9
    return sum(x["eval_count"] for x in xs) / t if t else 0.0
R = {(n, k): [rate(n, k, r) for r in (1, 2, 3)] for n in S for k in kinds}
print("1. servers, tok/s, median of rounds 1 to 3 [range]")
for k in kinds:
    print(f"   {k:9s} " + "  ".join(f"{n} {med(v):.2f} [{min(v):.2f}, {max(v):.2f}]" if (v := R[(n, k)]) and all(v) else f"{n} -" for n in S))
print("2. each arm over plain, round by round, median [range]")
for n in ("s0", "s1", "s2"):
    out = []
    for k in kinds:
        if all(R[("plain", k)]):
            q = [a / b for a, b in zip(R[(n, k)], R[("plain", k)])]
            out.append(f"{k} x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]")
        else:
            out.append(f"{k} -")
    print(f"   {n} over plain: " + ", ".join(out))
print("3. rows-ab at context 500, median ms of a call, and the commit and pack launches of each census")
for n in ("s0", "s1", "s2"):
    d = json.load(open(os.path.join(o, f"inkrun-rows-{n}.json")))
    for c in d["contexts"]:
        print(f"   {n}: " + "  ".join(f"{a['arm']} {1e3 * a['median_seconds']:.2f}" for a in c["arms"]))
        for arm, x in c["census"].items():
            if arm == "dseq":
                continue
            sel = [f"{k['kernel']} {k['launches']} / {1e3 * k['seconds']:.3f} ms" for k in x["kernels"]
                   if "commit" in k["kernel"] or "pack" in k["kernel"] or "out-rows" in k["kernel"]]
            print(f"     {arm} {x['counted_launches']} launches, kernels {1e3 * sum(k['seconds'] for k in x['kernels']):.2f} ms: " + "; ".join(sel))
