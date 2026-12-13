"""cross-job.py: the answers of job 6b1ede42 (refactor 2 gate) against those of job 6b1e8e17 (sampling), and the
speeds of both read by the rule of the prereg. Python standard library only. Run from the repository root:

    python3 docs/mesures/inkling-refactor2-gate-2026-12-13-brut/cross-job.py > \
        docs/mesures/inkling-refactor2-gate-2026-12-13-brut/cross-job.txt

An answer is keyed by (what, round, id, temp, seed) and is "equal" when its content, thinking, eval_count and
done_reason are all equal (the fields of card_identity_gate)."""
import json, os, re, statistics

HERE = "docs/mesures/inkling-refactor2-gate-2026-12-13-brut"
OLD = "docs/mesures/inkling-sampling-2026-12-13-brut"
FIELDS = ("content", "thinking", "eval_count", "done_reason")


def load(d, n):
    return json.load(open(os.path.join(d, n)))


def key(x):
    return (x["what"], x["round"], x["id"], x["temp"], x["seed"])


def index(answers):
    out = {}
    for x in answers:
        k = key(x)
        assert k not in out, k
        out[k] = x
    return out


def compare(label, a, b):
    """a, b: dicts keyed by key(); counts the shared keys by `what`, equal and different."""
    shared = sorted(set(a) & set(b), key=str)
    by = {}
    for k in shared:
        same = all(a[k][f] == b[k][f] for f in FIELDS)
        e = by.setdefault(k[0], [0, 0])
        e[0 if same else 1] += 1
    print(f"{label}: {len(shared)} shared keys ({len(a)} and {len(b)} answers on the two sides)")
    for w, (s, d) in sorted(by.items()):
        print(f"   {w:20s} equal {s:3d}, different {d:3d}")
    return shared


def prefix(s, t):
    n = 0
    for c1, c2 in zip(s, t):
        if c1 != c2:
            break
        n += 1
    return n


LINE = re.compile(r"llvq: speculative sampling: (\d+) tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, "
                  r"(\d+) accepted, .*?mean ln p (-?[\d.]+) over (\d+) tokens")


def spec_lines(d, log, serve):
    """The speculative sampling log lines of a server, keyed as the requests they belong to (the client lists the
    sampled requests in order; the server logs one line for each)."""
    s = load(d, serve)
    L = [m.groups() for m in (LINE.search(l) for l in open(os.path.join(d, log), errors="replace")) if m]
    assert len(L) == len(s["sampled"]), (log, len(L), len(s["sampled"]))
    return {key(s["answers"][i]): g for i, g in zip(s["sampled"], L)}


def rate(answers, what, kind, r):
    xs = [x for x in answers if x["what"] == what and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else float("nan")


def speed(label, answers, what, kinds):
    for kind in kinds:
        w = "timed edit" if (what == "greedy" and kind == "edit") else what
        rs = [rate(answers, w, kind, r) for r in (1, 2, 3)]
        print(f"   {label:34s} {kind:9s} {statistics.median(rs):7.2f} [{min(rs):.2f}, {max(rs):.2f}]")


new_plain = index(load(HERE, "serve-plain.json")["answers"])
new_spec = index(load(HERE, "serve-served-sampled.json")["answers"])
new_greedy = load(HERE, "serve-served-greedy.json")["answers"]
old_plain = index(load(OLD, "serve-plain.json")["answers"])
old_head = index(load(OLD, "serve-head.json")["answers"])

print("== 1. the plain server, this job against the sampling job (same seed, same prompt)")
compare("plain 6b1ede42 vs plain 6b1e8e17", new_plain, old_plain)
print()
print("== 2. the speculative sampled server, this job against the sampling job's head server")
shared = compare("served-sampled 6b1ede42 vs head 6b1e8e17", new_spec, old_head)
print()
print("== 3. the timed sampled answers that differ: eval_count, length of the common prefix of the reasoning text")
diff = [k for k in shared if k[0] == "sampled" and not all(new_spec[k][f] == old_head[k][f] for f in FIELDS)]
same_count = sum(1 for k in diff if new_spec[k]["eval_count"] == old_head[k]["eval_count"])
pre = [prefix(new_spec[k]["thinking"], old_head[k]["thinking"]) for k in diff]
print(f"   {len(diff)} differ; eval_count equal on {same_count} of them (each ran to its cap)")
if pre:
    print(f"   common prefix of the reasoning text, characters: median {statistics.median(pre)}, "
          f"min {min(pre)}, max {max(pre)}; zero on {sum(1 for p in pre if p == 0)}")
print()
print("== 4. what the server logged for the same timed sampled requests: drafts verified, accepted, passes")
nl = spec_lines(HERE, "server-served-sampled.log", "serve-served-sampled.json")
ol = spec_lines(OLD, "server-head.log", "serve-head.json")
ks = [k for k in diff if k in nl and k in ol]
same_drafts = sum(1 for k in ks if nl[k][2] == ol[k][2])
same_passes = sum(1 for k in ks if nl[k][1] == ol[k][1])
print(f"   {len(ks)} requests with a log line on both sides: drafts verified equal on {same_drafts}, passes equal on "
      f"{same_passes}")
dv_new = sum(int(nl[k][2]) for k in ks)
dv_old = sum(int(ol[k][2]) for k in ks)
ac_new = sum(int(nl[k][3]) for k in ks)
ac_old = sum(int(ol[k][3]) for k in ks)
print(f"   summed over them: drafts verified {dv_new} here against {dv_old}, accepted {ac_new} against {ac_old}")
dk = [k for k in shared if k[0] == "distribution" and k in nl and k in ol]
print(f"   distribution set: drafts verified equal on {sum(1 for k in dk if nl[k][2] == ol[k][2])} of {len(dk)}, "
      f"passes equal on {sum(1 for k in dk if nl[k][1] == ol[k][1])}")
dv = [int(nl[k][2]) for k in dk]
print(f"   distribution set here: drafts verified a 5-token answer from {min(dv)} to {max(dv)}, "
      f"none without a draft: {all(v > 0 for v in dv)}")
print()
print("== 5. within this job: the speculative sampled server against the plain server, same seed")
compare("served-sampled vs plain, 6b1ede42", new_spec, new_plain)
print()
print("== 6. speeds (measured): eval_count / eval_duration summed over a kind's prompts, a round; median of rounds 1 to 3")
speed("6b1ede42 served-greedy, T 0", new_greedy, "greedy", ("reasoning", "code", "chat", "edit"))
speed("6b1e8e17 head, T 0 (no edit set)", list(old_head.values()), "greedy", ("reasoning", "code", "chat"))
speed("6b1ede42 served-sampled, T 1.0", list(new_spec.values()), "sampled", ("reasoning", "code", "chat", "edit"))
speed("6b1e8e17 head, T 1.0",
      [x for x in old_head.values() if x["temp"] == 1.0], "sampled", ("reasoning", "code", "chat", "edit"))
