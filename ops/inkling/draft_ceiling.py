#!/usr/bin/env python3
"""What a better draft head is worth, read from raw dumps already in git (no card, no model).

    python3 -I ops/inkling/draft_ceiling.py      # from the repository root

Three readings, printed in order (docs/plan-inkling-draft-head-pilot.md sections 2 and 5):

1. Conditional acceptance by draft depth, per usage, from the spec-trace record (L4, base, 18 prompts, a chain of 7
   drafts at every generated position, so no selection by the auto rule): the share of drafts at depth d equal to the
   plain token, among the positions whose drafts 1..d-1 were all equal.
2. The same from the served auto runs of the consolidated headline (L40S, base and q8+five, timed rounds): these are
   selected by the rule, except depth 1, which the rule drafts at nearly every pass. Also the pass costs read there:
   the rows pass by its row count T and the drafting by the drafts it kept.
3. The drafter's calibration on the trace: depth-1 drafts binned by the drafter's own probability.
4. The ceiling: a Markov model of the chain (conditional acceptance per depth, independent passes), the best fixed
   number of drafts from 1 to 5 against a plain step, with the L40S base costs of reading 2. Each depth's conditional
   acceptance is raised by 5, 10, 20 points (cap 0.99), then by 5 points at depths 1 and 2 only. The ratio new over
   old is applied to the measured auto speed.
"""
import gzip
import json
import statistics as st

M = "docs/mesures/"
TRACE = M + "inkling-nuit-cuda-2026-12-12-brut/inkling-spec-trace-l4x1-2026-12-12/inkrun-spec-trace.json.gz"
FINAL = M + "inkling-headline-final-2026-12-12-brut/inkrun-{f}-{cfg}.json"
HELD = {"mtbench-084", "mtbench-085", "mtbench-123", "mtbench-125", "gsm8k-test-0004", "gsm8k-test-0005"}


def trace_acceptance():
    r = json.load(gzip.open(TRACE))
    kinds = {p["id"]: p["kind"] for p in r["prompts"]}
    out = {}
    print("1. trace, conditional acceptance by depth 1..7")
    for name, sel in (("all 18", lambda i: True), ("12 not held-out", lambda i: i not in HELD),
                      ("6 held-out", lambda i: i in HELD)):
        for kind in ("reasoning", "code", "chat"):
            reach, acc, npos = [0] * 7, [0] * 7, 0
            for x in r["runs"]:
                if x["arm"] != "trace" or x["round"] != 0 or kinds[x["id"]] != kind or not sel(x["id"]):
                    continue
                toks = x["token_ids"]
                for t, ch in enumerate(x["trace"]):
                    if t + 1 >= len(toks):
                        break
                    npos += 1
                    for d in range(7):
                        if t + 1 + d >= len(toks):
                            break
                        reach[d] += 1
                        if ch[d][0] != toks[t + 1 + d]:
                            break
                        acc[d] += 1
            cond = [acc[d] / reach[d] for d in range(7)]
            if name == "all 18":
                out[kind] = cond
            print(f"  {name:16s} {kind:9s} positions {npos:5d}  " + " ".join(f"{c:.3f}" for c in cond))
    return out


def load_final(f, cfg):
    """A record of the headline job; the two edit records are kept gzipped (over 1 MB, ops/check_big_files.py)."""
    p = FINAL.format(f=f, cfg=cfg)
    try:
        return json.load(open(p))
    except FileNotFoundError:
        return json.load(gzip.open(p + ".gz"))


def served_auto():
    print("2. headline-final L40S, auto, timed rounds: drafts kept, conditional acceptance (selected), costs in ms")
    for cfg in ("base", "q8five"):
        for f in ("held", "edit"):
            d = load_final(f, cfg)
            kinds = {p["id"]: p["kind"] for p in d["prompts"]}
            by = {}
            for x in d["runs"]:
                if x["round"] > 0:
                    by.setdefault((kinds[x["id"]], x["arm"]), []).append(x)
            for (k, arm), xs in sorted(by.items()):
                log = [e for x in xs for e in x["pass_log"][3:]]
                if arm == "plain":
                    print(f"  {cfg:6s} {k:9s} plain step {1e3 * st.median(e[2] for e in log):.2f}")
                    continue
                reach, acc, hist, rows, dr = [0] * 5, [0] * 5, {}, {}, {}
                for t_rows, a, s, ds in log:
                    i = t_rows - 1
                    hist[i] = hist.get(i, 0) + 1
                    rows.setdefault(t_rows, []).append(s)
                    dr.setdefault(i, []).append(ds)
                    for q in range(min(a + 1, i)):
                        reach[q] += 1
                        acc[q] += q < a
                tok, ps = sum(x["tokens"] for x in xs), sum(x["passes"] for x in xs)
                print(f"  {cfg:6s} {k:9s} {arm}: tokens a pass {tok / ps:.2f}, drafts kept {dict(sorted(hist.items()))}")
                print("      acceptance " + " ".join(f"{acc[q] / reach[q]:.3f}({reach[q]})" for q in range(5) if reach[q]))
                print("      rows pass by T " + ", ".join(f"{t}:{1e3 * st.median(v):.2f}" for t, v in sorted(rows.items())))
                print("      drafting by drafts " + ", ".join(f"{i}:{1e3 * st.median(v):.2f}" for i, v in sorted(dr.items())))


def calibration():
    r = json.load(gzip.open(TRACE))
    bins = [0, 0.5, 0.8, 0.95, 0.99, 1.01]
    print("3. depth-1 calibration on the trace (all 18 prompts): drafter probability bin, count, mean p, acceptance")
    b = [[0, 0, 0.0] for _ in bins[:-1]]
    for x in r["runs"]:
        if x["arm"] != "trace" or x["round"] != 0:
            continue
        toks = x["token_ids"]
        for t, ch in enumerate(x["trace"]):
            if t + 1 >= len(toks):
                break
            tok, p = ch[0]
            j = next(j for j in range(len(bins) - 1) if bins[j] <= p < bins[j + 1])
            b[j][0] += 1
            b[j][1] += tok == toks[t + 1]
            b[j][2] += p
    rej = sum(n - a for n, a, _ in b)
    for j, (n, a, s) in enumerate(b):
        print(f"  p in [{bins[j]}, {min(bins[j + 1], 1.0)}): n {n:5d}  mean p {s / n:.3f}  accepted {a / n:.3f}  "
              f"share of all rejections {(n - a) / rej:.3f}")


# L40S base, headline-final timed rounds (reading 2): plain step, rows pass by T, drafting by drafts kept (ms).
# Chat T5 is interpolated between its T4 and T6.
PLAIN = {"edit": 14.87, "reasoning": 13.84, "code": 13.79, "chat": 13.80}
ROWS = {"edit": {2: 20.78, 3: 22.83, 4: 24.90, 5: 27.28, 6: 30.99},
        "reasoning": {2: 19.73, 3: 21.71, 4: 23.66, 5: 25.68, 6: 28.17},
        "code": {2: 19.62, 3: 21.66, 4: 23.74, 5: 25.59, 6: 28.82},
        "chat": {2: 19.65, 3: 21.76, 4: 24.00, 5: 25.80, 6: 27.63}}
DRAFT = {"edit": [0, 1.93, 2.47, 3.03, 3.57, 4.12], "other": [0, 1.66, 2.21, 2.77, 3.32, 3.85]}
AUTO = {"edit": 155.2, "reasoning": 135.1, "code": 103.7, "chat": 80.6}
# Edit has no unselected trace: its depths 1..5 are the served auto runs (reading 2, base).
EDIT = [0.956, 0.961, 0.965, 0.978, 0.969]


def rate(u, a):
    best = (1 / PLAIN[u], 0, 1.0)
    for i in range(1, 6):
        run, e = 1.0, 1.0
        for d in range(i):
            run *= a[d]
            e += run
        c = ROWS[u][i + 1] + DRAFT["edit" if u == "edit" else "other"][i]
        if e / c > best[0]:
            best = (e / c, i, e)
    return best


def ceiling(alpha):
    alpha = dict(alpha, edit=EDIT)
    print("4. ceiling, L40S base costs, Markov chain, best fixed K <= 5")
    print("  usage      model K, tok/pass, tok/s | measured auto | +5 | +10 | +20 points at every depth | +5 at depths 1-2")
    for u in ("edit", "reasoning", "code", "chat"):
        a = alpha[u][:5]
        r0, k0, e0 = rate(u, a)
        line = f"  {u:9s} K={k0} {e0:.2f} {1e3 * r0:6.1f} | {AUTO[u]:6.1f}"
        for dl in (0.05, 0.10, 0.20):
            r, k, e = rate(u, [min(0.99, x + dl) for x in a])
            line += f" | x{r / r0:.3f} {AUTO[u] * r / r0:6.1f} (K={k}, {e:.2f})"
        r, _, _ = rate(u, [min(0.99, x + 0.05) if d < 2 else x for d, x in enumerate(a)])
        print(line + f" | x{r / r0:.3f}")
    a = alpha["reasoning"][:5]
    r0 = rate("reasoning", a)[0]
    for depths in (2, 5):
        dl = next((n / 100 for n in range(31)
                   if rate("reasoning", [min(0.99, x + n / 100) if d < depths else x for d, x in enumerate(a)])[0] / r0 >= 1.08),
                  None)
        print(f"  reasoning reaches x1.08 with +{dl} at depths 1..{depths}")


if __name__ == "__main__":
    alpha = trace_acceptance()
    served_auto()
    calibration()
    ceiling(alpha)
