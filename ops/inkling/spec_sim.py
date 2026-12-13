#!/usr/bin/env python3
"""Replay draft-length rules of `--spec-k auto` on the record of `inkrun --spec-trace` (no card, no model).

The record (`inkrun-spec-trace.json` of ops/jobs/inkling-spec-trace.sh) holds, for every prompt, the plain tokens and,
at every position, the drafter's chain of 7 drafts from that position's token with the drafter's probability of each.
A pass from position t with i drafts keeps the drafts equal to the plain tokens t+1.. (the rows step is bit-identical
to the one-row step, so this is what the card does), and costs the drafting of the drafts it looked at plus a rows pass
of i + 1 rows, or a plain step when i = 0.

Costs (seconds), all read from the same record:
  plain     the median logged step of the plain arm (`greedy_plain`);
  plain_t   the median logged step of the trace arm (`plain_tapped`: the plain step plus its taps to the drafter),
            the price of a plain step inside a drafted generation;
  rows(T)   the median logged pass of the w<K> arms for T = K + 1 (rows step, commit, the drafter's append); the other
            T from the rows-ab ratios of the same job, shifted by the mean gap at the measured T;
  draft(j)  a line through the medians of the w<K> arms' drafting (K drafts) and the trace arm's (7 drafts).

Usage:
  spec_sim.py check  <inkrun-spec-trace.json> [<inkrun-rows-base.json>]   replayed w<K> against measured, prompt by prompt
  spec_sim.py tune   <inkrun-spec-trace.json> [<inkrun-rows-base.json>]   grid on the fit prompts, read on the held-out
  spec_sim.py ledger <inkrun-spec-trace.json> [<inkrun-rows-base.json>]   TUNED against TUNED with a ledger, every prompt
"""
import json
import statistics
import sys

FIT = {"gsm8k-test-0000", "gsm8k-test-0001", "gsm8k-test-0002", "gsm8k-test-0003",
       "mtbench-121", "mtbench-122", "mtbench-081", "mtbench-082", "mtbench-083"}


def load(path, rows_path=None):
    r = json.load(open(path))
    runs = [x for x in r["runs"] if x["round"] == 0]
    by = {}
    for x in runs:
        by.setdefault(x["id"], {})[x["arm"]] = x
    kinds = {p["id"]: p["kind"] for p in r["prompts"]}
    med = statistics.median
    plain = med([s for x in runs if x["arm"] == "plain" for (_, _, s, _) in x["pass_log"][3:]])
    plain_t = med([s for x in runs if x["arm"] == "trace" for (_, _, s, _) in x["pass_log"][3:]])
    rows = {}
    draft_pts = {}
    for x in runs:
        if x["arm"].startswith(("w", "s")) and x["arm"][1:].isdigit():
            k = int(x["arm"][1:])
            rows.setdefault(k + 1, []).extend(s for (t, _, s, _) in x["pass_log"][3:] if t == k + 1)
            draft_pts.setdefault(k, []).extend(d for (t, _, _, d) in x["pass_log"][3:] if t == k + 1)
        if x["arm"] == "trace":
            k = r.get("trace_k") or 7
            draft_pts.setdefault(k, []).extend(d for (_, _, _, d) in x["pass_log"][3:])
    rows = {t: med(v) for t, v in rows.items() if v}
    dp = sorted((k, med(v)) for k, v in draft_pts.items() if v)
    if len(dp) >= 2:
        (k0, d0), (k1, d1) = dp[0], dp[-1]
        slope = (d1 - d0) / (k1 - k0)
        draft = [0.0] + [d0 + slope * (j - k0) for j in range(1, 8)]
    else:
        draft = [0.0] + [dp[0][1] * j / dp[0][0] for j in range(1, 8)]
    # rows(T) for every T: the rows-ab shape (ratio over the served step), shifted to the logged passes
    if rows_path:
        rb = json.load(open(rows_path))["contexts"][0]
        dseq = next(a for a in rb["arms"] if a["arm"] == "dseq")["median_seconds"]
        shape = {}
        for a in rb["arms"]:
            n = a["arm"]
            if n[0] in "ws" and n[1:].isdigit():
                shape[int(n[1:])] = a["median_seconds"]
        gaps = [rows[t] - shape[t] for t in rows if t in shape]
        gap = statistics.mean(gaps) if gaps else plain_t - dseq
        for t, v in shape.items():
            rows.setdefault(t, v + gap)
    # anything still missing: linear through the measured points
    ts = sorted(rows)
    for t in range(1, 9):
        if t not in rows:
            lo = max([u for u in ts if u < t], default=ts[0])
            hi = min([u for u in ts if u > t], default=ts[-1])
            if lo == hi:
                rows[t] = rows[lo] * t / lo
            else:
                rows[t] = rows[lo] + (rows[hi] - rows[lo]) * (t - lo) / (hi - lo)
    costs = {"plain": plain, "plain_t": plain_t, "rows": rows, "draft": draft}
    prompts = []
    for pid, arms in by.items():
        tr = arms["trace"]
        prompts.append({"id": pid, "kind": kinds[pid], "tokens": tr["token_ids"], "chains": tr["trace"],
                        "measured": {a: (x["tokens"], x["decode_s"]) for a, x in arms.items()}})
    return costs, prompts


def accepted(p, t, i):
    """Drafts kept by a pass of i drafts from position t of prompt p."""
    toks, ch = p["tokens"], p["chains"][t]
    a = 0
    while a < i and t + 1 + a < len(toks) and ch[a][0] == toks[t + 1 + a]:
        a += 1
    return a


def replay(p, costs, rule):
    """Seconds to emit p's tokens under `rule`, a fresh object with .choose(chain_probs_fn) and .seen(i, a)."""
    toks = p["tokens"]
    n = len(toks)
    t, secs, passes = 0, 0.0, 0
    rule.start(costs)
    while t < n - 1:
        probs = [q for (_, q) in p["chains"][t]] if t < len(p["chains"]) else []
        i, looked = rule.choose(probs)
        i = min(i, n - 1 - t - 1) if i > 0 else 0
        secs += costs["draft"][looked] if looked else 0.0
        if i == 0:
            secs += costs["plain_t"] if rule.drafting else costs["plain"]
            t += 1
            rule.seen(0, 0, probs)
        else:
            a = accepted(p, t, i)
            secs += costs["rows"][i + 1]
            t += a + 1
            rule.seen(i, a, probs)
        passes += 1
    return secs, passes


class Fixed:
    drafting = True

    def __init__(self, k):
        self.k = k

    def start(self, costs):
        pass

    def choose(self, probs):
        return self.k, self.k

    def seen(self, i, a, probs):
        pass


class Plain(Fixed):
    drafting = False

    def __init__(self):
        super().__init__(0)

    def choose(self, probs):
        return 0, 0


class Auto:
    """The rule of `Inkling::greedy_auto`, parameterised.

    Drafts one at a time; q_j = min(1, c * p_j), c the calibration (kept over predicted, prior `prior` / `prior`);
    stops after a draft with q under `stop_p`, or at `kmax`. Keeps the i (at least `kmin` when it drafted) with the
    most expected tokens a second, 1 + sum of prod q, over rows(i + 1) [+ draft(i) if `count_draft`], against a plain
    step; after `misses` passes in a row that kept nothing, `plain_run` plain steps (0: never). With `ledger` (0: off),
    the realised rate of each pass that drafted, over a plain step with taps, as an exponential mean (0.8, 0.2): once
    it holds two passes and is under 1, `ledger` plain steps with taps, then the mean starts again
    (`Calibrated::ledger` of llvq-llm/src/decode/auto.rs).
    """
    drafting = True

    # The defaults are the tuned rule, AutoK::TUNED of llvq-llm/src/inkling/draft.rs (test tuned_rule_is_the_one_default).
    def __init__(self, kmax=5, stop_p=0.8, plain_run=0, misses=2, kmin=0, prior=8.0, count_draft=False, miss_kind="rate",
                 ledger=0):
        self.kmax, self.stop_p, self.plain_run, self.misses_max = kmax, stop_p, plain_run, misses
        self.kmin, self.prior, self.count_draft, self.miss_kind = kmin, prior, count_draft, miss_kind
        self.ledger = ledger

    def start(self, costs):
        self.c = costs
        self.kept, self.pred = self.prior, self.prior
        self.left, self.misses, self.first = 0, 0, True
        self.idle, self.lmean, self.ln = 0, 0.0, 0

    def choose(self, probs):
        self._looked = 0
        if self.first:
            self.first = False
            return 0, 0
        if self.left > 0:
            self.left -= 1
            return 0, 0
        if self.idle > 0:
            self.idle -= 1
            return 0, 0
        cal = self.kept / self.pred
        run, expect = 1.0, 1.0
        best, best_rate = (0, 1.0 / self.c["plain_t"]) if self.kmin == 0 else (None, float("-inf"))
        looked = 0
        for j, p in enumerate(probs[: self.kmax], start=1):
            q = min(1.0, cal * p)
            run *= q
            expect += run
            looked = j
            cost = self.c["rows"][j + 1] + (self.c["draft"][j] if self.count_draft else 0.0)
            rate = expect / cost
            if j >= self.kmin and rate > best_rate:
                best, best_rate = j, rate
            if q < self.stop_p and j >= self.kmin:
                break
        self._looked = looked
        return (looked if best is None else best), looked

    def _ledger(self, r):
        if not self.ledger:
            return
        self.lmean = r if self.ln == 0 else 0.8 * self.lmean + 0.2 * r
        self.ln += 1
        if self.ln >= 2 and self.lmean < 1.0:
            self.idle, self.ln = self.ledger, 0

    def seen(self, i, a, probs):
        if i == 0:
            if self._looked:
                self._miss()
                self._ledger(self.c["plain_t"] / (self.c["draft"][self._looked] + self.c["plain_t"]))
            return
        for j in range(min(a + 1, i)):
            self.pred += probs[j]
            self.kept += 1.0 if j < a else 0.0
        # as the card: the pass's tokens over its drafting and its rows pass, against a plain step
        spent = self.c["draft"][self._looked] + self.c["rows"][i + 1]
        bad = (a == 0) if self.miss_kind == "zero" else ((a + 1) / spent < 1.0 / self.c["plain_t"])
        self._ledger((a + 1) * self.c["plain_t"] / spent)
        if bad:
            self._miss()
        else:
            self.misses = 0

    def _miss(self):
        self.misses += 1
        if self.plain_run and self.misses >= self.misses_max:
            self.left, self.misses = self.plain_run, 0


def ratio(p, costs, rule):
    s, _ = replay(p, costs, rule)
    s0, _ = replay(p, costs, Plain())
    return s0 / s


def main():
    mode, path = sys.argv[1], sys.argv[2]
    costs, prompts = load(path, sys.argv[3] if len(sys.argv) > 3 else None)
    print("costs: plain %.2f ms, plain+taps %.2f ms; rows %s; draft %s" % (
        1e3 * costs["plain"], 1e3 * costs["plain_t"],
        {t: round(1e3 * v, 1) for t, v in sorted(costs["rows"].items())}, [round(1e3 * d, 2) for d in costs["draft"]]))
    if mode == "check":
        errs = []
        for p in prompts:
            for arm, (ntok, sec) in sorted(p["measured"].items()):
                if arm[0] in "ws" and arm[1:].isdigit():
                    s, _ = replay(p, costs, Fixed(int(arm[1:])))
                    e = s / sec - 1.0
                    errs.append(abs(e))
                    print(f"  {p['kind']:9s} {p['id']:16s} {arm}: replayed {s:.3f} s, measured {sec:.3f} s, {100 * e:+.1f} %")
        print(f"median |error| {100 * statistics.median(errs):.1f} %, max {100 * max(errs):.1f} %")
        return
    if mode == "tune":
        fit = [p for p in prompts if p["id"] in FIT]
        held = [p for p in prompts if p["id"] not in FIT]
        kinds = ("reasoning", "code", "chat")

        def table(rule_fn, ps):
            out = {}
            for k in kinds:
                rs = [ratio(p, costs, rule_fn()) for p in ps if p["kind"] == k]
                out[k] = statistics.median(rs) if rs else float("nan")
            return out

        def score(rule_fn, ps):
            # the worst usage of (auto - best fixed K), the gate's own form
            t = table(rule_fn, ps)
            best = {k: max(table(lambda kk=kk: Fixed(kk), ps)[k] for kk in range(1, 8)) for k in kinds}
            return min(t[k] - best[k] for k in kinds), t
        fixed = {kk: table(lambda kk=kk: Fixed(kk), fit) for kk in range(1, 8)}
        for kk, t in fixed.items():
            print(f"  fit fixed K={kk}: " + ", ".join(f"{k} x{v:.3f}" for k, v in t.items()))
        best = {k: max(fixed[kk][k] for kk in fixed) for k in kinds}
        results = []
        for kmax in (4, 5, 6, 7):
            for stop_p in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
                for plain_run in (0, 2, 4, 8):
                    for kmin in (0, 1, 2):
                        for prior in (2.0, 8.0):
                            for count_draft in (False, True):
                                fn = lambda: Auto(kmax, stop_p, plain_run, 2, kmin, prior, count_draft)
                                t = table(fn, fit)
                                worst = min(t[k] - best[k] for k in kinds)
                                results.append((worst, min(t.values()), (kmax, stop_p, plain_run, kmin, prior, count_draft), t))
        results.sort(key=lambda r: (-r[0], -r[1]))
        for w, lo, prm, t in results[:10]:
            print(f"  fit {prm}: worst gap {w:+.3f}, " + ", ".join(f"{k} x{v:.3f}" for k, v in t.items()))
        prm = results[0][2]
        chosen = lambda: Auto(prm[0], prm[1], prm[2], 2, prm[3], prm[4], prm[5])
        hb = {k: max(table(lambda kk=kk: Fixed(kk), held)[k] for kk in range(1, 8)) for k in kinds}
        th = table(chosen, held)
        print(f"held-out ({len(held)} prompts) with {prm}: " + ", ".join(
            f"{k} x{th[k]:.3f} (best fixed x{hb[k]:.3f}, gap {th[k] - hb[k]:+.3f})" for k in kinds))
        old = table(lambda: Auto(6, 0.25, 8, 2, 0, 2.0, False), held)
        print("held-out, the rule measured on job 6b1c92f5 (6, 0.25, 8, 0, 2, 0): " + ", ".join(f"{k} x{v:.3f}" for k, v in old.items()))
        for k in kinds:
            rs = sorted(round(ratio(p, costs, chosen()) - max(ratio(p, costs, Fixed(kk)) for kk in range(1, 8)), 3) for p in held if p["kind"] == k)
            print(f"held-out {k}, prompt by prompt, chosen rule minus that prompt's best fixed K: {rs}")
        tw3 = table(lambda: Fixed(3), held)
        print("held-out fixed K=3: " + ", ".join(f"{k} x{v:.3f}" for k, v in tw3.items()))
        return
    if mode == "ledger":
        # TUNED against TUNED with a ledger, every prompt of the record (fit and held-out), median by kind and worst
        kinds = ("reasoning", "code", "chat")
        rules = [("TUNED", lambda: Auto())] + [(f"ledger {n}", lambda n=n: Auto(ledger=n)) for n in (4, 8, 16, 32)]
        base = {p["id"]: ratio(p, costs, Auto()) for p in prompts}
        for name, fn in rules:
            rs = {p["id"]: ratio(p, costs, fn()) for p in prompts}
            med = {k: statistics.median([rs[p["id"]] for p in prompts if p["kind"] == k]) for k in kinds}
            worst = min(rs[i] - base[i] for i in rs)
            best = max(rs[i] - base[i] for i in rs)
            print(f"  {name:10s}: " + ", ".join(f"{k} x{v:.3f}" for k, v in med.items())
                  + f"; per prompt against TUNED from {worst:+.3f} to {best:+.3f}")
        return
    sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
