#!/usr/bin/env python3
"""Replay tree verification against the chain of `--spec-k auto` on the record of `inkrun --spec-trace` (no card).

The trace (`inkrun-spec-trace.json.gz`, L4, base) holds, at every position, the drafter's chain of 7 first choices
and the drafter's probability of each. It holds no rank and no second choice: a sibling's hit is not in the record.
So a tree is replayed under an assumed rescue rate r, the probability that the second choice is the target's token
when the first choice missed: r = 1 is the upper bound, and the script reports the r a shape needs to pass a gate.

A tree here is the auto chain of i drafts plus siblings: a second choice at each depth j of a set S, optionally with
a continuation of c drafts under it. Rows: 1 + i + sum over S of (1 + c). A sibling without continuation needs no
drafter call (the second maximum of logits already computed); a continuation needs c more drafter steps. When the
chain first misses at depth j in S and the sibling hits, the pass gains 1 token (the sibling row's own pick) plus the
continuation drafts it keeps; the continuation is read, as a proxy, from the trace's fresh chain at that position
(drafted from the target's state, so an optimistic stand-in for a drafter continuing its own run).

Costs (seconds) come from one headline job's spec arms (`inkrun-spec-<cfg>.json.gz`, the timed round):
  plain    median logged step of the plain arm;
  plain_t  median one-row step of the auto arm (a plain step with its taps), else plain times the trace job's ratio;
  rows(T)  median logged pass of T rows of the s2, s3, s5 and auto arms; any other T from the job's rows-ab shape
           (s1, s4, s8, linear in between), shifted by the mean gap at the logged T;
  draft(j) a line through the median drafting seconds of the s2, s3 and s5 arms.

Usage: tree_replay.py <trace.json.gz> <headline job dir> [<headline job dir> ...]
"""
import gzip
import hashlib
import itertools
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_sim import Auto, Plain, accepted  # noqa: E402

HELD = {"gsm8k-test-0004", "gsm8k-test-0005", "mtbench-123", "mtbench-125", "mtbench-084", "mtbench-085"}
KINDS = ("reasoning", "code", "chat")
ROWS_MAX = 8
med = statistics.median


def jload(path):
    return json.load(gzip.open(path) if path.endswith(".gz") else open(path))


def load_trace(path):
    r = jload(path)
    kinds = {p["id"]: p["kind"] for p in r["prompts"]}
    runs = [x for x in r["runs"] if x["round"] == 0]
    prompts = [{"id": x["id"], "kind": kinds[x["id"]], "tokens": x["token_ids"], "chains": x["trace"]}
               for x in runs if x["arm"] == "trace"]
    plain = med([s for x in runs if x["arm"] == "plain" for (_, _, s, _) in x["pass_log"][3:]])
    plain_t = med([s for x in runs if x["arm"] == "trace" for (_, _, s, _) in x["pass_log"][3:]])
    return prompts, plain_t / plain


def load_costs(job, cfg, taps_ratio):
    r = jload(os.path.join(job, f"inkrun-spec-{cfg}.json.gz"))
    timed = max(x["round"] for x in r["runs"])
    runs = [x for x in r["runs"] if x["round"] == timed]
    plain = med([s for x in runs if x["arm"] == "plain" for (_, _, s, _) in x["pass_log"][3:]])
    one = [s for x in runs if x["arm"] == "auto" for (t, _, s, _) in x["pass_log"][3:] if t == 1]
    plain_t = med(one) if len(one) >= 20 else plain * taps_ratio
    logged, dpts = {}, {}
    for x in runs:
        if x["arm"] in ("s2", "s3", "s5", "auto"):
            for (t, _, s, d) in x["pass_log"][3:]:
                if t >= 2:
                    logged.setdefault(t, []).append(s)
            if x["arm"] != "auto":
                k = int(x["arm"][1:])
                dpts.setdefault(k, []).extend(d for (_, _, _, d) in x["pass_log"][3:])
    logged = {t: med(v) for t, v in logged.items() if len(v) >= 5}
    dp = sorted((k, med(v)) for k, v in dpts.items())
    (k0, d0), (k1, d1) = dp[0], dp[-1]
    slope = (d1 - d0) / (k1 - k0)
    draft = [0.0] + [d0 + slope * (j - k0) for j in range(1, 8)]
    rb = jload(os.path.join(job, f"inkrun-rows-{cfg}.json"))["contexts"][0]
    s = {int(a["arm"][1:]): a["median_seconds"] for a in rb["arms"] if a["arm"][0] == "s" and a["arm"][1:].isdigit()}
    dseq = next(a["median_seconds"] for a in rb["arms"] if a["arm"] == "dseq")
    shape = {}
    for t in range(1, ROWS_MAX + 1):
        lo = max(u for u in s if u <= t)
        hi = min(u for u in s if u >= t)
        shape[t] = s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (t - lo) / (hi - lo)
    gap = statistics.mean(logged[t] - shape[t] for t in logged)
    rows = {t: logged.get(t, shape[t] + gap) for t in range(1, ROWS_MAX + 1)}
    steps = {t: round(s[t] / dseq, 3) for t in sorted(s)}
    return {"plain": plain, "plain_t": plain_t, "rows": rows, "draft": draft, "slope": slope, "steps": steps,
            "logged": sorted(logged)}


def coin(seed, pid, t, r):
    if r >= 1.0:
        return True
    if r <= 0.0:
        return False
    h = hashlib.blake2b(f"{seed}/{pid}/{t}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0 ** 64 < r


class TreeAuto(Auto):
    """The tuned auto rule, choosing a chain of i drafts and a sibling set S by expected tokens a second.

    shape: 'chain' (S empty), 'd1', 'd12', 'd123' (siblings at the first depths), 'prob' (any S, chosen by the
    calibrated probabilities). cont: drafts under each sibling. r_hat: the rescue rate the rule assumes.
    free_rows: price a tree as the chain alone (a ceiling, not a build).
    """

    def __init__(self, shape="chain", cont=0, r_hat=1.0, free_rows=False, kmax=5, stop_p=0.8, plain_run=0,
                 misses=2, prior=8.0, miss_kind="rate"):
        super().__init__(kmax=kmax, stop_p=stop_p, plain_run=plain_run, misses=misses, prior=prior,
                         miss_kind=miss_kind)
        self.shape, self.cont, self.r_hat, self.free_rows = shape, cont, r_hat, free_rows

    def sets(self, i):
        if self.shape == "chain" or i == 0:
            return [()]
        if self.shape in ("d1", "d12", "d123"):
            m = {"d1": 1, "d12": 2, "d123": 3}[self.shape]
            return [(), tuple(range(1, min(m, i) + 1))]
        return [s for n in range(i + 1) for s in itertools.combinations(range(1, i + 1), n)]

    def rows_of(self, i, S):
        return 1 + i + len(S) * (1 + self.cont)

    def price(self, i, S):
        t = self.rows_of(i, S)
        rows = self.c["rows"][1 + i] if self.free_rows else self.c["rows"][t]
        return rows + len(S) * self.cont * self.c["slope"]

    def choose(self, probs):
        self._looked, self._S = 0, ()
        if self.first:
            self.first = False
            return 0, 0
        if self.left > 0:
            self.left -= 1
            return 0, 0
        cal = self.kept / self.pred
        qs = [min(1.0, cal * p) for p in probs[: self.kmax]]
        looked = 0
        for j, q in enumerate(qs, start=1):
            looked = j
            if q < self.stop_p:
                break
        qs = qs[:looked]
        P = [1.0]
        for q in qs:
            P.append(P[-1] * q)
        best, best_rate, best_S = 0, 1.0 / self.c["plain_t"], ()
        for i in range(1, looked + 1):
            base = sum(P[: i + 1])
            for S in self.sets(i):
                if self.rows_of(i, S) > ROWS_MAX:
                    continue
                gain = 0.0
                for j in S:
                    cont = 1.0
                    run = 1.0
                    for m in range(self.cont):
                        q = qs[j + m] if j + m < len(qs) else (qs[-1] if qs else 0.0)
                        run *= q
                        cont += run
                    gain += P[j - 1] * (1.0 - qs[j - 1]) * self.r_hat * cont
                rate = (base + gain) / self.price(i, S)
                if rate > best_rate:
                    best, best_rate, best_S = i, rate, S
        self._looked, self._S = looked, best_S
        return best, looked


def replay(p, costs, rule, r=1.0, seed=0):
    """Seconds and passes to emit p's tokens under a TreeAuto rule, with the rescue rate r."""
    toks, ch = p["tokens"], p["chains"]
    n = len(toks)
    t, secs, passes = 0, 0.0, 0
    rule.start(costs)
    while t < n - 1:
        probs = [q for (_, q) in ch[t]] if t < len(ch) else []
        i, looked = rule.choose(probs)
        S = getattr(rule, "_S", ())
        i = min(i, n - 1 - t - 1) if i > 0 else 0
        S = tuple(j for j in S if j <= i)
        secs += costs["draft"][looked] if looked else 0.0
        if i == 0:
            secs += costs["plain_t"] if rule.drafting else costs["plain"]
            t += 1
            rule.seen(0, 0, probs)
        else:
            a = accepted(p, t, i)
            adv = a + 1
            if a < i and (a + 1) in S and coin(seed, p["id"], t, r):
                adv += 1
                u = t + a + 1
                cont = getattr(rule, "cont", 0)
                if cont and u < len(ch) and u + 1 < n - 1:
                    k = 0
                    while k < cont and u + 1 + k < n - 1 and ch[u][k][0] == toks[u + 1 + k]:
                        k += 1
                    adv += k
            adv = min(adv, n - 1 - t)
            secs += rule.price(i, S) if hasattr(rule, "price") else costs["rows"][i + 1]
            t += adv
            rule.seen(i, a, probs)
        passes += 1
    return secs, passes, n


def table(prompts, costs, make, r=1.0, seeds=1):
    """Per usage: pooled ratio over plain (sum of plain seconds over sum of seconds) and tokens a pass."""
    out = {}
    for k in KINDS:
        ps = [p for p in prompts if p["kind"] == k]
        if not ps:
            continue
        rs, tp = [], []
        for sd in range(seeds):
            s = s0 = pas = tok = 0.0
            for p in ps:
                a, b, n = replay(p, costs, make(), r, sd)
                c, _, _ = replay(p, costs, Plain(), r, sd)
                s, s0, pas, tok = s + a, s0 + c, pas + b, tok + n
            rs.append(s0 / s)
            tp.append(tok / pas)
        out[k] = (med(rs), med(tp))
    return out


def fmt(t):
    return "  ".join(f"{k} x{t[k][0]:.3f} ({t[k][1]:.2f}/pass)" for k in KINDS if k in t)


def measured_auto(job, cfg):
    r = jload(os.path.join(job, f"inkrun-spec-{cfg}.json.gz"))
    timed = max(x["round"] for x in r["runs"])
    out = {}
    for k in KINDS:
        au = [x for x in r["runs"] if x["round"] == timed and x["arm"] == "auto" and x["kind"] == k]
        pl = [x for x in r["runs"] if x["round"] == timed and x["arm"] == "plain" and x["kind"] == k]
        rate = sum(x["tokens"] for x in au) / sum(x["decode_s"] for x in au)
        rate0 = sum(x["tokens"] for x in pl) / sum(x["decode_s"] for x in pl)
        out[k] = (rate / rate0, sum(x["tokens"] for x in au) / sum(x["passes"] for x in au))
    return out


def main():
    prompts, taps_ratio = load_trace(sys.argv[1])
    tune = [p for p in prompts if p["id"] not in HELD]
    held = [p for p in prompts if p["id"] in HELD]
    settings = []
    for job in sys.argv[2:]:
        card = "L40S" if "l40s" in job else "L4"
        for cfg in ("base", "q8five"):
            settings.append((f"{card} {cfg}", job, cfg, load_costs(job, cfg, taps_ratio)))
    print(f"trace: {len(prompts)} prompts, tune {len(tune)}, held-out {len(held)} ({sorted(HELD)})")
    print(f"trace job plain step with taps over plain: {taps_ratio:.3f}")
    for name, _, _, c in settings:
        print(f"costs {name}: plain {1e3 * c['plain']:.2f} ms, plain+taps {1e3 * c['plain_t']:.2f} ms ("
              f"{c['plain_t'] / c['plain']:.3f}); rows-ab s steps {c['steps']}; logged T {c['logged']}; rows in "
              f"plain steps " + " ".join(f"{t}:{v / c['plain']:.2f}" for t, v in sorted(c['rows'].items()))
              + f"; draft a step {1e3 * c['slope']:.2f} ms, draft(5) {1e3 * c['draft'][5]:.2f} ms")

    print("\n== 1. baseline: auto 5,0.8,0,0,8,0 replayed on the held-out six, against the same job's measured auto")
    for name, job, cfg, c in settings:
        rp = table(held, c, lambda: TreeAuto("chain"))
        ms = measured_auto(job, cfg)
        print(f"  {name:12s} replayed {fmt(rp)}")
        print(f"  {'':12s} measured {fmt(ms)}")
        print(f"  {'':12s} tokens a pass replayed/measured - 1: " + ", ".join(
            f"{k} {100 * (rp[k][1] / ms[k][1] - 1):+.1f} %" for k in KINDS) + "; ratio: " + ", ".join(
            f"{k} {100 * (rp[k][0] / ms[k][0] - 1):+.1f} %" for k in KINDS))

    shapes = [("chain", 0), ("d1", 0), ("d12", 0), ("d123", 0), ("prob", 0), ("d1", 1), ("d1", 2), ("d12", 1),
              ("prob", 1)]
    gate = next(s for s in settings if s[0] == "L40S q8five") if any(s[0] == "L40S q8five" for s in settings) else settings[0]

    print(f"\n== 2. upper bound r = 1 (every miss at a branched depth rescued), shapes picked on the tune {len(tune)}, "
          f"costs {gate[0]}")
    for sh, cont in shapes:
        t = table(tune, gate[3], lambda sh=sh, cont=cont: TreeAuto(sh, cont, 1.0))
        print(f"  tune {sh:5s} c={cont}: {fmt(t)}")
    print("  ceiling (every miss within the chain rescued by one token, rows priced as the chain alone):")
    t = table(tune, gate[3], lambda: TreeAuto("prob", 0, 1.0, free_rows=True))
    print(f"  tune ceiling      : {fmt(t)}")

    print("\n== 3. held-out six, r = 1 bound, every setting (ratio over plain, tokens a pass)")
    for name, _, _, c in settings:
        base = table(held, c, lambda: TreeAuto("chain"))
        print(f"  {name:12s} chain        : {fmt(base)}")
        for sh, cont in shapes[1:]:
            t = table(held, c, lambda sh=sh, cont=cont: TreeAuto(sh, cont, 1.0))
            print(f"  {name:12s} {sh:5s} c={cont}    : {fmt(t)}   over chain: " + ", ".join(
                f"{k} {100 * (t[k][0] / base[k][0] - 1):+.1f} %" for k in KINDS))
        t = table(held, c, lambda: TreeAuto("prob", 0, 1.0, free_rows=True))
        print(f"  {name:12s} ceiling      : {fmt(t)}   over chain: " + ", ".join(
            f"{k} {100 * (t[k][0] / base[k][0] - 1):+.1f} %" for k in KINDS))

    print(f"\n== 4. rescue rate r needed, {gate[0]}, held-out six, rule assumes r_hat = r, 16 seeds")
    base = table(held, gate[3], lambda: TreeAuto("chain"))
    for sh, cont in (("d1", 0), ("d12", 0), ("prob", 0), ("d1", 1)):
        row = []
        for r in (0.25, 0.35, 0.45, 0.6, 0.8, 1.0):
            t = table(held, gate[3], lambda sh=sh, cont=cont, r=r: TreeAuto(sh, cont, r), r=r, seeds=16)
            row.append(f"r={r}: reas {100 * (t['reasoning'][0] / base['reasoning'][0] - 1):+.1f} %, "
                       f"chat x{t['chat'][0]:.3f}")
        print(f"  {sh:5s} c={cont}: " + "; ".join(row))

    print(f"\n== 5. back-off (plain_run after `misses` bad passes), {gate[0]}; grid on the tune {len(tune)}, read on held-out")
    for name, _, _, c in settings:
        if name != gate[0]:
            continue
        b_tune = table(tune, c, lambda: TreeAuto("chain"))
        b_held = table(held, c, lambda: TreeAuto("chain"))
        res = []
        for pr in (0, 1, 2, 4, 8, 16, 32, 64):
            for ms in (1, 2, 3, 4):
                for mk in ("rate", "zero"):
                    if pr == 0 and (ms, mk) != (2, "rate"):
                        continue
                    t = table(tune, c, lambda pr=pr, ms=ms, mk=mk: TreeAuto("chain", plain_run=pr, misses=ms, miss_kind=mk))
                    loss = max(1 - t[k][0] / b_tune[k][0] for k in ("reasoning", "code"))
                    res.append((t["chat"][0], loss, (pr, ms, mk), t))
        ok = [x for x in res if x[1] <= 0.01]
        ok.sort(key=lambda x: -x[0])
        print(f"  tune baseline: {fmt(b_tune)}")
        for chat, loss, prm, t in ok[:6]:
            print(f"  tune plain_run={prm[0]} misses={prm[1]} {prm[2]}: chat x{chat:.3f}, worst loss reas/code {100 * loss:.1f} %")
        best_any = max(res, key=lambda x: x[0])
        print(f"  tune, best chat at any loss: {best_any[2]} chat x{best_any[0]:.3f}, loss {100 * best_any[1]:.1f} %")
        if ok:
            prm = ok[0][2]
            t = table(held, c, lambda: TreeAuto("chain", plain_run=prm[0], misses=prm[1], miss_kind=prm[2]))
            print(f"  held-out baseline: {fmt(b_held)}")
            print(f"  held-out {prm}: {fmt(t)}; over baseline " + ", ".join(
                f"{k} {100 * (t[k][0] / b_held[k][0] - 1):+.1f} %" for k in KINDS))
        # read only: the grid's best chat on the held-out six themselves (tuned on the test, an optimistic ceiling)
        hb = []
        for _, _, prm, _ in res:
            t = table(held, c, lambda prm=prm: TreeAuto("chain", plain_run=prm[0], misses=prm[1], miss_kind=prm[2]))
            loss = max(1 - t[k][0] / b_held[k][0] for k in ("reasoning", "code"))
            hb.append((t["chat"][0], loss, prm))
        top = max(hb, key=lambda x: x[0])
        top_ok = max((x for x in hb if x[1] <= 0.01), key=lambda x: x[0])
        print(f"  held-out ceiling over the whole grid (tuned on the test): best chat {top[2]} x{top[0]:.3f} "
              f"(loss {100 * top[1]:.1f} %); best within 1 % loss {top_ok[2]} x{top_ok[0]:.3f}")

    print(f"\n== 6. for scale, the drafter's price: chain auto with drafting at a fraction of its cost, {gate[0]}, held-out")
    for f in (1.0, 0.5, 0.0):
        c = dict(gate[3])
        c["draft"] = [d * f for d in gate[3]["draft"]]
        t = table(held, c, lambda: TreeAuto("chain"))
        print(f"  drafting x{f}: {fmt(t)}")


if __name__ == "__main__":
    main()
