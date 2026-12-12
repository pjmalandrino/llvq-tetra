#!/usr/bin/env python3
"""Bound approximate verification for `--spec-k auto` on the record of `inkrun --spec-trace` (no card, no model).

Approximate verification keeps a draft that is not the target's first choice when it is among the target's top 2 or
top 3, or within a factor r of the first choice's probability. Replaying it needs, at the position of each miss, the
rank or the probability the target gives the draft. Section 0 of this script lists what the records hold: none of them
holds the target's top-k or its probabilities (the trace holds the drafter's first choice and the drafter's
probability of it; the headline jobs hold tokens and pass logs). So the acceptance rules cannot be told apart here.

What can be computed is a pair of bounds as a function of the rescue rate rho, the fraction of first misses whose
draft the relaxed rule would keep (top-2, top-3 and ratio r differ only by their rho, which no record gives):
  one  the first miss of a pass is kept with probability rho, and the next draft fails: the pass emits a + 2 tokens
       (a exact drafts, the kept draft, the pick of its row). A floor for a given rho, since later drafts of the same
       pass may also be kept on the diverged context.
  all  the first miss is kept with probability rho, and every later draft of the pass is kept: i + 1 tokens. A
       ceiling for a given rho at the draft lengths the rule chooses.
At rho = 1, `all` is the ceiling of any relaxed rule with today's drafter and rule: every pass keeps every draft.
The rule calibrates on what it kept, as the card would, so its chains lengthen when more is kept.

The trap: after a kept non-first draft the text diverges from the plain decode, and the next pass starts on a context
the record never saw. The replay reads the next pass from the plain record at the same position, a proxy. The
fraction of output that differs from plain decoding is everything after the first kept non-first draft; the script
reports that position and the substitutions a hundred tokens.

Costs come from one headline job's spec arms, as ops/inkling/tree_replay.py reads them (load_costs).

Usage: approx_replay.py <trace.json.gz> <headline levers job dir> [<other record dir> ...]
       (the extra dirs are only scanned by section 0)
"""
import glob
import gzip
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_sim import Auto, Plain, accepted  # noqa: E402
from tree_replay import coin, jload, load_costs, load_trace  # noqa: E402

KINDS = ("reasoning", "code", "chat")
BAR = 1.15
med = statistics.median


def scan(dirs):
    """Section 0: every key of every run of every JSON record, and the shape of `trace` where it is set."""
    seen = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*.json*"), recursive=True)):
            try:
                r = jload(f)
            except (OSError, ValueError):
                continue
            if not isinstance(r, dict) or "runs" not in r:
                continue
            keys = set()
            tr = None
            for x in r["runs"]:
                keys |= set(x)
                if x.get("trace") and tr is None:
                    tr = x["trace"]
            shape = "null" if tr is None else f"{len(tr)} positions x {len(tr[0])} drafts x {len(tr[0][0])} (token, p)"
            seen[os.path.relpath(f, os.path.commonpath(dirs))] = (sorted(keys), shape)
    hits = ("top", "logit", "prob", "rank", "alt", "second")
    for f, (keys, shape) in seen.items():
        sus = [k for k in keys if any(h in k for h in hits)]
        print(f"  {f}: trace {shape}; run fields that could hold target alternatives: {sus or 'none'}")
    allkeys = sorted(set().union(*(set(k) for k, _ in seen.values())))
    print(f"  union of run fields over {len(seen)} records: {allkeys}")


def replay(p, costs, rule, mode, rho, seed):
    """Seconds, passes, tokens, substitutions and the first substituted position of p under a relaxed rule."""
    toks, ch = p["tokens"], p["chains"]
    n = len(toks)
    t, secs, passes, subs, first = 0, 0.0, 0, 0, None
    rule.start(costs)
    while t < n - 1:
        probs = [q for (_, q) in ch[t]] if t < len(ch) else []
        i, looked = rule.choose(probs)
        i = min(i, n - 1 - t - 1) if i > 0 else 0
        secs += costs["draft"][looked] if looked else 0.0
        if i == 0:
            secs += costs["plain_t"] if rule.drafting else costs["plain"]
            t += 1
            rule.seen(0, 0, probs)
        else:
            a = accepted(p, t, i)
            kept = a
            if a < i and mode != "exact" and coin(seed, p["id"], t, rho):
                kept = a + 1 if mode == "one" else i
                subs += 1
                if first is None:
                    first = t + a + 1
            secs += costs["rows"][i + 1]
            t += min(kept + 1, n - 1 - t)
            rule.seen(i, kept, probs)
        passes += 1
    return secs, passes, n, subs, (first if first is not None else n)


def usage(prompts, costs, mode, rho, seeds):
    """Per usage: pooled ratio over exact auto, per-prompt ratios (median over seeds), tokens a pass, substitutions
    a hundred tokens, median fraction of output after the first substitution."""
    out = {}
    for k in KINDS:
        ps = [p for p in prompts if p["kind"] == k]
        pooled, per, tpp, sub100, after = [], {p["id"]: [] for p in ps}, [], [], []
        for sd in range(seeds):
            s = s0 = pas = tok = sb = 0.0
            for p in ps:
                a, b, n, su, fi = replay(p, costs, Auto(), mode, rho, sd)
                c, _, _, _, _ = replay(p, costs, Auto(), "exact", 0.0, sd)
                per[p["id"]].append(c / a)
                s, s0, pas, tok, sb = s + a, s0 + c, pas + b, tok + n, sb + su
                after.append(1.0 - fi / n)
            pooled.append(s0 / s)
            tpp.append(tok / pas)
            sub100.append(100.0 * sb / tok)
        pp = sorted(med(v) for v in per.values())
        out[k] = {"pooled": med(pooled), "per": pp, "tpp": med(tpp), "sub100": med(sub100), "after": med(after)}
    return out


def over_plain(prompts, costs):
    out = {}
    for k in KINDS:
        ps = [p for p in prompts if p["kind"] == k]
        s = s0 = pas = tok = 0.0
        for p in ps:
            a, b, n, _, _ = replay(p, costs, Auto(), "exact", 0.0, 0)
            pl = (n - 1) * costs["plain"]
            s, s0, pas, tok = s + a, s0 + pl, pas + b, tok + n
        out[k] = (s0 / s, tok / pas)
    return out


def main():
    trace, job = sys.argv[1], sys.argv[2]
    print("== 0. what the records hold")
    scan([os.path.dirname(trace), job] + sys.argv[3:])
    prompts, taps_ratio = load_trace(trace)
    print(f"\ntrace: {len(prompts)} prompts (" + ", ".join(
        f"{k} {sum(p['kind'] == k for p in prompts)}" for k in KINDS) + "), all read (nothing is tuned here)")
    settings = [(f"L40S {cfg}", load_costs(job, cfg, taps_ratio)) for cfg in ("base", "q8five")]
    for name, c in settings:
        print(f"costs {name}: plain {1e3 * c['plain']:.2f} ms, plain+taps {1e3 * c['plain_t']:.2f} ms; rows in plain "
              f"steps " + " ".join(f"{t}:{v / c['plain']:.2f}" for t, v in sorted(c["rows"].items()))
              + f"; draft(5) {1e3 * c['draft'][5]:.2f} ms")

    print("\n== 1. exact auto 5,0.8,0,0,8,0 replayed, ratio over plain (tokens a pass), 18 prompts")
    for name, c in settings:
        t = over_plain(prompts, c)
        print(f"  {name:12s} " + "  ".join(f"{k} x{t[k][0]:.3f} ({t[k][1]:.2f}/pass)" for k in KINDS))

    print("\n== 2. rho = 1: every first miss kept. Ratio over exact auto, pooled [per-prompt median, min..max]; "
          "tokens a pass; substitutions / 100 tokens; median share of output after the first substitution")
    for name, c in settings:
        for mode in ("one", "all"):
            t = usage(prompts, c, mode, 1.0, 1)
            for k in KINDS:
                u = t[k]
                print(f"  {name:12s} {mode:3s} {k:9s} x{u['pooled']:.3f} [{med(u['per']):.3f}, "
                      f"{u['per'][0]:.3f}..{u['per'][-1]:.3f}]  {u['tpp']:.2f}/pass  {u['sub100']:.1f} subs/100  "
                      f"{100 * u['after']:.0f} % after")

    print(f"\n== 3. rescue rate rho, 16 seeds: ratio over exact auto (pooled), floor `one` / ceiling `all`; bar x{BAR}")
    for name, c in settings:
        for rho in (0.25, 0.45, 0.6, 0.8, 1.0):
            lo = usage(prompts, c, "one", rho, 16)
            hi = usage(prompts, c, "all", rho, 16)
            print(f"  {name:12s} rho={rho:.2f}: " + "  ".join(
                f"{k} x{lo[k]['pooled']:.3f}..x{hi[k]['pooled']:.3f} ({lo[k]['sub100']:.1f}..{hi[k]['sub100']:.1f} "
                f"subs/100)" for k in KINDS))
        for k in ("reasoning", "chat"):
            need = {}
            for mode in ("one", "all"):
                need[mode] = next((r for r in [x / 20 for x in range(1, 21)]
                                   if usage(prompts, c, mode, r, 8)[k]["pooled"] >= BAR), None)
            print(f"  {name:12s} {k}: smallest rho (step 0.05, 8 seeds) reaching x{BAR}: floor `one` "
                  f"{need['one']}, ceiling `all` {need['all']}")


if __name__ == "__main__":
    main()
