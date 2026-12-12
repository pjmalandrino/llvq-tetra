#!/usr/bin/env python3
"""Replay the copy gate of `--spec-draft copy-follow+head` on the record of the copy job (no card, no model).

The record (`inkrun-edit-base.json.gz` and `inkrun-held-base.json.gz` of ops/jobs/inkling-copy.sh, L40S, base, old
head path) holds every arm's emitted tokens and its pass log: (rows, drafts kept, seconds, seconds drafting) a pass.
The prompts' token ids are in the prompt files; the emitted ids in the gate round's plain runs (round 0, the timed
rounds do not write them and emit the same tokens). Every arm emits the plain tokens, so a copy's fate is known without a
model: its drafts are kept while they equal the plain tokens.

What is replayed exactly: the matcher (`copy.rs`, `propose_from` with follow), the copy rate and its pull back to
the prior, `copy_count`, the gate. What is not: the head's passes. A position where the gated loop drafts with the
head is priced by the auto arm's record: the auto pass that covers that position, from there to its end, at its
seconds a token. So the replay of a gate that never opens is the auto arm, and of a gate always open it should come
near the measured copy-follow+head arm (`check`, printed first: it is how far to trust the rest).

Costs: a copied pass of T rows at the median logged pass of T rows of the copy-follow+head arm (drafting 0), and
copy_count's plain step at the median one-row pass of that arm; T missing there: the copy-follow arm's.

The fused drafter (`--draft-path fused`) is not in this record. It shortens the head's passes only; the ratio over
auto-fused is computed with the head's seconds divided by the fused factor of the headline job (`--fused`, default
1.068, reasoning, `docs/mesures/inkling-nuit-cuda-2026-12-12.txt`), the same factor on both sides.

Variants: `+vh` also asks a copy to beat the head's recent rate (tokens a second of its last passes, 0.8/0.2 running
mean) rather than a plain step. Refused: once the head wins, the copy rate is never measured again and an edit can
lose every copy (open24/close2+vh at x1.00 on edits).

The served gate is open64/close3 (`CopyGate::DEFAULT` in llvq-llm/src/inkling/copy.rs).

Usage: copy_gate_replay.py <copy job raw dir> <prompt file> [<prompt file> ...] [--fused F]
"""
import gzip
import json
import os
import statistics
import sys

ROWS_MAX = 8
N_MIN, N_MAX = 2, 4
COPY_PRIOR = (3.0, 4.0)
COPY_FORGET = 0.95
STOP = 200010


def propose(text, k, n_min=N_MIN, n_max=N_MAX):
    ln = len(text)
    for n in range(n_max, n_min - 1, -1):
        if n >= ln:
            continue
        suf = text[ln - n:]
        for end in range(ln - 1, n - 1, -1):
            if text[end - n:end] == suf:
                return n, end, text[end:min(ln, end + k)]
    return None


def propose_from(text, k, prefer):
    ln = len(text)
    if prefer is not None and prefer < ln:
        n = 0
        while n < N_MAX and n < prefer and text[prefer - 1 - n] == text[ln - 1 - n]:
            n += 1
        if n >= N_MIN:
            return n, prefer, text[prefer:min(ln, prefer + k)]
    return propose(text, k)


def match_len(text, src, cap):
    """Tokens before `src` equal to the text's last tokens, at most `cap` (the gate's evidence)."""
    ln, n = len(text), 0
    while n < cap and n < src and text[src - 1 - n] == text[ln - 1 - n]:
        n += 1
    return n


def passes_of(run):
    """(start position, tokens emitted, seconds, is a copied pass) a pass; position = index of the anchor."""
    out, p = [], 0
    for rows, kept, s, d in run["pass_log"]:
        out.append((p, kept + 1, s + d, rows > 1 and d == 0.0))
        p += kept + 1
    return out


class Gate:
    """`always`: every pass consults the copy (the measured arm). Otherwise open when the evidence reaches
    `open_at`, closed after `close_after` consulted passes in a row that kept no copied draft."""

    def __init__(self, open_at=None, close_after=None):
        self.open_at, self.close_after = open_at, close_after
        self.open = open_at is None
        self.misses = 0

    def see(self, evidence):
        if self.open_at is not None and not self.open and evidence >= self.open_at:
            self.open, self.misses = True, 0

    def result(self, copied_kept):
        if self.open_at is None:
            return
        self.misses = 0 if copied_kept else self.misses + 1
        if self.misses >= self.close_after:
            self.open, self.misses = False, 0


def replay(prompt, tokens, auto_passes, costs, gate, cap=128, log=None, vs_head=False):
    """Seconds of head time and of copied time, and the copied passes, of the gated loop on one generation."""
    max_new = len(tokens)
    # Auto's record, a token at a time: position -> (end of the covering pass, seconds a token).
    cover = {}
    for (p, n, s, _) in auto_passes:
        for j in range(p, p + n):
            cover[j] = (p + n, s / n)
    t_head = t_copy = 0.0
    n_copy = opened = 0
    copy_acc = list(COPY_PRIOR)
    head_rate = None
    source = None
    text = list(prompt)
    p = 0
    text.append(tokens[0])
    first = True
    while p + 1 < max_new:
        if first:
            # The first step is plain in every arm: priced by auto's record.
            end, spt = cover[p]
            t_head += spt
            p += 1
            text.append(tokens[p])
            first = False
            continue
        room = min(ROWS_MAX - 1, max_new - (p + 1))
        prefer = None if source is None else source[0] + len(text) - source[1]
        c = propose_from(text, room, prefer)
        did = False
        if c is not None:
            n_m, frm, toks = c
            source = (frm, len(text))
            was = gate.open
            gate.see(match_len(text, frm, cap))
            opened += (not was) and gate.open
            if gate.open:
                copy_acc = [COPY_FORGET * copy_acc[i] + (1 - COPY_FORGET) * COPY_PRIOR[i] for i in range(2)]
                q = copy_acc[0] / copy_acc[1]
                n = copy_count(costs, q, len(toks), head_rate if vs_head else None)
                if n > 0:
                    a = 0
                    while a < n and p + 1 + a < max_new and toks[a] == tokens[p + 1 + a]:
                        a += 1
                    copy_acc[0] += a
                    copy_acc[1] += min(a + 1, n)
                    t_copy += costs["rows"][n + 1]
                    n_copy += 1
                    gate.result(a > 0)
                    if log is not None:
                        log.append((p, n, a, costs["rows"][n + 1], sum(cover[j][1] for j in range(p, p + a + 1))))
                    step = min(a + 1, max_new - 1 - p)
                    for j in range(1, step + 1):
                        text.append(tokens[p + j])
                    p += step
                    did = True
        if not did:
            end, spt = cover[p]
            head_rate = 1.0 / spt if head_rate is None else 0.8 * head_rate + 0.2 / spt
            t_head += spt * (end - p)
            for j in range(p + 1, min(end, max_new - 1) + 1):
                text.append(tokens[j])
            p = end
    return t_head, t_copy, n_copy, opened


def copy_count(costs, q, n, head_rate=None):
    best = (max(1.0 / costs["plain"], head_rate or 0.0), 0)
    keep = expect = 1.0
    for i in range(1, n + 1):
        keep *= q
        expect += keep
        rate = expect / costs["rows"][i + 1]
        if rate > best[0]:
            best = (rate, i)
    return best[1]


def load(job, name):
    return json.load(gzip.open(os.path.join(job, name)))


def main(argv):
    fused = 1.068
    if "--fused" in argv:
        i = argv.index("--fused")
        fused = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    job, pfiles = argv[1], argv[2:]
    prompts = {}
    for f in pfiles:
        for p in json.load(open(f))["prompts"]:
            prompts[p["id"]] = p["ids"]
    recs = [load(job, "inkrun-edit-base.json.gz"), load(job, "inkrun-held-base.json.gz")]
    every = [x for r in recs for x in r["runs"]]
    # Token ids are written in the gate round (0) only; every drafted run emits the plain tokens (gate green).
    ids = {x["id"]: x["token_ids"] for x in every if x["round"] == 0 and x["arm"] == "plain"}
    runs = [dict(x, token_ids=ids[x["id"]]) for x in every if x["round"] > 0]
    med = statistics.median
    ch = [x for x in runs if x["arm"] == "auto-copy-follow+head"]
    cf = [x for x in runs if x["arm"] == "auto-copy-follow"]
    rows = {}
    for src in (ch, cf):
        by = {}
        for x in src:
            for (t, _, s, d) in x["pass_log"]:
                if t > 1 and d == 0.0:
                    by.setdefault(t, []).append(s)
        for t, v in by.items():
            rows.setdefault(t, med(v))
    plain1 = med([s for x in ch for (t, _, s, d) in x["pass_log"] if t == 1])
    for t in range(2, ROWS_MAX + 1):
        if t not in rows:
            rows[t] = rows[max(u for u in rows if u < t)] if any(u < t for u in rows) else plain1 * (1 + 0.3 * (t - 1))
    costs = {"plain": plain1, "rows": rows}
    print("costs (ms): plain %.2f, rows %s" % (1e3 * plain1, {t: round(1e3 * v, 2) for t, v in sorted(rows.items())}))

    gates = [("always", None, None, False), ("always+vh", None, None, True)]
    gates += [(f"open{o}/close{c}", o, c, False) for o in (8, 16, 24, 32, 40, 48, 64, 96) for c in (2, 3, 4, 6)]
    gates += [(f"open{o}/close3+vh", o, 3, True) for o in (16, 32, 64)]
    kinds = ("edit", "reasoning", "code", "chat")
    # per (gate, kind, round): head seconds, copy seconds; auto's seconds; measured copy+head seconds
    table = {}
    meas = {}
    for x in runs:
        if x["arm"] not in ("auto", "auto-copy-follow+head"):
            continue
        meas.setdefault((x["kind"], x["round"], x["arm"]), 0.0)
        meas[(x["kind"], x["round"], x["arm"])] += x["decode_s"]
    autos = [x for x in runs if x["arm"] == "auto"]
    for name, o, c, v in gates:
        for x in autos:
            ap = passes_of(x)
            th, tc, nc, op = replay(prompts[x["id"]], x["token_ids"], ap, costs, Gate(o, c), vs_head=v)
            k = (name, x["kind"], x["round"])
            a = table.setdefault(k, [0.0, 0.0, 0.0, 0, 0])
            a[0] += th
            a[1] += tc
            a[2] += sum(s for (_, _, s, _) in ap)
            a[3] += nc
            a[4] += op
    rounds = sorted({x["round"] for x in autos})

    def ratios(name, kind, f):
        out = []
        for rd in rounds:
            th, tc, ta, _, _ = table[(name, kind, rd)]
            out.append((ta / f) / (th / f + tc))
        return out

    print("\ncheck: gate always open, replayed against measured copy-follow+head over auto (base head)")
    for kind in kinds:
        m = [meas[(kind, rd, "auto")] / meas[(kind, rd, "auto-copy-follow+head")] for rd in rounds]
        print("  %-9s replayed x%.3f, measured x%.3f" % (kind, med(ratios("always", kind, 1.0)), med(m)))
    print("\nover auto, base head | fused head (f=%.3f): median [min, max] of the rounds, copied passes, openings" % fused)
    for name, _, _, _ in gates:
        cells = []
        for kind in kinds:
            r0 = ratios(name, kind, 1.0)
            r1 = ratios(name, kind, fused)
            nc = table[(name, kind, rounds[0])][3]
            op = table[(name, kind, rounds[0])][4]
            cells.append("%s %.3f|%.3f [%.3f] c%d o%d" % (kind[:4], med(r0), med(r1), min(r1), nc, op))
        print("  %-15s %s" % (name, "  ".join(cells)))


if __name__ == "__main__":
    main(sys.argv)
