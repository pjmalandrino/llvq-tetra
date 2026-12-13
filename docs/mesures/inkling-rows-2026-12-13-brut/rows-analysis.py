"""Every *computed* figure of docs/mesures/inkling-rows-2026-12-13.txt, from this directory's raw files.

Python standard library only. Run: python3 -I rows-analysis.py <this directory> > rows-analysis.txt
Reads serve-*.json (the servers' answers), inkrun-spec.json.gz (the per-pass records, pass_log: rows, accepted,
verify seconds, drafting seconds) and inkrun-rows.json (the drained rows A/B and its kernel census).
"""
import gzip
import json
import statistics as st
import sys

B = sys.argv[1]
KINDS = ["reasoning", "code", "chat", "edit"]
ARMS = ["plain", "s0", "s1", "s2", "s3"]


def rng(xs):
    return f"[{min(xs):.3f}, {max(xs):.3f}]"


print("== 1. servers: tok/s = eval_count / eval_duration summed over a kind's prompts, timed rounds 1 to 3")
tps = {}
for a in ARMS:
    d = json.load(open(f"{B}/serve-{a}.json"))
    for k in KINDS:
        per = []
        for r in (1, 2, 3):
            xs = [x for x in d if x["round"] == r and x["kind"] == k and x["what"] == "first"]
            per.append(sum(x["eval_count"] for x in xs) / sum(x["eval_duration"] for x in xs) * 1e9)
        tps[(a, k)] = per
for k in KINDS:
    print(f"   {k:9s} " + "  ".join(f"{a} {st.median(tps[(a, k)]):.2f} [{min(tps[(a, k)]):.2f}, {max(tps[(a, k)]):.2f}]" for a in ARMS))
for a, b in [("s1", "s0"), ("s2", "s1"), ("s3", "s2"), ("s2", "s0"), ("s3", "s0"),
             ("s0", "plain"), ("s1", "plain"), ("s2", "plain"), ("s3", "plain")]:
    cells = []
    for k in KINDS:
        q = [x / y for x, y in zip(tps[(a, k)], tps[(b, k)])]
        cells.append(f"{k} x{st.median(q):.3f} {rng(q)}")
    print(f"   {a} over {b}: " + ", ".join(cells))
ref = {"reasoning": 129.13, "code": 92.17, "chat": 86.01, "edit": 170.87}
print("   s0 against the int8 head server of inkling-dflash2-card-2026-12-13: " +
      ", ".join(f"{k} {st.median(tps[('s0', k)]) / ref[k] - 1:+.2%}" for k in KINDS))

spec = json.load(gzip.open(f"{B}/inkrun-spec.json.gz"))
runs = [r for r in spec["runs"] if r["round"] >= 1]
print()
print("== 2. V(rows) inside the loop: median verify ms of a pass by rows, fixed-k arms, timed round")
for fam in ("w", "s"):
    cells = []
    for k in (1, 3, 5, 7):
        v = [p[2] for r in runs if r["arm"] == f"{fam}{k}" for p in r["pass_log"] if p[0] == k + 1]
        cells.append(f"{k + 1} rows {st.median(v) * 1e3:.2f} ms ({len(v)})")
    print(f"   {fam}: " + ", ".join(cells))


def anchors(pl):
    pos, out = 1, []
    for p in pl:
        out.append((pos, p))
        pos += (p[1] + 1) if p[0] > 1 else 1
    return out


print()
print("== 3. the STEADY rule's plain steps (inkrun auto arms run STEADY, wide rows, pick on the card), timed round")
print("   a plain step is a pass of 1 row; the first two of a generation are taken by the rule (the first unpriced)")
tot_extra = tot_matched = tot_acc = 0
for arm in ("auto", "auto-copy-gate+head"):
    for k in ("reasoning", "code", "chat"):
        for r in [r for r in runs if r["arm"] == arm and r["kind"] == k]:
            pl = r["pass_log"]
            w1 = [x for x in runs if x["arm"] == "w1" and x["id"] == r["id"]][0]
            wa = {pos: p for pos, p in anchors(w1["pass_log"])}
            an = anchors(pl)
            extra = [(pos, p) for i, (pos, p) in enumerate(an) if p[0] == 1 and i >= 2]
            matched = [wa[pos][1] for pos, _ in extra if pos in wa]
            agree = sum((p[1] >= 1) == (wa[pos][1] >= 1) for pos, p in an if p[0] >= 2 and pos in wa)
            n_agree = sum(1 for pos, p in an if p[0] >= 2 and pos in wa)
            two = [p for _, p in an if p[0] == 2]
            plain_ms = st.median([p[2] for _, p in extra]) * 1e3 if extra else float("nan")
            if arm == "auto" and k != "reasoning":
                tot_extra += len(extra)
                tot_matched += len(matched)
                tot_acc += sum(matched)
            print(f"   {arm:20s} {k:9s} {r['id']:16s} passes {len(pl):3d}, plain {sum(1 for p in pl if p[0] == 1):2d} "
                  f"(first {pl[0][2] * 1e3:.2f} ms, second {pl[1][2] * 1e3:.2f} ms, later {len(extra):2d} at median "
                  f"{plain_ms:.2f} ms); later ones where w1 verified a draft at the same position {len(matched)}, "
                  f"that draft kept {sum(matched)}; 2-row passes {len(two)}, verify {st.median([p[2] for p in two]) * 1e3:.2f} ms "
                  f"+ drafting {st.median([p[3] for p in two]) * 1e3:.2f} ms; first-draft agreement with w1 {agree}/{n_agree}; "
                  f"{r['decode_s'] / r['tokens'] * 1e3:.2f} ms a token")
print(f"   auto, code and chat: {tot_extra} later plain steps, {tot_matched} matched to a w1 pass, its draft kept at {tot_acc}")
plain_arm = [p[2] for r in runs if r["arm"] == "plain" for p in r["pass_log"][2:]]
print(f"   plain arm, steps after the second: median {st.median(plain_arm) * 1e3:.2f} ms over {len(plain_arm)}")
print("   the forced second plain step: its time less the arm's mean ms a token, as a share of the answer's decode time")
print("   (*estimated*: a drafted pass in its place is taken to deliver tokens at the arm's mean rate)")
for k in ("reasoning", "code", "chat"):
    rs = [r for r in runs if r["arm"] == "auto" and r["kind"] == k]
    share = [(r["pass_log"][1][2] - r["decode_s"] / r["tokens"]) / r["decode_s"] for r in rs]
    print(f"   {k:9s} " + ", ".join(f"{s:.2%}" for s in share))

rows = json.load(open(f"{B}/inkrun-rows.json"))
print()
print("== 4. kernel census of one drained call (--kernel-times on), ms and launches; dseq is 8 one-row steps")
fams = {
    "experts wide": ["moe_slots_wide_gu", "moe_slots_wide_down"],
    "experts shared": ["moe_shared_wide_gu", "moe_shared_wide_down", "moe_union_build"],
    "experts one-row step": ["moe_tetra_gu", "moe_tetra_down"],
}
for c in rows["contexts"]:
    cen = c["census"]
    print(f"   context {c['context']}")
    for a in ("dseq", "w1", "s1", "w2", "s2", "w4", "s4", "w8", "s8"):
        ks = {x["kernel"]: x for x in cen[a]["kernels"]}
        total = sum(x["seconds"] for x in ks.values())
        parts = []
        for name, members in fams.items():
            s = sum(ks[m]["seconds"] for m in members if m in ks)
            if s:
                parts.append(f"{name} {s * 1e3:.3f}")
        rest = total - sum(ks[m]["seconds"] for ms in fams.values() for m in ms if m in ks)
        print(f"     {a:4s} total {total * 1e3:7.3f} ms, {cen[a]['counted_launches']} launches; "
              + ", ".join(parts) + f"; the rest {rest * 1e3:.3f}")
