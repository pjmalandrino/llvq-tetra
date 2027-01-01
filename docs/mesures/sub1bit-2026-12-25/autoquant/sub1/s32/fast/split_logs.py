"""Split of the S1 span from the stored logs only. No model, no torch. usage: split_logs.py"""
import re, os, json, numpy as np
from pathlib import Path
P = Path.home() / "llvq-sub1bit-runs/autoquant/sub1/prices"
EV, SP = [], {}
for tag, f, lo in (("attnA", "box_attn", 0), ("mlpA", "box_mlp", 0), ("attnB", "boxB_attn", 16), ("mlpB", "boxB_mlp", 16)):
    kind, hi = tag[:-1], (15 if lo == 0 else 27)
    txt = (P / f"log{'B' if lo else ''}_{kind}.txt").read_text()
    blk = {int(L): (float(t), float(s)) for t, L, s in re.findall(rf"\[ *([\d.]+)\] {kind} block (\d+) .*?, ?(\d+) s, peak", txt)} or \
          {int(L): (float(t), float(s)) for t, L, s in re.findall(rf"\[ *([\d.]+)\] {kind} block (\d+) .*?\}} (\d+) s, peak", txt)}
    off = np.median([os.stat(P / f"blocks/{kind}_{L:02d}.npz").st_mtime - blk[L][0] for L in range(lo, hi + 1)])     # process clock -> wall
    end = float(re.search(r"\[ *([\d.]+)\] \w+ DONE", txt)[1]); SP[tag] = dict(off=off, end=end, blocks=blk)
    prev_metric = 0.
    for line in (P / f"{f}.log").read_text().splitlines():
        m = re.match(r"\[ *([\d.]+)\] block (\d+) (.*)", line)
        if not m: continue
        t, L, s = float(m[1]), int(m[2]), m[3]
        c = re.match(r"(q|k|v|o|gate\+up|down): .*\| ([\d.]+) s$", s); r = re.match(r"(refit o|solve down): .*, ([\d.]+) s$", s)
        if c: EV.append((off + t, float(c[2]), "code " + c[1], tag, L, "b/w 0.000" in s))
        elif r: EV.append((off + t, float(r[2]), r[1], tag, L, False))
        elif s.startswith("metric:"):
            x = float(re.search(r"; (\d+) s so far", s)[1]); EV.append((off + t, x - prev_metric, "metric", tag, L, False)); prev_metric = x
EV.sort(); t0 = min(s["off"] for s in SP.values()); t1 = max(s["off"] + s["end"] for s in SP.values())
print(f"span of the four processes from their own clocks {t1 - t0:.0f} s")
kinds = sorted({e[2] for e in EV}); print(f"{'phase (seconds, waits included)':34s}" + "".join(f"{p:>9s}" for p in SP))
for k in kinds: print(f"{k:34s}" + "".join(f"{sum(e[1] for e in EV if e[2] == k and e[3] == p):9.0f}" for p in SP))
for p, s in SP.items(): s["inb"] = sum(b[1] for b in s["blocks"].values()); s["named"] = sum(e[1] for e in EV if e[3] == p)
print(f"{'in one_block':34s}" + "".join(f"{s['inb']:9.0f}" for s in SP.values()))
print(f"{'in one_block, not in a named phase':34s}" + "".join(f"{s['inb'] - s['named']:9.0f}" for s in SP.values()))
print(f"{'outside one_block (start, advance)':34s}" + "".join(f"{s['end'] - s['inb']:9.0f}" for s in SP.values()))
# the lock is exclusive: a call that ends at e and began to ask at e - d held it from max(e - d, previous release)
prev, hold, held = 0., {}, 0.; H = []
for e, d, k, p, L, skip in EV:
    if not k.startswith("code") or skip: continue
    h = e - max(e - d, prev); H.append((e, h, k, p, L)); prev = max(prev, e); hold.setdefault((k, p[:-1]), []).append(h); held += h
print(f"\ncoder lock held at most {held:.0f} s = {held / (t1 - t0):.1%} of the span, in {len(H)} calls; waits {sum(e[1] for e in EV if e[2].startswith('code') and not e[5]) - held:.0f} s summed over processes")
for (k, p), v in sorted(hold.items()): print(f"   {k:14s} {len(v):4d} calls, {sum(v):6.0f} s, median {np.median(v):5.1f}, 10-90 % {np.percentile(v, 10):5.1f} {np.percentile(v, 90):5.1f}")
b0 = SP["attnB"]["off"]; bend = max(SP[x]["off"] + SP[x]["end"] for x in ("attnB", "mlpB"))
for n, a, b in (("two processes, before shard B", t0, b0), ("four processes", b0, SP["mlpA"]["off"] + SP["mlpA"]["end"]), ("last hour's tail, attention alone", bend, t1)):
    x = sum(max(0, min(e, b) - max(e - h, a)) for e, h, *_ in H); print(f"   {n:36s} {b - a:6.0f} s, lock held {x / (b - a):.0%}")
# the quiet end: attnA blocks 14 and 15 with nobody else
for L in (14, 15):
    ev = [e for e in EV if e[3] == "attnA" and e[4] == L]; d = SP["attnA"]["blocks"][L][1]; g = lambda s: sum(e[1] for e in ev if e[2].startswith(s))
    print(f"   attention block {L}, alone on the machine: {d:.0f} s = coder {g('code'):.0f}, metric {g('metric'):.0f}, refit o {g('refit'):.0f}, rest {d - g('code') - g('metric') - g('refit'):.0f}")
# the time between two log lines, named by the code between them (s1.py, one_block)
G = {}; Q = {}
for p in SP:
    ev = [e for e in EV if e[3] == p]; att = p.startswith("attn"); last = None
    for i, e in enumerate(ev):
        s = e[0] - e[1] - (last[0] if last and last[4] == e[4] else SP[p]["off"] + SP[p]["blocks"][e[4]][0] - SP[p]["blocks"][e[4]][1])
        if e[2] == "metric": continue                               # logged after q, k, v; its time sits before q
        if last is None or last[4] != e[4]: n = "1 block start: originals, mid, first Hessian (metric removed)"
        elif e[2] in ("refit o", "solve down") and last[2] == ("code v" if att else "code gate+up"): n = "2 Hessian of the last matrix's input"
        elif last[2] in ("refit o",) and e[2] == "refit o" or (last[2] == "code o") or (last[2] == "code down"): n = "3 tail of the cell (16 windows), restore"
        else: n = "5 between coder calls"
        if n[0] == "1" and att: s -= next(x[1] for x in ev if x[2] == "metric" and x[4] == e[4])
        G.setdefault(n, {}).setdefault(p, []).append(s); Q.setdefault((p, e[4], n), []).append(s)
        if i + 1 == len(ev) or next((x for x in ev[i + 1:] if x[2] != "metric"), (0,) * 5)[4] != e[4]:
            s = SP[p]["off"] + SP[p]["blocks"][e[4]][0] - e[0]; n = "4 last tail, KL reading of all the cells, save"; G.setdefault(n, {}).setdefault(p, []).append(s); Q.setdefault((p, e[4], n), []).append(s)
        last = e
print(f"\n{'between the named phases, seconds':64s}" + "".join(f"{p:>8s}" for p in SP))
for n in sorted(G): print(f"{n:64s}" + "".join(f"{sum(G[n].get(p, [0])):8.0f}" for p in SP))
print("\nattention, blocks 13 to 15 of the first process: the machine is quiet from block 14 on")
for L in (13, 14, 15): print(L, {n[2:32]: [round(x, 1) for x in Q["attnA", L, n]] for n in sorted(G) if ("attnA", L, n) in Q})
print("MLP, blocks 0 to 2 of the first process: two processes on the machine")
for L in (0, 1, 2): print(L, {n[2:32]: [round(x, 1) for x in Q["mlpA", L, n]] for n in sorted(G) if ("mlpA", L, n) in Q}, "solve", [e[1] for e in EV if e[3] == "mlpA" and e[4] == L and e[2] == "solve down"])
