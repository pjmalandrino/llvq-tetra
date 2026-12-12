#!/usr/bin/env python3
"""Read the `alternation` block of an inkrun report: per round, each arm's median step against arm 0's of the
same round; the median over rounds and the range formed round by round."""
import json, sys, statistics as S
r = json.load(open(sys.argv[1]))
a = r['alternation']; arms = ['+'.join(x) or 'none' for x in a['arms']]; t = a['median_step_seconds']
print(f"{sys.argv[1]}: {a['rounds']} rounds, blocks of {a['block']}")
base = [row[0] for row in t]
print(f"  {arms[0]:<28} median {S.median(base)*1e3:7.2f} ms  [{min(base)*1e3:.2f}, {max(base)*1e3:.2f}]")
for j in range(1, len(arms)):
    d = [(row[j] - row[0]) * 1e3 for row in t]
    q = [row[j] / row[0] for row in t]
    print(f"  {arms[j]:<28} median {S.median([row[j] for row in t])*1e3:7.2f} ms  delta {S.median(d):+7.3f} ms [{min(d):+.3f}, {max(d):+.3f}]"
          f"  ratio {S.median(q):.4f} [{min(q):.4f}, {max(q):.4f}]  faster in {sum(x < 0 for x in d)}/{len(d)}")
