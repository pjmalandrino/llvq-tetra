"""The power of the two distribution gates of inkling-sampled2 (prereg 2026-12-13), by simulation, on stand-ins read
from job 6b1f0229's 5-token answers of the plain server (300 seeds, docs/mesures/inkling-headq-2026-12-13-brut):
position 3 'The' 297, 'We' 2, 'Write' 1; position 5 after 'The user': 'wants' 281, 'asks' 14, 'asked' 1, 'is' 1.
The job recomputes the power on its own dumps. Standard library only; deterministic (seed 13).

    python3 ops/inkling/sampled2-power.py
"""
import math
import random


def crit(df, z=3.090232):
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3


def test(p0, counts, n):
    cells = [j for j, v in enumerate(p0) if v * n >= 5]
    e = [p0[j] * n for j in cells] + [(1 - sum(p0[j] for j in cells)) * n]
    c = [counts[j] for j in cells] + [n - sum(counts[j] for j in cells)]
    x2 = sum((a - b) ** 2 / b for a, b in zip(c, e) if b > 0)
    df = sum(1 for b in e if b > 0) - 1
    return df >= 1 and x2 >= crit(df)


def draw(q, n, rng):
    cnt = [0] * len(q)
    cum = []
    acc = 0.0
    for v in q:
        acc += v
        cum.append(acc)
    for _ in range(n):
        u = rng.random() * acc
        for j, c in enumerate(cum):
            if u < c:
                cnt[j] += 1
                break
    return cnt


def moved(p, tv):
    q = p[:]
    d = min(tv, q[0])
    q[0] -= d
    q[1] += d
    return q


def tempered(p, f):
    w = [v ** (1.0 / f) for v in p]
    s = sum(w)
    return [v / s for v in w]


rng = random.Random(13)
TRIALS = 400
for name, p, n in (
    ("position 3 (1,000 answers)", [297 / 300, 2 / 300, 1 / 300], 1000),
    ("position 5 after 'The user' (970 answers)", [281 / 297, 14 / 297, 1 / 297, 1 / 297], 970),
):
    print(f"{name}: cells {[round(v, 4) for v in p]}")
    for label, q in (
        ("size (the reference itself)", p),
        ("total variation 0.01 moved from the top to the second", moved(p, 0.01)),
        ("total variation 0.03 moved from the top to the second", moved(p, 0.03)),
        ("temperature x1.1", tempered(p, 1.1)),
        ("temperature x0.9", tempered(p, 0.9)),
    ):
        hits = sum(test(p, draw(q, n, rng), n) for _ in range(TRIALS))
        print(f"   {label}: rejection rate {hits / TRIALS:.3f} ({TRIALS} trials)")
