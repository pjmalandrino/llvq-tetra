#!/usr/bin/env python3
"""Final-target mini-protocol: re-estimate the perplexity of the final run from everything measured so far.

Run after every large result; edit INPUTS only. Everything is in nats of excess loss, ln(ppl / original), read on the
20 validation windows after a global stage. Rules of the estimate:
  1. budget: extrapolate the measured after-global points to the final budget with two models (constant factor and
     constant decrement a fourfold budget); they give the range.
  2. stack: each brick multiplies the REMAINING loss by its measured ratio; a brick not yet measured at a large budget
     keeps only a share of its gain (retention), because training may recover part of what it fixes.
  3. output: prudent, central, optimistic, with the two published results on the same scale.
"""
import math

FP = 11.817099                       # original model, 20 validation windows
PUBLISHED = {"NanoQuant": 2.18, "ShamAN-Q": 1.81}   # ratio to the original, reported
nats = lambda ppl: math.log(ppl / FP)

INPUTS = {
    # after-global (512 steps) perplexity by block budget, in units of run B4's budget; None = not measured yet
    "budget_points": {0.25: 55.97, 1.0: 44.24, 4.0: 35.30},      # A, B4 (mean of two seeds), B16 (15:39)
    "budget_final": 36.0,            # the published pipelines' block budget, in units of B4 (review agent's count)
    # bricks: (ratio on the remaining loss as measured, low and high retention at the final budget, status)
    "bricks": {
        "derived metric q,k,v": (0.939, 0.3, 1.0, "measured at B4's budget: 40.81 against 44.24 (0.879 at run A's budget: the gain halves from 56 to 224 steps)"),
        "closed-form down":     (0.933, 0.2, 0.8, "measured at 56 steps: 40.47 against 44.24 for B4; it substitutes for budget"),
        "small lines (q to v bits, product coding, longer global, prepare then recode)": (0.93, 0.4, 1.3, "estimated"),
    },
}

def extrapolate(points, final):
    pts = sorted((b, nats(p)) for b, p in points.items() if p)
    (b0, n0), (b1, n1) = pts[-2], pts[-1]
    steps = math.log(final / b1, 4)                  # fourfold steps left
    per = math.log(b1 / b0, 4)
    factor = (n1 / n0) ** (1 / per)                  # constant factor a fourfold budget
    decr = (n1 - n0) / per                           # constant decrement a fourfold budget
    return n1 * factor ** steps, max(n1 + decr * steps, 0.05), factor, decr, b1

def main():
    hi, lo, factor, decr, last = extrapolate(INPUTS["budget_points"], INPUTS["budget_final"])
    print(f"budget: last measured point {last} x B4; a fourfold budget multiplies the loss by {factor:.3f} "
          f"or removes {-decr:.3f} nat")
    print(f"        at {INPUTS['budget_final']} x B4 without the bricks: {FP*math.exp(lo):.1f} to {FP*math.exp(hi):.1f}")
    cases = {"prudent": hi, "central": (hi + lo) / 2, "optimistic": lo}
    for name, (ratio, rlo, rhi, status) in INPUTS["bricks"].items():
        gain = 1 - ratio
        keep = {"prudent": rlo, "central": (rlo + rhi) / 2, "optimistic": rhi}
        for c in cases:
            cases[c] *= 1 - gain * keep[c]
        print(f"brick: {name}: ratio {ratio:.3f} ({status}); retention {rlo} to {rhi}")
    for c, n in cases.items():
        print(f"{c:10s} {FP*math.exp(n):5.1f}   {math.exp(n):.2f} times the original")
    for k, r in PUBLISHED.items():
        print(f"{k:10s} {FP*r:5.1f}   {r:.2f} times (reported, test split)")

if __name__ == "__main__":
    main()
