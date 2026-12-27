# PREDICT-BASE: the current recipe at the stacked budget and 0.973 b/w, never run before (frozen 2026-12-26 21:35:53)

Run: rcompile.sh 0 (unchanged file): recipe.py at 0.973 b/w, 48-bit word, stored first-token state, 128 calibration
windows, steps0 128 and steps 192, then sink_global.py 2,048 steps on 2,048 windows. Qwen3-0.6B-Base, seed 0, Mac GPU.
Validation only, 20 windows; the test split is not read. Outputs: CR48_s0, CR48_s0_g2048.
Purpose: the measured base of the current recipe at ShamAN-Q's rate, asked by the referee (point 161, R0).

Reference on disk (measured, point 77): CN_s0, older recipe, 0.9834 b/w, no stored first-token state: validation
31.01 before the global stage and 22.83 after (FP 11.817640, E = ln(ppl / FP) = 0.6585).

Prediction (main session, before any step). Two effects of opposite sign against CN_s0: the stored first-token
state and the dose rule (0 to -0.05 nat, referee's line R0) and 0.010 b/w fewer bits (+0.01 to +0.03 nat).
- Final validation perplexity after the global stage: central 22.7, band 21.9 to 23.5 (E 0.617 to 0.687).
- Before the global stage: 29.0 to 32.0.
Lines:
 B1 final validation perplexity at most 23.5. Refuted above: the current recipe would be worse than the older one
    at the stacked budget, and the base of every estimate moves up.
 B2 final validation perplexity not under 21.9. Under it, the base was pessimistic and the estimates move down.
 B3 the rate printed by recipe.py is 0.973 b/w within 0.002.
No arm is added or removed after reading the result. One seed; a second seed is the operator's decision.
