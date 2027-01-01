# KILLS: the cheapest experiment that could kill each of my three top candidates (design2/R, 2026-12-26)

Not run. Times are *estimated* from journal step times ([41], [93], B/ARITH section 2). Every frozen line is to be
written and hashed (shasum -a 256) before the first step. Model Qwen3-0.6B-Base, 1.0 b/w unless said, seed 0,
validation 20 windows of 2,048, E = ln(ppl / 11.817640). Seed gap 0.016 to 0.026 nat [156].

My ranking: (1) value channels, (2) windows, which I rate as the condition of the nine-times base, (3) Design A.
A gate before all three, K0, is cheaper than any of them and decides two of C's lines and C3 at once.

## K0 (gate for the whole coding axis): the float-twin assembly
Question: what is ALL coding work worth in place, at the limit of a perfect code at the same structure?
Arms (zero-step route z0.sh, then 512 global steps; new launcher copies, never edit a running one):
- U: recipe as is. Gate: Z0 ppl 35.67 to four digits (Z0_Q06_b1.0.log), final 27.72 (Z0G_Q06_b1.0_g512.log).
- S0: every coded matrix replaced by its float target W* (the matrix the coder was given, after deletion and refit):
  coded error times f = 0. An oracle, not a format.
- S: f = 0.857 (A/METHOD.md section 5, an ideal Gaussian code at the same rate).
Frozen lines: L1 final(S0) <= final(U) - 0.10; L2 final(S) <= final(U) - 0.03.
Time: 3 x (36 + 5) min, about 2 h of Mac GPU. Code: one option in recipe.py's settle step, f = 1 bit for bit with U.
Director's reading:
- L1 fails: the whole coding side (tempered metric, widths, leaving Tetra, a better lattice) is worth under 0.10 nat
  on the final. Close C3 and lines T and D of STACK.md; only structure and training remain.
- L1 holds, L2 fails: the room is real but no fixed-rate code takes it; it is a target for a stage that moves codes
  (strengthens K3).
- Both hold: a better code is worth a decoder discussion; rerun A's B4/B5 arithmetic on the assembly, not singles.

## K1: value channels (D2), the trained arm
Arms: U = rcurve.sh 1.0 0 (on disk: CR_b1.0_s0_g512, 34.254675 then 26.469651; the stack2 rerun reproduced
34.254675 bit for bit [156], so U need not be rerun); CH = rcurve_ch.sh 1.0 0 (built and gated [97], never trained).
Control: U at the same seed, budget, windows and bits (CH equal to 0.0005 b/w [97]).
Frozen line (already written in [97], before any run): keep CH only if E(CH) <= E(U) - 0.03.
Add one line of mine: the untrained gain carried through training is 0.3 to 0.85 of its before-global gain (F4);
report E before the global stage for both arms so the absorption is read, not assumed.
Time: 35 to 50 min of Mac GPU for CH alone.
Director's reading:
- CH <= U - 0.03: the one addition with a measured single-group gain above 15 % survives training; run it stacked
  (rcompile_ch.sh against rcompile.sh, both at 0.973 b/w) as the first stacked arm.
- -0.03 < CH - U <= -0.01: inside two seed gaps; one second seed of both arms (about 1.5 h) before anything else.
- CH - U > -0.01: kill D2. STACK.md line V goes to zero and P1 loses about a third of its gain.

## K2: more calibration windows, on the neuron container
Step a, no training (about 10 min of Mac GPU, forward passes only): run the read of deep/budget/diag3.py (same 28 /
32 / 40 train windows, B4_s1_g512 as the difficulty control) on CN_s0_g2048/recon, the neuron model. On disk the gap
is measured on products only (CM_s0_g2048: 0.755 / 0.730 seen against 0.954 unseen).
Frozen line a: unseen KL minus seen KL (seenA, the 28 windows every seed-0 run trained on) >= 0.08 nat.
Step b, only if a holds: block stage of the CURRENT recipe at the stacked budget (rcompile.sh, 0.973 b/w), 128 windows
against 512 windows, same steps (896 a block), same seed, then 512 global steps each.
Control: the 128-window arm. Frozen line b: E(512) <= E(128) - 0.03, and the seen/unseen gap of the 512 arm at most
half that of the 128 arm.
Time: about 80 + 10 min an arm on the Mac GPU, 3 h; or two L4 jobs in parallel, about 2 $ ([104] projects 1.03 $ for
a stacked run).
Director's reading:
- a fails (gap under 0.08 on neurons): the neuron container does not overfit like the products; drop W and plan the
  nine-times run on 128 windows.
- a holds, b fails: the gap is not closed by windows at this budget (it would be data the block stage cannot use);
  the nine-times run still needs 512 windows to avoid 64 epochs, but W adds nothing on top.
- b holds: W is real and is part of the base; rerun the base estimate with it, do not add it again.
By-product: the 128-window arm IS the never-run current recipe at the stacked budget and ShamAN-Q's bits (R0).

## K3: Design A, a pilot that can kill it before the 11-hour four-arm test
Start: CR_b1.0_s0_g512/recon (on disk; the pre-global reconstruction CR_b1.0_s0 has no recon directory, so starting
after the 512-step stage avoids a rerun; every arm continues from the same state).
Arms, 2.5e6 tokens each (about 4,900 steps of 512), same windows, order and scale lr:
- G: scales and norms only (global_tune as is).
- F: float ceiling. G plus float copies of every kept word USED IN THE FORWARD PASS (no projection). An oracle: it
  bounds anything that must end on lattice words. [38, 47] did this for one product factor: 0.092 to 0.096 nat.
- A0: B's design, coded words in the forward, float copies by straight-through, V step every 100 steps, tau 0.01.
Gate: A0 with lr 0 on the copies reproduces G bit for bit for 100 steps (B/DESIGN.md).
Frozen lines: K3.1 E(F) <= E(G) - 0.06 at 2.5e6 tokens; K3.2 words flipped per V step after the first 20 % of the
stage >= 0.5 %; K3.3 E(A0) <= E(G) - 0.015 at 2.5e6 tokens (half the 1e7 line, on a quarter of the tokens).
Time: G about 35 min, F and A0 about 45 min each, 2.1 h of Mac GPU in all.
Director's reading:
- K3.1 fails: even unprojected floats on the kept weights buy under 0.06 at this length; no projected method can do
  better; Design A and its 1e8 version are closed for this container. Under 20 is then out of reach by any plan here.
- K3.1 holds, K3.2 fails: the lattice is too coarse for a loop ([26, 31] confirmed); run B's scalar arm B next, at the
  same 2.5e6 tokens, before any 1e7 run.
- K3.1 and K3.2 hold, K3.3 fails: the flips do not convert float room into coded gain; arm B decides whether a finer
  grid does.
- All three hold: B's four-arm 1e7 test is worth its 11 h or 6 $; log the slope per half-decade for the 1e8 decision.
