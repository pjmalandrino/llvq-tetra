# The sign of the REST part of the direct term (prepared 2026-12-31). NOT sealed, real stages NOT launched

Labels: *measured* on the real model, *computed* from arrays or algebra, *estimated* never run, *dry* on a tiny random Qwen3 with random tokens (CPU). Source of the design: agent 2, `agent2-2026-12-31/Plan-PR73-31-decembre.md`, section 5.

## 1. Object
- Qwen3-0.6B-Base, .5 b/w container `N/w/q_n0.5`, read in place. A quadruplet has 4 gated groups at a node of the 2 x 2 Gauss rule, 48 other groups coded at gate 1, 3 restored to the original. Group 0 is never coded. Position 0 is reset after every group. 256 scored positions a window.
- A pair is ORDERED (j upstream, k downstream, on different axes) and BARE: before the gate signs +, -, -, +. 4 pairs a quadruplet.
- "k off" = the real coded model at the same node with that gate at 0. **In the states with k off, or j and k off, the two other groups of the quadruplet stay active at their node gates, and the 48 context groups stay coded.** All states are recomputed streams, not linearisations.
- PRIMARY: the 18 new quadruplets without group 1 of `P/quads.json` (72 pairs), windows `P/lot.json`. APART: the 6 with group 1. DIAGNOSIS: the 8 old panels, windows `N/lot.json`. All windows are WikiText-2 train.

## 2. Definitions, one pair, one node
- d_j = j's error at the node, carried to the input of k by the live transports. v = the logit move of J_E_k d_j, carried by the live transports to the logits. v is computed ONCE a pair; every number below is a contraction with it.
- a = q(k off) - q(k and j off), b = q(k and j off) - p, own = q - q(k off).
- U = a'v = E_up. R = b'v = E_rest. E = (q - p)'v. Means over positions.
- mu = (p + q(k off) + q(k and j off)) / 3. <x, y> = sum_i x_i y_i / mu_i.
- gamma of a pair = sum <a, b> / sum <a, a>, summed over positions, 4 nodes (equal weights) and windows, before any ratio and before the gate signs.
- remainder = R - gamma U = (b - gamma a)'v.
- Beside: gamma taken position by position, sum_t gamma_t U_t (column GUT).

**Scalar-gain rest (B).** For every coded group m, s_m = tr(G'E)/tr(G'G), the least-squares scalar of its error on the original group's output. Closed form, one number a group, from `interact/maps-A.pt`: ORIGINAL stream, 16 FIT windows (train), tokens 1 on. The code refuses to run if a FIT window is in either read lot.
- qg(k and j off) = the output of a network where group m answers (1 + g_m s_m) F_m(h): g_m = 1 for the 48 context groups, the node's gate for the TWO OTHER groups of the quadruplet, 0 for j, k and the 3 restored. It runs on its own stream.
- bg = qg(k and j off) - p. RG = bg'v, **with the same real v**: node, d_j, J_E_k and all transports stay those of the coded model. a stays real too.
- RC, bc: the same with one gain a TYPE (plain mean of s over the attention groups, over the MLPs). It asks whether the numbers a group matter.
- The version where the whole network is replaced (v, transports and node recomputed with gains) is NOT computed here.

**Surrogates.** b, then bg, with signs flipped at random over the vocabulary, 8 seeds. The flipped vector is put back to sum 0 and to its norm in the mu metric, token by token. The sign of a vocabulary entry is the same at every position, window and pair, so a surrogate can keep a shared sign across positions.

## 3. Identities: exact, approximated
| statement | status |
|---|---|
| own + up + rest = E, gamma U + remainder = R | exact algebra, never a finding |
| gamma and U: gamma U does not change if a is multiplied by a number | exact. So a small a hurts only through numerical noise and an unstable direction |
| \|remainder\| <= sqrt((<b,b> - gamma^2 <a,a>) (Var_mu v - U^2/<a,a>)) | exact (agent 2). Columns saved (`vv`), not used in a line |
| J_E_k d_j and the transport of d_j from j to k | central difference, eta = .1, the same code and numbers as `P/swap.py`. Its step error is the one of points 370 and 373 |
| transport of J_E_k d_j from k to the logits | exact Jacobian products (`L/jets.py`, imported unchanged). P used the backward pass: same operator, other direction |
| the split of q - p | exact but ordered: k is removed first |
| s_m | fitted on the clean stream, not on the coded one. The gain is wrong on purpose there: no refit |

## 4. What can be said before reading
1. **E_up was negative in 32 of 32 old pairs. If that holds on the new ones, the sign of gamma U is the sign of -gamma.** Then gamma > 0 everywhere makes gamma U equal to the constant "negative" and A1 cannot hold, whatever the truth. A1 can hold only if gamma turns negative on the pairs where R is positive.
2. Shares .86 and .10 (point 370) ask for |gamma| near 8 for gamma U to carry the size of R.
3. A positive overlap does not transmit the sign. Agent 2's counterexample (gamma .497, U -.01, R +.01) is run through the code and the reader.
4. **On the 28 old pairs without q07s, 13 have |R| beyond 2 window SE, and 12 of these 13 are negative** (*computed*, `P/one.npz`). Most exceptions to "negative" are inside the window noise. So the constant is a strong baseline and few pairs can beat it.
5. A surrogate scores about 0 or less by geometry. Beating it says only "R1 above 0". The harder comparisons are the constant for the sign, and one gain a type for the claim "one number a group".

## 5. Small a
- Flag 1, "a too small": sqrt(sum <a,a> / sum <b,b>) under .01. This is a convention, set before reading: the two old panels of the gate read .024 to .118, and at .024 E_up still agrees with the backward pass to 4e-5 of rms. It is not derived from a measured rounding error (RESULT.md, risk 5).
- Flag 2, "gamma's sign not stable": over 1,000 draws of windows, <a, b> keeps its sign in fewer than 97.5 %.
- Flagged pairs stay in the primary count. The same readings without them are printed. Flag 1 on more than a third of the primary pairs voids the reading. Flag 2 does not: an overlap without a sign is a result.

## 6. Brackets, and why the sign count has two
4,000 draws of quadruplets and windows together. A quadruplet brings its 4 pairs; the drawn windows are common to all quadruplets; gamma is recomputed in each draw.
With windows drawn, a pair whose R is inside its noise changes sign inside the draws. On sizes and noise of the old panels, even a PERFECT predictor is separated from the constant in 3 % of cases (*computed*, `power_a1.txt`). So A1 uses two brackets:
- the count, quadruplets drawn, windows fixed (a statement about these 16 windows);
- the share weighted by |R|, quadruplets and windows drawn together.

## 7. Gates
- Gate, real model: E, E_up, E_rest of q15s (node 0) and q11s (node 3), 4 pairs x 4 windows, against `P/one.npz`, largest gap under 1e-3 of the column's rms. Also: own + up + rest against E; q(j and k off) by two codes; the gain network with every s at 0 against the clean model. No gamma, no overlap sign, no gain value is printed.
- Stage `old` repeats the comparison at every node and batch of the 8 panels, and stops above 1e-3.
- Reader, new panels: DIRECT rebuilt from the pairs against `P/real.npz`, R1 at least .95; bare E against `S4/new.npz` if that stage has ended, gap under 1e-3 of the node's rms.

## 8. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/R
# 1. LINES.md, then the seal. No name may be missing: rest.py checks these seven, and P's own seal
D=/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2
shasum -a 256 LINES.md rest.py read_rest.py run_rest.sh $D/L/jets.py $D/P/one.npz $D/P/real.npz > SEAL.sha256
# 2. the stages (new first if the lock is short: old decides nothing)
nohup ./run_rest.sh old new > main.out 2>&1 &
# 3. read, once new has ended
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_rest.py all
```
A stage resumes at its last batch of 4 windows. `rest.py` must keep the hash in `rest.pass`.
