# LINES on the REST part of the direct term, sealed by the main session before stages old and new

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Operator's go: journal point 379 (the amended theory plan). Design: agent 2's plan of 2026-12-31, section 5.
No E_rest, gamma nor gain value of a primary pair has been computed.
Main session's notes, written before any stage:
- My forecasts, as odds: A1 holds 15 %, killed 55 % (the constant "negative" is hard to beat); A2 holds 35 %, partial
  40 %; B1 holds 55 %; the full sentence "the rest is a loss of gain, one number a group" (R1 of RG at .5 or more with a
  slope in [.5, 2]) 25 %.
- My conjecture of point 370 (the rest inherits the sign of the up part when damages overlap positively) is what A1 and A2
  test. Agent 2's counterexample shows that a positive overlap does not force the sign; A2 is the informative line.
- Only stage `new` is run now. `old` decides nothing and is left for a free card.
- Point 384 (level decomposition, another object and path) is not used here and no size is compared with it.


Known before this draft: point 370 (32 old bare pairs: E_up negative 32 of 32, E_rest negative 24 of 32, shares .10 and .86); mean E_rest of the 28 old pairs without q07s, -2.006e-3 nat; 12 of the 13 of these pairs beyond 2 window SE are negative (*computed*). From the gate: sizes |a| / |b| on two old panels, no gamma and no sign. No E_rest, gamma or gain value of a primary pair has been computed.

Primary set: 72 bare ordered pairs, 18 new quadruplets without group 1, 16 windows of `P/lot.json`. No fitted scale anywhere. R = E_rest, U = E_up. The 8 old panels are a diagnosis and decide nothing. The 6 quadruplets with group 1 are given apart.

- **A1, sign.** Share of pairs where sign(gamma U) = sign(R), minus the share where "negative" is right, on the same pairs. HOLDS if the difference is above 0 with a bracket excluding 0 in BOTH readings: the count (quadruplets drawn, windows fixed) and the share weighted by |R| (quadruplets and windows drawn). One of the two: PARTIAL, and the text says which. KILLED if the count's difference is at or under 0: the overlap predicts nothing beyond "negative". If gamma U is negative in every pair, it is the constant: the text says so and gives the count of gamma > 0, as a description.
- **A2, size.** R1 of gamma U on R. HOLDS at .5 or more, bracket excluding 0, slope of R on gamma U in [.5, 2]. KILLED at or under 0. Between: PARTIAL. Given with it: rms of the orthogonal remainder over rms R, the share of pairs where it is smaller than gamma U, and R1 of the constant -2.006e-3 nat (mean of the old pairs, not refitted).
- **B1, contraction.** R1 of the scalar-gain rest RG on the real R, minus the larger of 0 and the two median R1 of the surrogates (8 seeds from b, 8 from bg). HOLDS if above 0, bracket excluding 0. KILLED at or under 0. Between: NOT SEPARATED. The sentence "the rest is a loss of gain, one number a group" needs more: R1 of RG at .5 or more and slope in [.5, 2]. If one gain a type does as well, "a group" is removed from the sentence.

**What voids the reading.**
1. The gate fails, or E, E_up or E_rest of an old panel leaves `P/one.npz` by more than 1e-3 of rms at any node and batch (the run stops).
2. |a| under .01 |b| on more than a third of the primary pairs: A1 and A2 are void, B1 stays.
3. On the 18, DIRECT rebuilt from the pairs has R1 under .95 against `P/real.npz`, or a bare E leaves `S4/new.npz` by more than 1e-3 of its node's rms.

**Wording allowed.** A1 holds and A2 does not: "the overlap gives the sign, not the size". A1 killed and A2 holds: "gamma U carries the size, and its sign is no better than the constant". A2 killed: nothing is said of the mechanism from gamma > 0 alone. B1 is about b only, with a real v: it never says that a gain model of the whole network would work.

**Reported either way**: every pair; gamma > 0 and U < 0 counts; flagged pairs, and the readings without them; pairs beyond 2 window SE; half-half accuracy (the constant scores .50); gamma position by position; signs of RG against the constant; cosine and norm ratio of b and bg; both KL with j and k off; one gain a type; the old panels; the 6 with group 1.

**Power** (*computed*, `power.txt`: sizes, signs and window noise of the 7 old panels, 60 repeats).
| predictor's error, rms over rms R | signs right / constant | A1 holds | A1 killed | A2 holds | B1 holds |
|---|---|---|---|---|---|
| .10 | .91 / .75 | .80 | 0 | 1.00 | 1.00 |
| .20 | .84 / .76 | .28 | .12 | 1.00 | 1.00 |
| .35 | .76 / .74 | .03 | .43 | 1.00 | 1.00 |
| .50 | .73 / .75 | .02 | .67 | .93 | 1.00 |
| .80 | .68 / .75 | 0 | .87 | 0 | .03 |

**So A1 is a hard line and A2 is the informative one.** If the new pairs look like the old ones, A1 is killed two times out of three by a predictor that carries 75 % of the size. A1 killed is not "the overlap is wrong"; it is "no better than the constant".

**Limits to repeat with any verdict.** One model, one container, one corpus, 3 groups restored. The projection is a description with real probabilities, not a price. The split removes k first. The choice of mu is a convention announced before reading.
