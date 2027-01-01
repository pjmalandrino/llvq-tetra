# Look-ahead readjustment of S3ROB (arm S3ROB_LA_s0): lines sealed before the run (main session, 2027-01-01)

What it is (agent `s32/seq/`, REPORT.md, code hashes in its CODE.sha256, verified): a second visit of the built arm
`build/arms/S3ROB_s0`. Blocks 2 to 27 in order; at each block the scales already billed at 16 bits (rows of `o` and `down`,
inputs of `o`, columns of `down`) take ONE damped Gauss-Newton step on KL(original || assembled model), upstream already
readjusted, downstream as built; damping or "leave as built" chosen on 8 other train windows. No code, kept channel, neuron or
bit changes. WikiText-2 train only for the step; V20 read once at the end for the gate line; then the four lots.
Category, said before the result: this is NOT a zero-gradient arm. It is one second-order step on KL per block on numbers the
format already stores, about 36 min of Mac GPU. It sits between the untrained arms and the block-stage training
(S3ROB after the block stage .6928 on F, after the global stage .5672). It is not a better selector: it should help any table.
Order changed by me at 02:29: this pass goes before the S1 arm, because its expected gain is the largest of the night's leads.

## CPU evidence before the run (agent's, *measured* on train windows held out of the step and the choice)
Block 27 alone: KL .8601 to .8231 (-4.3 %). Blocks 22 to 24: .8097 to .7667 (-5.3 %), of which -.033 at the first block then
-.007 and -.003: the gains overlap. Control with the original downstream: .7793.

## Lines
- LA1. Paired on F, KL(S3ROB_LA) minus KL(S3ROB): upper bound of the 95 % interval under zero.
- LA2. Mean F KL under .80 (the operator's target).
- LA3. Paired C4 KL against S3ROB: upper bound under zero (the pass aims at WikiText; C4 is where it could lose).
- LA4. F top-1 above 60 %.
Reading: if LA1 holds and LA3 fails, the pass overfits its corpus and is not kept as it is. If LA1 fails, the readjustment
the builder does is already near what one step can reach, and the lever is elsewhere (menu).

## My forecasts
F KL .775, 80 % range [.735, .820]. LA1 holds 90 %. LA2 holds 70 %. LA3 holds 70 %; C4 KL 1.47, range [1.39, 1.55].
F top-1 59.6 %, range [58.8, 60.6]; LA4 holds 30 %. V20 perplexity 24.6, range [23.6, 25.6] (S3ROB 26.21).
