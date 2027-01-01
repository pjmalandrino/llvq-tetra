# Look-ahead readjustment: hypotheses written before any computation

## Family chosen: the builder side
Price side set aside tonight. A price computed in sequence for a finite level change needs each option coded on the
damaged stream (S1 took about 101 min of GPU on the clean one). Its cheap versions exist already: the local price on a
coded prefix (PAIRvo, journal 424) did not beat S2vo, and the virtual refit (REP) is already inside S3ROB.

## The mechanism
Facts used. (1) The builder's two solves (`o`, `down`) aim at the CLEAN state after the block, in relative squared error.
(2) Its dose is read through the ORIGINAL blocks that follow, which will not be there. (3) In the S3ROB log the solve of
block 27 lowers the local error (.1275 to .1223) and RAISES the held-out KL (.8751 to .9148); dose 0 is kept.
(4) A gradient changes sign when the weights around it are the sequentially built ones (agent 2).
Identity: in an unrestricted least-squares solve a constant output metric cancels. So a "Fisher-weighted" version of the
present solve changes almost nothing. What can change is the target: the gradient of the real loss at the real state.
Hence a second visit. The built arm is the prediction of what follows each block. Blocks 2 to 27 in order; at each one
the writers `o` and `down` take one damped Gauss-Newton step on KL(original || assembled model), upstream already
readjusted, downstream as built; they are coded again by the same coder in the same places. The damping and the
acceptance are read on train windows not used for the step. q, k, v, gate, up, neurons, channels, norms, bits: unchanged.

## Predictions, CPU, S3ROB, block 27, WikiText-2 TRAIN windows held out of the step and of the choice of damping
- P1. The coded step lowers the KL of the assembled model by at least 3 %. My centre: 8 %. Refuted under 1 %.
- P2. The local squared error of the block output goes UP while the KL goes down.
- P3. Coding takes back less than half of the float step's gain.

## Predictions, GPU, lot F (read by the main session only)
- F1. KL of S3ROB readjusted under S3ROB, paired 95 % bracket under zero. 80 %. Refuted if the bracket is above or
  contains zero. Centre .78, range .72 to .83. Under .80: 60 %.
- F2. Top-1 on F up by at least .8 point: 60 %.
- F3. C4 KL lower than S3ROB's 1.536: 65 %; the calibration is WikiText only and this step aims at it harder.
- F4. Look-ahead proper: the same pass with the ORIGINAL blocks as the tail (`--tail original`) is worse on F by at
  least .01 nat. 60 %. If not, the gain is the output-side target and not the anticipation, and must be named so.
