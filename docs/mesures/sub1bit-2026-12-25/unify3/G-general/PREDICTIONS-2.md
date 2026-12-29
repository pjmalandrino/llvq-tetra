# Sealed predictions, lead G-general, addendum 2 (the joint-over-sum factor), after the coordinator's message of 22:2x

Written after reading theory10/mask/RESULTS.md and journal points 254 to 256 (the facts: under 1 bit the joint is 1.135 x the
plain sum on ten containers; on the 4B at 2 to 4 bits it is .623 x; a law with the right lost share misses the KL by 26.8 %),
and after my own numpy toy on RANDOM weights (out/toy.out: joint over sum .96 for magnitude pruning, .90 for a writer rank cut,
.81 to .84 for neuron deletion, .99 for white noise, .68 for a shrink). BEFORE any number of GEN-1 was read: the smoke run is
still waiting for the CPU lock and has printed nothing I have seen; no file exists in out/ except toy.out.

## Experiment GEN-1b (needs: the ORIGINAL Qwen3-0.6B-Base on CPU, no assembled CODED model, no download)
Same text and rules as GEN-1, the first 4 windows of 512. Arms NOISE, MAG, RANK, DEL of GEN-1 (28 MLP writers).
Per arm: 28 single-group passes (only MLP l perturbed), the assembled pass, the K0 pass. Read:
  sum = sum over l of KL(single l);  joint;  K0;  SUP = KL(p || softmax of the unembedding of f + sum_l (f_l - f))), f the clean
  final state after the last norm, f_l the single runs' (superposition of the singles' logit changes: no pass beyond the
  singles);  factor = joint/sum;  C = K0/sum;  Csup = SUP/sum;  R = K0/joint.
The statement tested: factor = C x (1/R) (identity); C is the coherence of the clean errors as the ORIGINAL network carries
them and is given by the singles alone (Csup); 1/R is what the coded groups do differently on the stream they read, and its
side of 1 is the class's.

- B1 (the coherence costs no pass beyond the singles). |SUP/K0 - 1| <= .25 on NOISE, MAG and RANK. KILL: > .50 on two of
  the three. My odds .55.
- B2 (the class gives the side of the departure from superposition). joint/SUP < 1 on RANK and on DEL; joint/SUP in
  [.85, 1.15] on NOISE. KILL: RANK and DEL both >= 1, or NOISE outside [.7, 1.3]. My odds .65.
- B3 (numbers for classes never measured here; point value, then the interval that kills).
    NOISE  factor .97   (C 1.0, R 1.0)    KILL outside [.80, 1.20]
    MAG    factor .93   (C 1.0, R 1.07)   KILL outside [.75, 1.10]   sub-additive
    RANK   factor .85   (C 1.1, R 1.3)    KILL outside [.60, 1.10]   sub-additive
    DEL    no side predicted: both pieces are far from 1 (C above 1.3, R above 1.3) and the factor is their ratio.
           Line: C > 1.3 and R > 1.3. KILL: either under 1.1.
  My odds: NOISE .75, MAG .55, RANK .5, DEL .6.
- B4 (what must stand beside kappa). For a writer perturbation the error field at the displaced stream is Delta a(h + d): its
  energy over the clean error's, s = |Delta a(hhat)|^2/|Delta a(h)|^2, is below 1 for DEL and RANK and within [.9, 1.15] for
  NOISE (medians over MLPs, token weights 1/|h|^2). KILL: DEL above 1, or NOISE outside [.8, 1.3]. My odds .6.

## Not run (GEN-2, the fine-tuning delta): factor joint/sum above 2 (the single-group deltas are trained to act together:
super-additive), and joint/SUP in [.5, 2]. KILL: factor under 1.2. My odds .6.
