# METHOD: no new single-group mechanism takes 15 %; the ceiling, and what is left by elimination (design2/A)

## 1. What GAP.md says, in one paragraph
For the MLP (69 % of S'), the floor of the whole unit family (best float point found plus an ideal, water-filled
Gaussian code that gets the metric's basis for free) lies 12 to 26 % under the current container in single KL on
blocks 3, 20, 26. Every decoder-compatible way to take it that was measured took 0 to 7 %: a better subset (OBS,
-1.7 to -4 % of deletion E, coded -6 % to +0.5 %), the float oracle then coded (-7 % to +2 %), widths per matrix as
DBW does (-2.7 % to +1.1 % on the 0.6B, -12.9 % and -4.2 % on the 1.7B, with a second word width), a second word on the top neurons or on `down` (+12 to +21 %, worse), a free diagonal
metric scaling (0 %, down gets worse). The rest of the floor is the word's own gap to Shannon (6 to 10 %) and a rate
allocation over the metric's directions (4 to 9 %) that needs a transform carried by the decoder. For attention
(31 % of S'), the one container that takes more than 15 % is the value-channel cut, -21 to -25 % untrained, already
in the journal [89, 95] (D2 of the first pass). So the room of at least 15 % exists only (a) in attention, through
a known container, and (b) in an idealised coder. There is no new mechanism here to design; this file states the
ceiling, ranks the designs with and without the decoder constraint, and says what can still reach under 20.

## 2. The ceiling, stated
Ceiling (*computed* from GAP.md, one seed, three blocks per kind, untrained splices): at about 1 b/w, the single-group
damage of the 0.6B can fall, by any container readable by a one-word decoder, by about 4 to 6 % in the MLP (best
measured arm per block -6.2, -7.3, -3.8, mean -5.8, a best-of-four choice, so biased low; one of the three inside
2 se of 0) and about 23 % in attention (value
channels). Weighted by the budget (MLP 0.828 nat of S' = 69 %, blocks 0-2 included; attention 0.367 nat = 31 %): about -10 % of S'. With an ideal
coder and a free metric basis the bound is about -18 % in the MLP (mean of -16, -26, -12) and about -33 % in
attention (channels and the word's gap): -23 % of S' at most. Under 20 at equal steps needs -22 to -49 % of S'
(BUDGET.md, section 5). So the 90 % cannot reach under 20 at equal training with any single-group container that a
real decoder reads; even the idealised floor only touches the optimistic end of the requirement.
In nat through the start-to-final law (slope 0.64 at Z0 = 1.105, small budget; Z0 about 0.925 S'): -10 % of S' is
Z0 -0.11, final -0.07 before absorption by training; -23 % is Z0 -0.25, final -0.16. With 30 to 85 % of a structural
gain surviving training (F4), the realistic part is -0.02 to -0.07 nat on the final, against -0.131 needed.

## 3. Designs ranked, with and without the decoder constraint, on equal footing (estimates unless *measured*)

| design | reads Tetra48 as is | single-group gain | final, after absorption (F4) | cost |
|---|---|---|---|---|
| D2 value channels (journal; trained arm ready, rcurve_ch.sh) | yes | attention -21 to -25 % (*measured*, untrained) | -0.02 to -0.06 | none: the spec exists |
| better subset + oracle refit (OBS, float healing) | yes | MLP 0 to -7 % (*measured*), mean -4 % | -0.005 to -0.02 | minutes a block; the healing is dead end [58] in another form |
| widths per matrix (DBW-like: gate, up 1.46 b, down 2 b) | needs the 35-bit Tetra-k word path | MLP -2.7, -3.5, +1.1 % (0.6B), -12.9, -4.2 % (1.7B), mean -4.4 % (*measured*) | -0.01 to -0.03 | a second word width in the kernel (same lattice family) |
| down or top neurons at 4 b (two words) | yes (two matmuls) | +12 to +21 % (*measured*): worse | worse | - |
| Leech ball word at 2 b (leech1c12) | another 48-bit decoder | -1 to -3 % [98] | -0.005 to -0.01 | a second lattice decoder |
| entropy-coded scalar or lattice at 2 b | no: variable length, no one-word random access | 0 (scalar) to -5 % (lattice, about 0.8 dB of the 1.34) | 0 to -0.02 | new kernel path, decode not by address |
| fixed-rate scalar at 2 or 3 b, sign codes | another, simpler kernel | worse: +9 to +17 % at 2 b; trained +0.052, +0.087, +0.161 nat [132] | worse | - |
| ideal Gaussian code, same rate (the word's whole 1.34 dB) | impossible | -6 to -10 % MLP, -11 to -12 % attention | -0.03 to -0.05 | no such code exists |
| metric-basis transform + water-filled widths (B4 ii) | no: a dense rotation per block input and several widths | up to -4 to -9 % MLP | negative net | the rotation costs about 0.13 b/w at 2 bits (1,024^2 numbers for a block of 15.7 M weights); by the rate curve (KL ~ rate^-1.11 [94]) 0.13 b/w is worth about 14 % of KL, more than the 4-9 % it buys |

Plainly: leaving Tetra buys, in the ideal limit, the word's 1.34 dB on the coding part, about 8 % of S' and about
0.05 nat at the end; in practice 0.005 to 0.02 nat (a better lattice in the same kind of decoder). It costs a second
kernel path and, for entropy coding, the one-word, one-address decode. No free code at the same rate measured or
computed here beats the 48-bit word on a single group; fixed-rate scalar and sign codes lose to it before and after
training. The decoder constraint is not what holds the chantier above 20.

On long training (BOUNDS.md B6): the lattice makes latent-weight training slower and coarser (re-projection about
17.7 s a block, a move of 24 coordinates at once, 1.81 times the word's error), not impossible. A scalar or sign code
is easier to train through but starts 1.4 to 1.6 dB behind; on this bench a 2-bit scalar ended +0.052 nat behind
after training. If the operator goes to long QAT, the cheaper path is to keep the lattice and re-project every few
hundred steps (the codes stop changing after about 16 steps of a pull [31], so infrequent projection loses little);
switching to scalar to make QAT easy would spend first what QAT must then win back.

## 4. What, by elimination, can still reach under 20
- Not the singles at fixed bits: section 2.
- Not the composition: about 10 % of the loss for this container (F11), and attention's 1.4-1.7 factor is what makes
  the value channels worth a little more in place than alone.
- Training that moves the kept weights or the codes, not only scales (F4: scale-only training is absorbed). The
  literature's only results under a ratio of 1.58 near 1 b/w are long QAT of latent weights: 1.39 on OPT-1.3B at
  1 b/w after about 200 M tokens; 1.74 on Qwen3-0.6B at 0.55 b/w after 107 M tokens and 1.46 after 1 B
  (design2/C/NOTES.md, reported, not checked here). Cost at 3-5 k tokens/s for the 0.6B with its teacher on the M3 Max
  (C's estimate): 10^8 tokens is one to two days of Mac GPU, outside "a few hours", inside "small means" only with
  the operator's go for a two-day run.
- Bits from outside the projections under the projections-only accounting (the token table at 3 bits [55]) do not
  apply: the frame is 1.0 b/w on the projections, as published.
So under 20 at equal steps needs training of another order (10^8 tokens moving the kept weights), not a better
container. The container to train is the present one plus value channels.

## 5. The cheapest decisive experiment (spec, not run: the GPU belongs to synth tonight)

Question it settles: does the fixed word cost what B5 says IN THE ASSEMBLY, so that leaving Tetra is closed or open
on numbers, not on single-group arithmetic?
Arms (Qwen3-0.6B-Base, 1.0 b/w, seed 0, zero-step route `z0.sh` then 512 global steps, validation, 20 windows):
- U: the recipe as is. Gate: must read Z0 ppl 35.67 to 4 digits (Z0_Q06_b1.0).
- S: every coded matrix replaced by W + 0.857 (W_hat - W), the same code with its error power scaled by 0.735, the
  noise an ideal Gaussian code at the same rate would leave with the same directions. No bit changes; it is an oracle,
  not a format.
- C (control that kills it): W + 0.857 (W_hat - W) on the FLOAT twin's deletion error instead (scale the cut, not the
  code): must move Z0 more than S if deletion is the part that matters (BUDGET: 57 % against 31 %).
Frozen line (write and hash before the first arm): Z0(S) <= Z0(U) - 0.05 nat, and final(S) <= final(U) - 0.03 after
512 global steps. If Z0(S) > Z0(U) - 0.03, leaving Tetra for any code at the same rate is closed: write it and stop.
My prediction: Z0 -0.06 to -0.10, final -0.03 to -0.05 (B5, F4).
Files to reuse: z0.sh / z0g.sh as launchers (write new copies, e.g. z0s.sh), recipe.py with one new option that
scales the coded error (in `Recipe._settle` after each coder call: W_hat <- W + f (W_hat - W), f from the command
line; f = 1 must be bit for bit with U), global_tune.py unchanged. About 36 + 36 + 2 x 5 minutes of Mac GPU.
The value-channel arm (rcurve_ch.sh 1.0 0 against rcurve.sh 1.0 0, line 0.03 nat, frozen [97]) is the other cheap
decisive run and needs nothing new.
