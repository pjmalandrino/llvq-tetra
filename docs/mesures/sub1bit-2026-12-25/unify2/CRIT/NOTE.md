# Referee note on the material of the unification study (CRIT, 2026-12-28). Lines 2 to 15 are the verdict
1. ESTABLISHED, as observations: on the lab's containers (8 arms, 2 small models, 1 builder, 1 kind of coder) the transport by the ORIGINAL network overstates the KL 2.7 to 3.0 times and a D x D linear map of the original's response, fitted on 32 train windows, brings it within 7 %; v4 is within 15 % on 10 blind arms of 2 known models; at 4 bits and more no law is needed; the negative results of the dossier's section 3 are the most solid part of the record.
2. CIRCULAR: Q' is a ridge regression of the true interaction on G along a train trajectory that has the assembled model's energy (median .99 to 1.08 by arm) and, under 1 bit, cosine .93 with it. What can fail is only the transfer from train to validation windows and the closure of the 6 to 12 % of I the map leaves. The assembled model on the same windows is nearer (.9 against 3.1 %). MB is circular too: for a deletion, the masked original at the displaced stream IS the coded group there, up to the coding of its kept weights.
3. NOT A FINDING ABOUT NETWORKS under 1 bit: THEOREM (proved, 3.9), a random deletion of a share p of n hidden units with D outputs gives a matrix law carrying R2 = p + (1 - p) D/n of the interaction (.847 at p = .77; the journal measured 72 and 83 %); a numpy stack with RANDOM weights reproduces the regime table of journal 226 (deletion: K0 1.7 to 2.3 times too high; calibrated coder: K0 too low and r2 above 1; white noise: nothing needed).
4. REDUNDANT, the displaced probe of the response: law v1, already in duel/figure.csv, reads Q on the clean stream only and gives -2.0 and +4.1 % on the two .5 b/w arms (F -6.9, -.1); F is not separated from v1 on 25 arms (-1.1 points, CI95 [-3.3, +.9]); v1 is absent from ACCOUNTING.md and was never run on the six blind containers.
5. REDUNDANT, the memory and the energy: v4 minus F at 3 bits is -3.1 points, CI95 [-7.3, +1.2], carried by one model (0.6B 7.5 for 16.2; SmolLM2 7.1 for 8.5; Llama 15.4 for 4.6); the memory c drops out of the residual's energy identically (toy: c set to 0 moves the KL by at most 1.8 %). Alpha, noise, top-1, the compensable share and the crossover are readouts of the predicted gap, not terms.
6. MINIMAL FORM: Fhat_k = (1 - Q_k + N_k) F_k + b_k |x|, one random linear operator on the original group's output (v1). It answers "three properties of one operator" with a yes that is already scored: 7.7 % on 25 arms (2.0, 14.8, 3.0 by regime). "Law" is the wrong word: about 3.1 million fitted numbers a group, 25 times the bits of the .5 b/w container it describes.
7. TRIVIAL RIVAL not beaten under 1 bit: the plain sum times 1.135 (constant read on the two known .5 b/w arms) is at 4.7 % on the six blind containers, F at 3.0, difference 1.7 points, CI95 [-1.5, +5.9]. "+190 % against 3 %" is the failure of one rival, the lab's own implementation.
8. THE COUNTEREXAMPLE THAT BREAKS THE FORM: a part of the interaction along the gap d and outside the span of G. Every law built on G then fails by 2 to 16 times (toy C); a coherent share of .0012 a group reproduces the 0.6B's GPTQ leak of .88 (CONJECTURE, one pass to test). A SCALAR share fails by 12 to 27 % even for a pure deletion. Bias, gain above 1, saturation, norm, sequential compensation do not break the regression, only its name.
9. EVIDENCE: about ten independent cells (model x coder type), two under 1 bit; 34 lines of 56 held today, 8 of 23 among those that replace a probe or name a mechanism; outside the bench (the 4B) +14.3 % and too high on 7 sets of 7; Llama-3.2-1B and Pleias-350m are not unseen families (journal 144, 150, and four duel arms).
10. STRONGEST HONEST CLAIM: for projection coders under 1 bit (neurons deleted, rank cut, groups coded alone, 1.4 to 3.2 nat, two small models) a coded group answers an inherited gap with a projection of the original's answer, and ignoring it overstates the KL about 3 times while a linear map of that answer gives it within 7 % on eight arms.
11. It is a statement about the coder's geometry that an untrained stack reproduces; the trained network enters through which units are removed (.32 and .50 of the response for .52 and .77 of the count) and at 3 bits, where the surrogate reaches 8 to 12 % and its two further terms are not separated from zero. Nothing here predicts what assembling on the 32 train windows does not, and no law has changed a decision that held on a benchmark.
12. REFUTING EXPERIMENT E1 (one hour of Mac GPU, first): on the ten known container arms, F against v1, against Q' cut to a scalar, a diagonal, rank 8 and 64, against Q' fitted off the trajectory, against the plain sum times a constant, with the train assembly beside; four kill lines in section 5.
13. E2 (two to three hours): Pleias-350m neuron containers at .5 and .6 b/w, not assembled on this bench, the one family on disk where joint over sum reads 1.40 (journal 144, to recheck on 32 windows) and the constant rival should fail. E3 (half a day): a sign code at about 1 bit and the lab's own trained recipe at .970 b/w, to know whether "under 1 bit" or "projection, coded alone" is the true scope, and whether the claim touches the 21.77 result.
14. THE NOTES MUST ANSWER (13 questions, section 6), above all: is your single operator v1, and if so what do you add; what does your form predict that the train assembly cannot; what in it fails on a random-weight twin; one object or two for Q' (a share of .32 to .50 under 1 bit, a scalar part of .01 at 3 bits)?

Labels: IDENTITY, THEOREM, APPROXIMATION, OBSERVATION (journal point or file), CONJECTURE. Numbers: *measured* (the
journal's), *computed* (by me tonight from files on disk or from a toy), *estimated*. No model was loaded, no GPU used,
the test split was not read, the arrays of Llama-3.2-1B were not opened (its rows of two score tables were read).
Scripts and outputs: `/Users/pjmalandrino/llvq-sub1bit-runs/unify2/CRIT/` (`a_*.py`, `toys/`).

## Attack 1. Tautology: what is predicted that is not computed by construction

### 1.1 What the laws read, from the code (`theory10/sat/laws.py`, `law.py`, `v3.py`, `lab.py`)

| quantity | read on | stream | windows | size |
|---|---|---|---|---|
| source e_k = Fhat_k(h_k) - F_k(h_k) | the coded group | clean | the 32 SCORED validation windows | exact, token by token |
| G_k(d) | the original group | the law's own displaced stream | validation | exact function |
| Q_k, b_k, covariance shape L_k | the coded group | clean | 32 train windows | D x D, D, D x D |
| Q'_k (F: one probe; v4: at scale 1) | the coded group | displaced by the law's own recursion | 32 train windows | D x D |
| c_k, r2_k (v4 only) | the coded group | same, at scales .5, 1, 2 | 32 train windows | 2 numbers a scale |

OBSERVATION (code). Q'_k is the ridge regression of the TRUE interaction I_k on G_k, both evaluated on the train
windows at the displacement the law has reached there. Rows: 32 x 1,023 = 32,736 token positions, three quarters fit
(24,552), one quarter chooses among six penalties (1e-5 to 1). Columns: D = 1,024 on the 0.6B. Nothing is tuned on
validation. The fit's freedom is its size, not a search: *computed* from the code, a group is summarised by about
3 D^2 = 3.1 million fitted numbers (Q, Q', L), 173 million for the 55 groups of the 0.6B, whose blocks hold about 440
million weights. In bits this description is about 25 times larger than the .5 b/w container it describes.

OBSERVATION (*computed*, `a_traj.py`, from `duel/windows/truth_*.npz`, 21 arms of the 0.6B and SmolLM2). On the
validation windows the law's own displacement has the energy of the assembled model's: the median over groups of
t_v4 / t_true is .99 to 1.08 by arm (single groups .71 to 1.11), and under 1 bit its cosine with the true gap is .93
(.58 to .81 at 3 bits, where the law draws noise). The train stream of the probes is made by the same recursion with
the exact train errors, so I take the probes to sit, in energy, on the assembled trajectory of the train windows (not
read directly: no array holds the assembled train stream). The objection of journal 234 is quantitatively exact for F
and v4.

### 1.2 What is then predicted and what is not

Computed by construction (IDENTITY or exact reading): the recursion; the source term on the scored windows; the
original's response G at the law's stream; on the train windows, the part of I that is linear in G.

Predicted, in the sense that it could fail:
1. TRANSFER: a D x D map fitted on 24,552 train tokens holds on validation tokens of the same corpus (24 rows a
   regressor; no surprise expected, none found).
2. CLOSURE: the part of I that the map does not carry (*computed*, `a_traj.py`, validation, true displacement: 6 to
   12 % of the energy of I under 1 bit, 34 to 40 % for 3-bit rounding, 56 to 78 % for GPTQ and for 4 bits and more)
   can be replaced by a draw of the right energy without the error accumulating over 55 groups. This is the only
   non-trivial content, and it is the content the published reduced recursion already reports at 3 bits.
3. READOUT: the final gap gives the KL through the original head.

So "the lost response alone predicts under 1 bit" is, as measured, this statement: for the lab's containers, the
interaction is linear in the original's response up to about a tenth of its energy, and a regression of one on the
other, fitted on 32 train windows along a trajectory that matches the assembled one, transfers to 32 validation
windows. The assembled model on the same 32 train windows gives the validation KL within .9 % (journal 232), against
3.1 % for F. Nothing in the tables shows the regression knowing something the train assembly does not.

### 1.3 Is the linearity a finding about networks? A random stack says no

THEOREM (random matrices, proof in section 3.9). Let a block write D outputs from n hidden units through a Gaussian
matrix W, delete a random share p of the units, and let the change of the hidden activations be isotropic. Then
G = W a, I = -W P a, the best scalar law I = -kappa G has kappa = p and carries the share p of the energy of I, and
the best matrix law I = -Q' G carries, as D and n grow at fixed D/n,

    R2 = p + (1 - p) D / n.

*Computed* check at D = 1,024, n = 3,072: .500, .680, .847 at p = .25, .52, .77, for (1 + 2p)/3 = .500, .680, .847.
The journal's plain share of removed neurons is .52 at 1.0 b/w and .77 at .5 b/w (point 212) and the share of I's
energy carried by v4's mean part at .5 b/w is 72 and 83 % (point 175, *measured*, two models). A random matrix with
random deletions gives 85 % at the 0.6B's sizes. The high R2 under 1 bit is what counting dimensions gives.

OBSERVATION (*computed*, toy, section 3). In a residual stack of gated MLPs with RANDOM weights (nothing trained),
deleting half to three quarters of the hidden units makes the transport K0 1.7 to 2.3 times too high, and any law
that carries a linear map of G is within 1 to 4 %, including one that never runs a coded block on a displaced stream.
A coder calibrated on the clean stream makes K0 and the response-only laws 9 to 12 % too LOW and only a read energy
repairs it. White weight noise needs no law. The regime table of journal 226 is reproduced by coder classes on an
untrained network.

What the trained network does add, in the journal's own numbers: the removed neurons carry LESS response than their
count (kappa .32 for a share .52, .50 for .77, point 212, K2), the factor is 2.7 to 2.9 and not 1.7 to 2.3, and at
3 bits real rounding has a large interaction (*computed*, `a_traj.py`: energy of I over energy of the source 1.4 to
1.65 for 3-bit rounding, .3 to .8 for GPTQ 3 bits) where white noise in the toy has none that matters.

### 1.4 A law without any displaced probe already exists on disk, and was not run on the blind containers

OBSERVATION (*computed*, `a_tables.py`, from `duel/figure.csv`). The duel's contestant v1 reads Q on the CLEAN stream
only (regression of the clean error on the clean output over tokens) and never runs a coded group on a displaced
stream: two coded passes a group, the cost ACCOUNTING.md gives to MB. On the two .5 b/w arms it reads -2.0 and +4.1 %
(F -6.9 and -.1, v4 -7.5 and -1.4, K0 +185 and +168). Over the 25 arms F is not separated from v1 (difference of
absolute errors -1.1 points, CI95 [-3.3, +.9], bootstrap over arms); v4 is (-2.4 [-4.3, -.6]), by the 3-bit arms
(-5.0 [-8.1, -1.9] on 11). v1 is absent from ACCOUNTING.md and was not run on the six blind containers
(`theory10/sat/table.csv`, `theory10/ladder/table.csv`). The sentence "what is still read is that one response"
(journal 232) is not established: on the two arms where it was tried, the response read on the clean stream did as
well.

### 1.5 MB does not escape the objection either

IDENTITY. For a coder that only deletes units, "what the removed neurons answered in the original model at the
displaced stream" equals G minus the coded group's own answer there. MA and MB therefore evaluate the coded group on
the displaced stream, written as the masked original; what they leave out is the coding of the kept weights and the
refit of down. "No coded group is run on a displaced stream" (ACCOUNTING.md, journal 236) is true of the files and
false of the function. MB tests how much of a container's interaction is pure deletion, which is worth knowing, but it
is not "the response obtained independently of the assembled trajectory" asked by journal 234.

### 1.6 The experiment that separates the two readings

Reading A: the interaction is a property of the pair (block, coder), a fixed linear function of the original's
response. Reading B: a large regression fitted along the assembled trajectory transfers between windows.
Three controls on known container arms, each a few passes, none run so far:
- off the trajectory: Q' fitted at a displacement that owes nothing to the recursion (isotropic, or another arm's,
  same norm a token), then law F. A holds if the KL error stays under about twice F's; B if it goes toward K0's.
  In the toy the map is the same at .05, .25, 1 and 4 times the gap (R2 .710, .711, .713, .700); the journal's
  derivative route failing on real containers (V2: +6 to +22 %, point 232) says the real ones are not pure deletions.
- less freedom: the same law with Q' a scalar, a diagonal, rank 8, rank 64. A law has few numbers. In the toy the
  right scalar is 12 to 27 % too high in KL even for a pure deletion: I expect the scalar to fail on real arms.
- a random-weight twin of the 0.6B through the same builder: if K0's factor and F's error are the same there, the
  sentence is about deletion coders and not about trained networks.
The regressor matters, and this is to the journal's credit: in the toy a regression of I on the gap d itself fails
like K0 (R2 .09 to .18, KL 1.5 to 2.6 times too high). "A function of the original's response" is the right carrier
for deletions. It is the wrong one in section 3.4.

## Attack 2. Minimality: what is redundant

### 2.1 The simplest formulation that reproduces the tables

Mean absolute error of the predicted joint KL, per cent, *computed* by `a_tables.py` and `a_tables2.py` (25 known arms
of the duel, same arms for every column; the 31-arm table of journal 226 in brackets where it differs):

| level | what it adds | 4 bits and more (12) | 3 bits (11) [15] | under 1 bit (2) [4] |
|---|---|---|---|---|
| plain sum of single-group KLs | nothing | 8.6 | 27.3 [31.7] | 11.6 [13.7] |
| K0, transport by the original | the vector recursion, I = 0 | 3.9 | 24.1 [22.7] | 176 [185] |
| v1, one linear operator on the original's output, read on the clean stream | Q, no displaced probe | 2.0 | 14.8 | 3.0 |
| F, the same with Q' read on a displaced stream | one probe a group | 1.9 | 12.2 [11.5] | 3.5 [3.1] |
| v4, c and r2 read at three scales | three probes a group | 1.4 | 9.8 [8.4] | 4.5 [3.6] |
| assembled model on 32 train windows | no law | 3.2 | 7.8 | .6 |

What each step buys, paired over arms, difference of absolute errors with a bootstrap CI95 over arms:
- K0 to v1: -1.9 [-3.6, -.2] at 4 bits and more; -9.3 [-14.6, -3.2] at 3 bits; -173 under 1 bit. Real.
- v1 to F (the displaced probe of the response): -.1 [-.7, +.6]; -2.6 [-7.0, +1.8]; +.5. Not separated anywhere.
- F to v4 (memory and energy read): -.5 [-1.4, +.5]; -3.1 [-7.3, +1.2] on the 15 arms at 3 bits, v4 nearer on 10;
  +.5 [-.3, +1.1] under 1 bit. Not separated anywhere.
- "About 3 points at 3 bits" (journal 226, dossier section 2) is one model: 0.6B, 7 arms, v4 7.5 for F 16.2, five of
  them the same GPTQ coder (three independent seeds, two sequential); SmolLM2, 6 arms, 7.1 for 8.5; Llama, 2 arms, 15.4 for 4.6.
- v4 against the train assembly: +.3 [-1.4, +2.1]; the assembly is nearer at 3 bits on 8 arms of 11 and under 1 bit
  on 2 of 2.

So the minimal form that reproduces the measured tables within their own resolution is v1:

    Fhat_k(x) = (1 - Q_k + N_k) F_k(x) + b_k |x|,    N_k a random matrix of mean zero and row covariance S_k,

one linear operator T_k = 1 - Q_k + N_k acting on the ORIGINAL group's output, read on the clean stream. In it the
three names are three readings of T_k: the lost response is 1 - E[T_k] applied to G; the memory is
c = <g, g + G>/|g|^2; the energy is r2 = |g + G|^2/|g|^2, both computed from the original model. This answers the
operator's question with a yes that is already scored: it is law.py's own docstring ("coding error as a random
function conditional on the original"), 7.7 % over 25 arms. v3, v4 and v5 exist because that one-operator form was
judged too weak at 3 bits; the tables above say the judgment rests on the 0.6B's GPTQ arms.

### 2.2 Terms and names that are redundant

- The memory c is not a term of the KL. IDENTITY: in v4 the residual part is c eps + sqrt(r2 - c^2) |eps| z, of
  energy r2 |eps|^2 whatever c. c enters the final energy only through the cross term 2 c <eps, d + (1 - Q') G>, the
  correlation of a group's own clean residual with the gap it inherits (eps is orthogonal to g and to the mean by
  least squares). *Computed*, toy (section 3.8): replacing the read c by c/2 or by 0 with r2 kept moves the predicted
  KL by at most 1.8 % on five coders. *Measured*, journal 218: computing c instead of reading it costs .8 point. A
  quantity that can be set to zero is not what a law should be named after. Journal 226 says so in other words.
- Q' carries two different objects under one symbol. Under 1 bit it is close to a loss of the response (scalar share
  kappa .32 and .50, journal 210). At 3 bits the scalar share is .009 (rounding) and .011 (GPTQ) (*computed* from
  `theory10/direction/by_block_k.csv`, 27 MLPs each, never negative), while the matrix still carries 28 to 66 % of
  I: there Q' is a regression of what the error matrices read of the gap, with no "share" in it. "Lost response" is
  a correct name for deletions only.
- alpha, noise and top-1 are readouts of the predicted final gap, not further predictions: any stream predictor gives
  them, the train assembly included. On running text the KL alone gives the top-1 within 2.2 points and the pair
  (alpha, noise) did not beat it (journal 230, control 4); the square root is published (journal 237).
- The compensable share is a functional of the predicted gap and of the activations (CoreQ's coefficient, journal
  235). It needs no term of its own.
- The crossover a_c is a statement on r2, the term that buys nothing under 1 bit; the per-group crossover predicts
  joint over sum poorly (rank .43, journal 204). It is an observation on probes, outside the KL law.
- Levels 3 and 4 of the proposed architecture (z~ = alpha z + b + eps, then decisions) have one measured degree of
  freedom on this bench, the KL.

### 2.3 Is "law" the right word

No, for three reasons. (1) Every coefficient is read per arm and per group; none is shown invariant across coders,
rates or models (V4.md says it of c and r2; Q' is read). (2) The object is a fitted linear surrogate of each coded
group with millions of numbers, chained through the exact identity. (3) What is law-like in the record is elsewhere
and small: the sign of the energy slope by coder type on four models (journal 205, 209), kappa from the mask (rank
.95 to .98, journal 212), and the regime table itself. "Closure of the published recursion by a fitted linear
surrogate of the interaction" says what is there. "Accounting" is the journal's own word in point 179.

## Attack 3. Counterexamples, built here

Toy (`toys/toy.py`, numpy, *computed*, seconds of CPU): a residual stack of 8 gated MLPs, D = 48, 144 hidden units,
F(x) = Down [act(Gate n(x)) * (Up n(x))], n the RMS norm, RANDOM Gaussian weights, each block's output set to .3 of
the stream, a random head of 96 tokens; 4,096 train tokens for every fit, 4,096 other tokens scored. The truth is the
assembled toy. Every law reads the clean error on the scored tokens exactly, as the journal's do, and models only I.
Columns: K0 (I = 0); v1 (Q read on the clean stream, kernel noise as `law.py`); S (one scalar a block, read at the
law's own displacement); Fm (D x D ridge map of I on G at the law's own displacement, the journal's ridge, mean part
only); F+ (Fm plus the regression residual added as an independent draw: this is the journal's "added", not its F;
its F is the last column of table G); Rd (the same ridge on the gap d instead of G); iso (map fitted at an isotropic
displacement of the same norm); TA (the assembled toy on the train tokens). All entries are predicted over true KL.
The toy is not a model of a trained network. It says what follows from the coder's geometry alone.

### 3.1 The base cases (`toys/toy.out`)

| coder | KL | t | R2 of I on G | on d | scalar | K0 | v1 | S | Fm | F+ | Rd | iso | TA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deletion .25 | .568 | .20 | .57 | .17 | .24 | 1.39 | 1.00 | 1.12 | 1.00 | 1.07 | 1.48 | 1.08 | 1.03 |
| deletion .50 | .978 | .34 | .72 | .18 | .51 | 1.74 | .99 | 1.14 | .99 | 1.08 | 1.87 | 1.08 | 1.02 |
| deletion .75 | 1.371 | .44 | .86 | .17 | .75 | 2.05 | 1.00 | 1.12 | 1.01 | 1.07 | 2.10 | 1.07 | 1.00 |
| deletion .50, down refitted | .773 | .27 | .62 | .10 | .41 | 1.69 | 1.03 | 1.19 | 1.01 | 1.13 | 1.94 | 1.13 | 1.00 |
| deletion .75, down refitted | 1.177 | .39 | .79 | .11 | .67 | 2.02 | 1.01 | 1.15 | 1.00 | 1.10 | 2.20 | 1.10 | .99 |
| white weight noise .2 | .295 | .11 | .16 | .12 | .00 | 1.02 | 1.01 | 1.11 | 1.01 | 1.09 | 1.09 | 1.09 | 1.01 |
| white weight noise .4 | 1.052 | .46 | .15 | .13 | .00 | 1.03 | 1.02 | 1.28 | 1.02 | 1.22 | 1.25 | 1.23 | 1.01 |

Readings. (1) The under-1-bit row of journal 226 appears with no trained network: K0 1.4 to 2.05 times too high, a
linear map of G within 1 to 3 %. With depth the excess grows and levels: 1.54, 1.74, 1.90, 1.88 at 4, 8, 16, 32
blocks (`toy2.out`, F). (2) The map read on the clean stream (v1) is as good as the one read on the displaced stream.
(3) A map read off the trajectory (iso) equals the one read on it. (4) ONE SCALAR A BLOCK IS NOT ENOUGH, even the
exact one (kappa = p): 12 to 19 % too high. The object is a matrix, "share" undersells it and a law in one number a
group is not what the data support. (5) The gap d is the wrong regressor. (6) White noise needs nothing, and adding
the residual as a draw overshoots (the journal's "added": too high on 25 arms of 25, 13.3 % in mean).
Where the toy does NOT match the record: its plain sum is 30 % too high under deletion (1.268 for .978, `toy4.out`)
where the real containers' is 6 to 23 % too low; its K0 factor is smaller; white noise shows no interaction that
matters while real 3-bit rounding does. Those gaps are where the networks' own structure is.

### 3.2 A. An error field independent of the input (Fhat = F + a constant vector a block)

I = 0 exactly, K0 is exact, every regression returns zero (R2 0.00): all columns 1.00 at KL .22 and 1.57. The
approximation does not fail; "a share of the response" is empty. Real compression that looks like it: the b_k |h|
term of the laws, mean shifts, a bias left by a coder. Harmless.

### 3.3 B. A coded block that answers MORE than the original (Fhat = (1 + k) F)

| coder | KL | kappa | R2 of I on G | K0 | v1 | S | Fm | Rd |
|---|---|---|---|---|---|---|---|---|
| gain +.3 | .110 | -.30 | 1.00 | .65 | 1.00 | 1.00 | 1.00 | .72 |
| gain +1.0 | .799 | -1.00 | 1.00 | .39 | 1.00 | 1.00 | 1.00 | .59 |
| gain -.5 (reference) | .397 | +.50 | 1.00 | 2.37 | 1.00 | 1.00 | 1.00 | 2.41 |

The regression form survives with a negative Q'; the NAME fails, and K0 errs on the low side by up to 2.6 times.
Real compressions on that side: every arm where K0 is too low in `duel/figure.csv` (*measured*: the four GPTQ arms
of the 0.6B at 3 bits, -18 to -35 %; Llama's independent GPTQ, -25 %; SmolLM2's, -14 %). There the scalar share is
+.011 (not negative): the excess is not a larger response, it is section 3.6.

### 3.4 C. A response the original does not span (the failing case)

The original neither reads nor writes 12 of the 48 coordinates; the coded block adds a linear error that writes into
them from the live ones (the source) and reads them back with gain g, the same map in every block (coherent) or a
fresh rotation in each (rotated). The head does not read them either: the damage passes through the norm only.

| coder | KL | t | <I,d>/d^2 | R2 of I on G | on d | K0 | v1 | S | Fm | F+ | Rd | TA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| coherent, g .15 | .075 | .35 | +.15 | .27 | .97 | .28 | .22 | .32 | .40 | .45 | .96 | 1.00 |
| rotated, g .15 | .012 | .09 | -.03 | .26 | .97 | 1.28 | 1.02 | 1.49 | 1.18 | 1.33 | 1.04 | .98 |
| coherent, g .30 | .256 | .99 | +.29 | .24 | .98 | .08 | .06 | .14 | .18 | .26 | .95 | 1.00 |
| rotated, g .30 | .014 | .10 | -.05 | .21 | .98 | 1.12 | .90 | 2.13 | 1.08 | 1.81 | 1.01 | .97 |

Every law built on G fails, by a factor 2 to 16 on the low side when the part of I outside the span of G is
coherent with the gap, and on the high side by up to 2 when it is not and is drawn as noise. A regression on d is
within 5 %. APPROXIMATION made explicit: laws v1 to v4 assume that what the map on G leaves is a draw independent of
d (V4.md says "an assumption"). A component b d of the interaction outside the span of G multiplies the gap by
(1 + b) a group; a draw of the same energy multiplies its energy by (1 + b^2). The law's energy falls behind by about
2 b a group.
Real compression that looks like it. (i) CONJECTURE, cheap to test: the "slow leak along depth" of the 0.6B's
independent GPTQ (journal 215: v4 at .88 of the true energy after the last group, no jump, every law low). A
coherent share of b = .0012 a group over 54 groups gives exp(-2 x 54 x .0012) = .88 (*computed*). A part of I of one
thousandth of the gap, invisible in any R2, is enough. The reading is one number a group on a known arm:
<I + Q' G, d>/|d|^2 on the assembled train windows. (ii) The massive position of journal 208: a state the bench
restores at position 0 and not at its copy, whose loss holds 98 % of the error energy after block 2. (iii) Any coder
built on the damaged stream with a target that pulls the stream back (LoaQ's target, journal 225, 230): its
interaction contains a term along -d by design. In the toy (`toy4.out`) that case did NOT break the G map, because
the correction is made of the kept units' activations: Fm 1.02 to 1.04, v1 1.05 to 1.09, the scalar 1.18 to 1.27,
and the train assembly itself falls to .88 and .94 because the coder was fitted on those tokens. No law has been
scored on a compensated arm in the journal.

### 3.5 D. Saturating nonlinearities at large gaps

| coder | KL | t | R2 of I on G | K0 | v1 | S | Fm |
|---|---|---|---|---|---|---|---|
| deletion .75 + noise .4, RMS norm | 2.08 | .74 | .55 | 1.67 | 1.01 | 1.22 | 1.03 |
| deletion .75 + noise .8 | 3.22 | 2.26 | .25 | 1.34 | 1.00 | 1.19 | 1.04 |
| deletion .75 + noise 1.6 | 4.40 | 26.4 | .12 | 1.11 | .99 | 1.07 | 1.04 |
| deletion .50, no norm, tanh branches | 1.00 | .35 | .68 | 1.95 | 1.01 | 1.22 | 1.03 |
| deletion .75, no norm, tanh branches | 1.33 | .44 | .84 | 2.27 | 1.00 | 1.16 | 1.03 |
| white noise 1.6, no norm, tanh | 3.70 | 4.39 | .13 | 1.19 | 1.04 | 1.10 | .98 |

I could not make saturation break the regression in the toy. Two reasons, both worth knowing. At very large gaps the
KL nears its ceiling and every law scores well for nothing (4.40 nat here; the journal scores arms up to 4.6 nat for
a ceiling of 11.3, so its 3-bit roundings are not there yet). And a map fitted at .05, .25, 1 or 4 times the gap
carries the same share of the true interaction (`toy3.out`, I: .710, .711, .713, .700 for a deletion; .394 to .407
with noise on the kept weights; .144 to .151 for white noise). The journal's failure of derivatives at the clean
point on real arms (points 211, 227, 232) is therefore NOT a generic effect of a gated MLP behind a norm: it is
specific to trained weights or real coders, and it is not explained (journal 227 says the same).

### 3.6 K. A coder calibrated on the clean stream (`toys/toy5.out`)

White weight noise projected off the directions that hold 90 % of what each matrix reads on the clean train stream:
small where it was calibrated, larger off it.

| coder | KL | plain sum / KL | E_I/E_C | kappa | R2 of I on G | read r2 (median, max) | K0 | v1 | Fm | v4-like |
|---|---|---|---|---|---|---|---|---|---|---|
| white noise .8 | 2.80 | 2.43 | 1.23 | .00 | .13 | 1.13, 1.19 | 1.06 | 1.01 | 1.04 | 1.05 |
| calibrated noise .8 | .554 | 1.11 | .36 | .00 | .06 | 1.11, 1.15 | .96 | .94 | .96 | 1.01 |
| calibrated noise 1.2 | 1.214 | 1.25 | .85 | +.01 | .06 | 1.33, 1.42 | .91 | .88 | .90 | 1.02 |

This reproduces the GPTQ signature of the record with random weights: r2 above 1, the transport and every
response-only law too LOW, and only an energy read at the displaced stream repairs it. The interaction is then not a
share of the response at all (kappa .01, R2 .06): it is the coder's error growing off its calibration set, which is
published (arXiv 2610.11226, per `theory10/lit/BORDER.md`). So the second and third terms of v4 are, where they act,
another mechanism than the first, tied to another coder class. They are not properties of one operator.

### 3.7 E. A normalisation that changes the picture

IDENTITY: behind a pre-norm, G(d) = 0 and I = 0 for any d parallel to h, and the final norm removes a radial gap
from the logits. A loss of amplitude of the STREAM is invisible. The "amplitude kept" at the output is therefore not
transported amplitude: it is made at the last norm from the gap's size and direction (second mathematician's
proposition 11, alpha = r (1 + a + ...), r = |h|/|h + d|). Consequence for the proposed level 3: alpha is a readout of
the final gap, not a state variable that can be propagated block by block. Case C shows the other face: energy put in
coordinates nobody reads costs KL only through the norm (t = .99 for .26 nat). With the norm removed and bounded
branches the deletion rows are unchanged (table D).

### 3.8 G. The memory c is not a term of the KL (`toys/toy3.out`)

A v4-like law (Q', c, r2 read at the law's own train displacement), then c changed with r2 kept, 4 draws:

| coder | read c (median) | read r2 | c read | c/2 | c = 0 | r2 := 1 | r2 from the original's output, c = 0 (the journal's F) |
|---|---|---|---|---|---|---|---|
| deletion .5 | .79 | 1.01 | .998 | .999 | 1.016 | .990 | 1.014 |
| deletion .75, refit | .72 | 1.01 | .997 | 1.000 | .993 | .994 | .996 |
| white noise .4 | .77 | 1.04 | 1.037 | 1.040 | 1.043 | 1.025 | 1.034 |
| white noise .8 | .36 | 1.13 | 1.048 | 1.038 | 1.041 | 1.027 | 1.024 |

The read memory goes from .99 to .19 across blocks and coders and the KL does not care. The toy's r2 stays near 1, so
it says nothing on the energy except in table K.

### 3.9 H. Theorem and proof (random deletion)

THEOREM. W a D x n matrix of independent standard Gaussian entries; S a uniformly random set of m = p n columns, P
its coordinate projector; a a random vector with E[a a^T] proportional to the identity, independent of W and S;
G = W a, I = -W P a. Then (i) the best linear predictor of I from G is -A B^-1 G with A = W P W^T, B = W W^T, and it
carries the share tr(A B^-1 A)/tr(A) of E|I|^2; (ii) the best scalar is kappa = tr A / tr B and carries the share
tr A / tr B; (iii) E tr(A B^-1 A) / E tr A = (D + 2)/(n + 2) + (m - 1)(n - D)/((n + 2)(n - 1)), which tends to
p + (1 - p) D/n; E tr A / E tr B = p.
Proof. (i), (ii): normal equations, E[I G^T] = -A, E[G G^T] = B up to the common factor. (iii): write W = B^(1/2) V,
V V^T = 1; for a Gaussian W, V is uniformly distributed on the frames and independent of B. Then
tr(A B^-1 A) = tr(B M^2) and tr A = tr(B M) with M = V P V^T. By rotation invariance E[M] and E[M^2] are multiples of
the identity, so the ratio of expectations is E tr M^2 / E tr M. With Pi = V^T V a uniform projector of rank D,
tr M = sum over l in S of Pi_ll and tr M^2 = sum over l, l' in S of Pi_ll'^2. E Pi_ll = D/n,
E Pi_ll^2 = D(D + 2)/(n(n + 2)) (a Beta(D/2, (n - D)/2) variable), and sum over l' of Pi_ll'^2 = Pi_ll gives
E Pi_ll'^2 = [D/n - D(D + 2)/(n(n + 2))]/(n - 1) for l' different from l. Dividing gives the formula. QED.
The statement is on a ratio of expectations; *computed* single draws at D = 1,024 agree to three digits (.500, .680,
.847 at p = .25, .52, .77), and at D = 48 within .03.
Assumptions a real container breaks: the mask is chosen, not random (kappa .32 and .50 for shares .52 and .77); the
activation change is not isotropic (the toy's gated activations give .57, .72, .86 for .50, .68, .85); down is
refitted and the kept gate and up are coded; attention is cut to low rank on four matrices, which is a projection in
another basis for the output matrix only (q, k, v: not covered, not checked).

## Attack 4. The evidence, counted

### 4.1 What the claims rest on

| item | count |
|---|---|
| arms with a law scored against an assembled KL | 25 (duel) + 6 (blind, journal 213) + 4 (blind, 232) on three small models; 7 allocations of ONE object on the 4B; 8 arms of the 0.6B in the alpha and noise ladder (KL known) |
| model families for the KL | 3: Qwen3 (0.6B; the 4B once), SmolLM2-360M, Llama-3.2-1B (4 arms, 3 to 5 bits only). Probe-level signs add Qwen3-1.7B and Danube |
| arms under 1 bit | 8 on the bench (.5, .6, .75, .9 b/w on two models), plus 1.0 b/w of the 0.6B in the ladder of journal 230 |
| models under 1 bit | 2, both seen by every law |
| independent builders of the sub-1-bit coders | 1: `build_sub1.py`, the lab's map builder, MLP whole neurons, attention low rank, every group coded alone on the clean stream, 32 calibration windows, seed 0 |
| kinds of sub-1-bit coder | 1, a projection (deleted neurons, cut rank). No sign code, no sequential or trained recipe, not the recipe of the 21.77 result |
| calibration draws | containers 1; GPTQ 2 sequential and 3 independent on the 0.6B, 2 and 2 on SmolLM2; rounding has none |
| damage of the sub-1-bit arms | 1.39 to 3.21 nat, top-1 agreement with the original 32 to 48 % (`theory10/ladder/table.csv`) |
| blind, and for what | the joint of an arm, hashed seconds before; the same bench, windows, code and models. The two .75 b/w arms: the rate was known |

Effective sample. Two seeds of one arm repeat the law's error to .2 to 3 points (*computed* from `figure.csv`: 0.6B
independent GPTQ -11.3 and -11.5, sequential -6.8 and -7.0; SmolLM2 sequential +10.2 and +13.2), and the four rates
of a container on one model repeat it (F: -6.9, -6.0, -4.6, -5.2 on the 0.6B; -.1, -.2, +1.0, +.8 on SmolLM2). The
error is a property of the cell (model, coder type). There are about ten cells, two of them under 1 bit.

Trivial rivals under 1 bit, *computed* (`a_const.py`), six blind containers, mean absolute error: plain sum 15.3;
plain sum times 1.135, the constant read on the two known .5 b/w arms, 4.7; F 3.0; v4 3.4; K0 191. F against the
constant: 1.7 points, CI95 [-1.5, +5.9], F nearer on 3 arms of 6. The assembled model on the train windows: .9
(journal 232, four arms). "+190 % against 3 %" measures the failure of one rival, the lab's own implementation of a
recursion its authors never proposed as a forecast under 1 bit. Against the best trivial rival the law's gain under
1 bit is not established.

Out of the bench. One object: the sealed 4B, +14.3 % for a line at 15, too high on seven sets of seven (9 to 14 %),
rank correlation .68 once the served form is used (journal 222). The in-bench 4 % does not carry.

"Unseen" families. Llama-3.2-1B has four arms in the duel, and both Llama and Pleias had 1.0 b/w neuron containers
built and assembled on 2026-12-26 (journal 144 and 150: Pleias neurons, joint 1.643 nat for single sums of 1.175);
Pleias was also run at .75 and 1.5 b/w on the recipe bench (journal 141, 142).
They are unseen for rates other than 1.0 b/w and for this bench, not as families.

### 4.2 Multiplicity

Lines scored on 2026-12-28, my count from the journal's text (points 209 to 232; "holds, not decided" counted as
held, gates not counted): 34 held of 56.

| point | lines | held |
|---|---|---|
| 209 audit of the crossovers | A1 to A5 | 5 of 5 |
| 210 direction | D1 to D4 | 3 of 4 |
| 211 v5 and its sweep | V5-1 to 4, A1 to A4 | 5 of 8 |
| 212 mask and sign | K1, K2, S1, S2 | 3 of 4 |
| 213 blind arms | B1 to B4 | 2 of 4 |
| 214 saturation | SAT-1 to 3 | 1 of 3 |
| 215 swaps | W1 to W5 | 2 of 5 |
| 218 pairs | X1 to X3 | 3 of 3 |
| 220 two objects | Y1 to Y4 | 1 of 4 |
| 222, 223 the 4B | T1 to T7 | 6 of 7 |
| 227 the response | Z1 to Z6 | 2 of 6 |
| 230 decision | P1 | 0 of 1 |
| 232 ladder, part A | L2, L3 | 1 of 2 |

By kind. Lines saying that the probe law is within 15 % (B4, L2, T1) all held: three lines, and a 15 % line is one the
plain sum passes on 2 of the 4 blind containers of point 232. Lines replacing a probe by something computed or
naming a mechanism (V5, SAT, W, Y, Z, L3: 23 lines) held on 8. The one line on a benchmark (T7) failed. The stated
odds carried little information (W1 at .65 failed; Y1 and Z1 at .40 and L3 at .45 failed; the K agent's four 80 %
bands of points 183 and 184 were all missed), so no forecast of tonight's mask lines should be leaned on.

Contestants. At least twelve laws or variants have been scored on the same 25 joints (plain sum, K0, added, v1, F,
v3, v4, v5, v5r, v5s, V2, R1 to R4, seven hybrids). "The best law changes with the model: v4 on the 0.6B, v3 on
SmolLM2, F on Llama" (journal 175). v4 was frozen before its blind arms, which is clean; the dossier's under-1-bit
headline then moves to F, chosen after the fact over v4 for about half a point.

Noise floor. Journal 228: nothing under .03 to .05 nat is decided by one calibration draw. The three independent
GPTQ seeds of the 0.6B give joints of .750, .731 and .678 nat, a spread of 10 %. A law reads the weights it predicts,
so its own error is not subject to that floor; every sentence comparing two coders, two doses or two picks is. That
covers the dose (withdrawn) and stream against local target under sequential GPTQ. The .0051 nat by which the law's
pick beats the sum's on the 4B is on one draw of the coded matrices and has not been repeated on a second.

### 4.3 What a hostile referee accepts, and what he sends back

Accepts as written:
- the identity and the accounting of passes (published, and journal 236 is candid);
- OBSERVATION: for the lab's containers on two small models the transport by the ORIGINAL network overstates the KL
  2.7 to 3.0 times on eight arms, and a linear map of the original's response removes the excess;
- v4 within 15 % on ten blind arms of two known models; no law needed at 4 bits and more;
- the sign of the energy slope by coder type on four models in two averaging forms, as a description of probes;
- kappa of a container's MLP from its mask, rank .95 to .98, as a post hoc reading on known models;
- every negative result of the dossier's section 3. They are the most solid part of the record.

Sends back, with the test he asks for:
1. "The lost response alone predicts KL, amplitude, noise and top-1 under 1 bit, blind." Test: the same arms with
   v1, with a scalar Q', with Q' read off the trajectory, with the plain sum times a constant, and the train assembly
   in every table; then a second coder kind and a family where the plain sum is far off (section 5).
2. "Memory and fresh energy are worth 3 points at 3 bits." -3.1 [-7.3, +1.2], one model. Test: three more
   calibration seeds on SmolLM2 and one other model at 3 bits, paired over windows and seeds; or drop the sentence.
3. "The law predicts amplitude and noise before assembly" (journal 230, 231). Eight arms, one model, KL already
   known, and the pair says nothing the KL does not. Test: two arms at matched KL with alpha differing by .1 or more,
   on a second model, forecast hashed.
4. "The law holds on the 4B." Biased on seven of seven. Test: the same job in the served form with block 0 coded and
   position 0 not restored, and the cause of the bias (sequential coding of the sealed file is my first suspect,
   section 3.4 iii).
5. "The crossover names the regime." Values depend on the averaging form by 7 to 59 %, rounding scatters from .17 to
   1.30, and it does not predict joint over sum (rank .43). Keep as an observation on r2.
6. "MB carries a probe-free claim." See 1.5. Test: v1, and a law whose response is a few numbers a group.
7. "A family never opened." See 4.1.

## Attack 5. The strongest honest claim, and what would refute it

The claim, three sentences.
(1) For one kind of sub-1-bit coder, the lab's containers (whole MLP neurons deleted, attention cut to low rank, each
group coded alone, .5 to .9 b/w, 1.4 to 3.2 nat, Qwen3-0.6B and SmolLM2-360M), carrying each group's clean error
through the original network overstates the assembled KL 2.7 to 3.0 times, because a coded group answers an inherited
gap with a projection of the original's answer; a linear map of that answer, fitted on 32 train windows, gives the KL
within 7 % on eight arms, each hashed before its joint, and the top-1 agreement within 1.7 points on four.
(2) A random untrained stack with deleted units shows the same thing, so this is a statement about projection coders
in residual networks and not about what training does; the trained network enters through which units go (they carry
.32 and .50 of the response for .52 and .77 of the count) and through everything at 3 bits, where the fitted
surrogate reaches 8 to 12 % and its two further terms are not separated from zero.
(3) Nothing here predicts what assembling the model on the same 32 train windows does not predict as well or better,
no law has changed a decision that held on a benchmark, and under 1 bit the plain sum of single-group KLs times one
constant is not yet separated from the law.

Three experiments designed to refute it, ranked by information for their cost. None was run.

E1. The control table on the ten known container arms (.5 to 1.0 b/w, two models). About one hour of Mac GPU, 0 $.
Columns: F; v1 (code exists, `laws.py`, contestant "v1"); F with Q' restricted to a scalar, to a diagonal, to rank 8
and rank 64 (truncate the fitted map, no new pass); F with Q' fitted at an isotropic displacement of the law's norm,
token by token, and at the displacement of ANOTHER arm (.5 b/w map used at .9 and back); plain sum times a constant
fitted on the other model; train assembly. Per-window predictions kept, paired bootstrap over windows.
Kill lines. (a) Q' off the trajectory worse than 15 % on half the arms: sentence (1) holds only as a description of
the assembled trajectory, and the probe-free claim is dead for containers. (b) v1 within 5 points of F on eight arms
of ten: the displaced probe is redundant under 1 bit and the tautology objection is void there, in favour of a
smaller law. (c) the constant within 2 points of F in the paired bootstrap: no law is needed under 1 bit on these
families. (d) rank 8 as good as full rank: the law has a few numbers a group and can be called one. Every outcome
moves the claim; this is why it comes first.

E2. A family where the plain sum is far off, on arms not assembled on this bench. Pleias-350m, neurons-only
containers: joint over single sums 1.40 at 1.0 b/w (1.643 for 1.175 on 8 windows, as I read journal 144), against
1.07 to 1.20 on the two bench models. First check that ratio on the known 1.0 b/w arm with this bench's 32 windows:
the map's own containers on the same model gave about 1.0 on the recipe bench (journal 141), so the 1.40 may belong
to the neurons-only form. If it stands, build .5 and .6 b/w (1.0, .75 and 1.5 b/w were assembled on other benches:
journal 144, 141, 142), hash F, v1, the constant rival (1.135) and K0, then assemble. Two to three hours with the
builds. Kill: F outside 15 % on two arms of two, or no nearer than the constant rival. It is the one family on disk
where the constant should fail, so it separates the two. Declare that the family was opened on 2026-12-26.

E3. A sub-1-bit coder that is not this projection, and one that is not coded group by group. (a) A sign code with
group scales at 1.0 to 1.125 b/w (the starting point of arXiv 2607.14630), calibrated by the lab's grouped GPTQ,
kept if its joint is under half the ceiling; (b) the lab's own stacked recipe at .970 b/w before and after its
global stage, the only sub-1-bit model here that anyone would serve. Laws K0, v1, F, plain sum, train assembly, all
hashed. Half a day. Kill: K0 within 30 % on the sign code (the factor 3 is then a property of deletions, and "under
1 bit" must leave every sentence), or F outside 15 % on the trained recipe (the law does not reach the product; my
expectation from section 3.4 iii and from the 4B is a bias on the high side). This is the experiment that decides
whether the claim touches the 21.77 result at all.

Not in the three, because it is cheap and already implied: the random-weight twin of 1.6, and the coherence reading
of 3.4 (i), one pass on a known arm.

## Attack 6. Questions the three notes must answer

1. Your single operator: is it T_k = 1 - Q_k + N_k acting on the original group's output, that is law v1 of
   `law.py`? If yes, it is already scored (7.7 % on 25 arms; 2.0, 14.8, 3.0 by regime): what do you add? If not,
   write the difference as a formula and say on which arm of `duel/figure.csv` the two forms differ by more than the
   arm's standard error.
2. In your formalism, which quantity is NOT a readout of the exact recursion run on the calibration windows? Name
   one prediction that the assembled model on 32 train windows cannot make and that your form makes.
3. Is the memory c in your final form? The residual's energy is r2 |eps|^2 for every c. If c stays, give the cross
   term it enters and its measured size; if it goes, say so and rename.
4. Q' is a share (.32 to .50) under 1 bit and has a scalar part of .01 at 3 bits while still carrying 28 to 66 % of
   I. One object or two? If one, derive both regimes from it; if two, the unification breaks there: say it.
5. Does your form contain the calibrated coder (r2 above 1, K0 too low, table K) and the projection coder (K0 too
   high) as two limits of one expression, with the coder's class as an input, or does it fit each after the fact?
6. What in your theory is a property of trained networks? The regime table is reproduced by random weights. Give
   the statement that fails on a random-weight twin, and its predicted size on the twin.
7. The term outside the span of G: your noise is independent of d by assumption. Bound the error of that assumption
   in terms of b = <I + Q' G, d>/|d|^2, and say what your form predicts for the 0.6B's GPTQ leak (.88) and for the
   4B's bias (+9 to +14 %), with the sign.
8. How many numbers a group does your law need, and how does its KL error grow as the map is cut to rank r? A
   formula with D^2 fitted numbers a group is a surrogate; state the smallest sufficient statistic.
9. Level 3: alpha is formed at the last norm (3.7). Is it a state of your recursion or a readout? If a readout,
   remove it from the propagation level. Level 4: on this bench the decision has one measured degree of freedom, the
   KL (journal 230). What second quantity does your form predict to matter, on which arms, by how many points?
10. Level 1, the optimum over admissible transformations: every decision use tried here failed or tied (4B pick on
    MMLU, the dose, the K-list, the matched-KL control). Which decision does your form change, with its expected
    size against the calibration-draw floor of .03 to .05 nat and against 14,042 MMLU questions (se .32 point)?
11. What depends on quantization and what holds for any perturbation of the parameters? Place a low-rank update, a
    pruned network and a fine-tune delta in your form and say which of the three coder classes each falls in.
12. Give one falsifiable prediction with a number and a kill line for each of: a scalar Q' on containers (my toy says
    12 to 27 % too high); a Q' read off the trajectory; Pleias at .5 and .6 b/w; a sign code at about 1 bit.
13. Which of your statements is IDENTITY, which is a THEOREM with a proof I can check line by line, and which is a
    fit? If a theorem assumes isotropy, independence across blocks or small gaps, give the measured size of the
    violation on one arm from the arrays on disk.

## What I could not check

- No model was run. Every statement on what v1, a scalar Q', an off-trajectory probe or the constant rival would do
  on real arms beyond the tables on disk is a prediction, from a toy with random weights.
- v1 under 1 bit rests on two known arms. I did not find it on any other container arm.
- The noise term of my toy's laws is simpler than the journal's; table G is the closest to its v4 and F. The toy has
  no attention, no trained structure, 8 blocks, D = 48.
- The share of I carried by the mean part (`a_traj.py`) includes v4's (c - 1) eps term and is read on the first draw
  of the validation walk; journal 175 quotes 72 and 83 % for another form, with the massive position in.
- The count of lines (34 of 56) is from the journal's text, not from the hashed LINES files.
- The Llama arrays and both reserved models were not opened; the statement that they were assembled on 2026-12-26
  is from journal points 144 and 150 only.
- The train assembly's .9 % on the blind containers is the journal's number (232); its per-arm values are not in
  `ladder/table.csv`.
- I did not read `unify2/M1`, `M2`, `M3`, the mask run's results, or anything written after journal point 237.
- The bit count of the law's description (25 times the .5 b/w container) assumes float32 and the three D x D arrays
  the code stores; it is an order of magnitude.
- That "singles" in journal 144 is the plain sum of single-group KLs on the same 8 windows is my reading of that
  point; E2 starts by rechecking it.
- Prior art: I relied on the three audits; no search of my own.

## Appendix. Code and raw outputs of the toys

All in `/Users/pjmalandrino/llvq-sub1bit-runs/unify2/CRIT/toys/`; each `.py` has its `.out` beside it, seeds fixed,
`nice -n 10 python3 <file>` reproduces it in under two minutes on two threads.
- `toy.py`: the stack, the coders, the journal's ridge, the laws, the base table (3.1). Listed below in full.
- `toy2.py`: cases A (bias), B (gain), C (dead subspace), D (large gaps, no norm), E (probe scale), F (depth).
- `toy3.py`: G (memory against energy in a v4-like law), H (the theorem, checked), I (probe scale with noise).
- `toy4.py`: J, sequential coders with a local and a stream target.
- `toy5.py`: K, the coder calibrated on the clean stream.
Recounts of the lab's tables: `a_tables.py` (duel/figure.csv), `a_tables2.py` (theory10/sat/table.csv), `a_traj.py`
(duel/windows/truth_*.npz, q and s arms), `a_const.py` (the one-constant rival).

```python
"""Toy residual stacks of gated MLPs with RANDOM weights (nothing is trained), numpy, CPU, seconds.
A block: F(x) = D act(G n(x)) * (U n(x)),  n = RMS norm (or identity), act = SiLU (or tanh on both branches).
Truth: d' = d + Fhat(h + d) - F(h).  Every 'law' reads the clean error e = Fhat(h) - F(h) on the SCORED tokens exactly, as the journal's laws do,
and models only the interaction I = [Fhat(h+d) - Fhat(h)] - [F(h+d) - F(h)].
 K0    I = 0                                         (transport by the original)
 Fm    I = -Q' G, Q' a D x D ridge map of I on G fitted on TRAIN tokens at the law's own recursive displacement, nothing else (the mean part alone)
 F     Fm plus the regression's residual ADDED as an independent draw. This is nearest to the journal's contestant "added", NOT to its law F:
       the journal's F scales the clean residual by the original's output (toy3.py, last column, is that form)
 S     as F with Q' one scalar a block
 Rd    I regressed on d itself instead of on G (same ridge, same tokens): no reference to the original's response
 v1    Q read on the CLEAN stream only (regression of e on g over tokens), kernel noise as law.py's PN: no coded block on a displaced stream
 iso   Q' fitted at an isotropic displacement of the same norm per token (no recursion on the direction)
 TA    the assembled toy on the TRAIN tokens, used as the prediction for the scored tokens
Scores: predicted / true KL at the head, and predicted / true final error energy."""
import os; os.environ.setdefault("OMP_NUM_THREADS","2"); os.environ.setdefault("OPENBLAS_NUM_THREADS","2"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS","2")
import numpy as np
D,NH,L,V,NT=48,144,8,96,4096
def rmsn(x): return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-8)
def silu(z): return z/(1+np.exp(-z))
class Blk:
    def __init__(s,rng,norm=True,act="silu",dead=0,a_in=1.3):
        s.G=rng.standard_normal((NH,D))*a_in/np.sqrt(D); s.U=rng.standard_normal((NH,D))*a_in/np.sqrt(D); s.Dn=rng.standard_normal((D,NH))/np.sqrt(NH); s.norm,s.act=norm,act
        if dead: s.G[:,-dead:]=0; s.U[:,-dead:]=0; s.Dn[-dead:]=0
    def a(s,x,G=None,U=None):
        x=rmsn(x) if s.norm else x; G=s.G if G is None else G; U=s.U if U is None else U
        return silu(x@G.T)*(x@U.T) if s.act=="silu" else np.tanh(x@G.T)*np.tanh(x@U.T)
    def __call__(s,x): return s.a(x)@s.Dn.T
class Net:
    def __init__(s,seed=0,norm=True,act="silu",dead=0,gain=.3):
        r=np.random.default_rng(seed); s.dead=dead; s.B=[Blk(r,norm,act,dead) for _ in range(L)]
        sp=np.arange(1,D+1)**-.5; Q,_=np.linalg.qr(r.standard_normal((D,D))); s.A=Q*sp; s.A/=np.sqrt((sp**2).mean()); s.m=.3*r.standard_normal(D); s.Uh=r.standard_normal((V,D))/np.sqrt(D); s.tau=2.5
        if dead: s.A[-dead:]=0; s.m[-dead:]=0; s.Uh[:,-dead:]=0
        x=s.data(1,2000)
        for b in s.B: b.Dn*=gain*np.sqrt((x*x).mean())/np.sqrt((b(x)**2).mean()); x=x+b(x)
    def data(s,seed,n=NT): return np.random.default_rng(1000+seed).standard_normal((n,D))@s.A.T+s.m
    def clean(s,x):
        H=[x]
        for b in s.B: H.append(H[-1]+b(H[-1]))
        return H
    def logp(s,h): z=s.tau*rmsn(h)@s.Uh.T; z=z-z.max(-1,keepdims=True); return z-np.log(np.exp(z).sum(-1,keepdims=True))
    def kl(s,h,hd): p,q=s.logp(h),s.logp(hd); return float((np.exp(p)*(p-q)).sum(-1).mean())
# ---------------- coders: each returns a list of functions Fhat_k(x)
def c_del(net,p,seed=0,refit=False,xtr=None):
    r=np.random.default_rng(50+seed); out=[]; H=net.clean(xtr) if refit else None
    for k,b in enumerate(net.B):
        keep=np.sort(r.permutation(NH)[int(round(p*NH)):]); Dk=b.Dn[:,keep].copy()
        if refit: a=b.a(H[k])[:,keep]; Dk=np.linalg.solve(a.T@a+1e-3*np.trace(a.T@a)/len(keep)*np.eye(len(keep)),a.T@b(H[k])).T
        out.append(lambda x,b=b,keep=keep,Dk=Dk:b.a(x)[:,keep]@Dk.T)
    return out
def c_rtn(net,t,seed=0):
    r=np.random.default_rng(70+seed); out=[]
    for b in net.B:
        ns=lambda W:W+t*np.sqrt((W*W).mean())*r.standard_normal(W.shape); G,U,Dn=ns(b.G),ns(b.U),ns(b.Dn)
        out.append(lambda x,b=b,G=G,U=U,Dn=Dn:b.a(x,G,U)@Dn.T)
    return out
def c_bias(net,s,xtr,seed=0):
    r=np.random.default_rng(90+seed); H=net.clean(xtr); out=[]
    for k,b in enumerate(net.B): v=r.standard_normal(D); v*=s*np.sqrt((b(H[k])**2).sum(-1).mean())/np.linalg.norm(v); out.append(lambda x,b=b,v=v:b(x)+v)
    return out
def c_gain(net,kap): return [lambda x,b=b:(1+kap)*b(x) for b in net.B]
def c_null(net,s,gam,xtr,coherent=True,seed=0):
    """an added linear error that writes into, and reads, coordinates the original neither reads nor writes (the last net.dead ones)"""
    r=np.random.default_rng(110+seed); H=net.clean(xtr); dd=net.dead; out=[]
    for k,b in enumerate(net.B):
        C=np.zeros((D,D)); R=r.standard_normal((dd,D-dd)); R*=s*np.sqrt((b(H[k])**2).sum(-1).mean())/np.sqrt(((rmsn(H[k])[:,:D-dd]@R.T)**2).sum(-1).mean()); C[-dd:,:D-dd]=R
        O=np.eye(dd) if coherent else np.linalg.qr(r.standard_normal((dd,dd)))[0]; C[-dd:,-dd:]=gam*O*np.sqrt((H[k]**2).mean())
        out.append(lambda x,b=b,C=C:b(x)+rmsn(x)@C.T)
    return out
# ---------------- regressions
PEN=(1e-5,1e-4,1e-3,1e-2,1e-1,1.)
def ridge(u,v):
    """the journal's ridge: three quarters of the rows fit, the last quarter chooses among six penalties. returns Z (v ~ u Z^T), held-out residual, held-out R2"""
    n1=len(u)*3//4; A=u[:n1].T@u[:n1]; B=v[:n1].T@u[:n1]; ev,W=np.linalg.eigh(A); BW=B@W; best=None
    for r in PEN:
        Z=(BW/(np.clip(ev,0,None)+r*ev.mean()+1e-300))@W.T; res=v[n1:]-u[n1:]@Z.T; E=float((res**2).sum())
        if best is None or E<best[0]: best=(E,Z,res)
    return best[1],best[2],1-best[0]/max(float((v[n1:]**2).sum()),1e-300)
def chol(C): ev,W=np.linalg.eigh((C+C.T)/2); return W*np.sqrt(np.clip(ev,0,None))
def fit_static(net,cod,Htr):
    P=[]
    for k,b in enumerate(net.B):
        g=b(Htr[k]); e=cod[k](Htr[k])-g; m,mv=g.mean(0),e.mean(0); Z,res,r2=ridge(g-m,e-mv); n1=len(g)*3//4
        P.append(dict(Z=Z,b=mv-m@Z.T,Lc=chol(res.T@res/float((g[n1:]**2).sum())),r2=r2))
    return P
def fit_probe(net,cod,Htr,mode,rng):
    """train recursion of the law itself; mode F (matrix on G), S (scalar on G), Rd (matrix on d), iso (matrix on G, isotropic displacement of the same norm)"""
    d=np.zeros_like(Htr[0]); P=[]
    for k,b in enumerate(net.B):
        h=Htr[k]; g=b(h); e=cod[k](h)-g
        if not d.any(): P.append(None); d=d+e; continue
        dp=d
        if mode=="iso": z=rng.standard_normal(d.shape); dp=z*np.linalg.norm(d,axis=-1,keepdims=True)/np.linalg.norm(z,axis=-1,keepdims=True)
        Gp=b(h+dp)-g; Ip=cod[k](h+dp)-g-e-Gp; u=dp if mode=="Rd" else Gp
        if mode=="S": q=float((Ip*Gp).sum()/(Gp*Gp).sum()); Z=q*np.eye(D); res=(Ip-q*Gp)[len(u)*3//4:]; r2=1-float((res**2).sum())/float((Ip[len(u)*3//4:]**2).sum())
        else: Z,res,r2=ridge(u,Ip)
        n1=len(u)*3//4; Lc=chol(res.T@res/float((u[n1:]**2).sum())); P.append(dict(Z=Z,Lc=Lc,r2=r2))
        G=b(h+d)-g; uu=d if mode=="Rd" else G; d=d+G+e+uu@Z.T+np.linalg.norm(uu,axis=-1,keepdims=True)*(rng.standard_normal(d.shape)@Lc.T)
    return P
def walk(net,cod,H,law,P=None,rng=None,noise=True):
    d=np.zeros_like(H[0])
    for k,b in enumerate(net.B):
        h=H[k]; g=b(h); e=cod[k](h)-g
        if law=="T": d=d+cod[k](h+d)-g; continue
        G=b(h+d)-g; y=d+G+e
        if law in("F","S","Rd","iso") and P[k] is not None:
            u=d if law=="Rd" else G; y=y+u@P[k]["Z"].T
            if noise: y=y+np.linalg.norm(u,axis=-1,keepdims=True)*(rng.standard_normal(d.shape)@P[k]["Lc"].T)
        if law=="v1":
            p=P[k]; eps=e-g@p["Z"].T-p["b"]; g2=(g*g).sum(-1,keepdims=True); rho=(g*G).sum(-1,keepdims=True)/g2; am=np.sqrt(np.clip((G*G).sum(-1,keepdims=True)-rho**2*g2,0,None))
            y=y+G@p["Z"].T+rho*eps+am*(rng.standard_normal(d.shape)@p["Lc"].T)
        d=y
    return d
def score(net,cod,xtr,xva,draws=2,seed=0,laws=("K0","v1","S","Fm","F","Rd","iso","TA")):
    Htr,Hva=net.clean(xtr),net.clean(xva); dT=walk(net,cod,Hva,"T"); K=net.kl(Hva[-1],Hva[-1]+dT); E=float((dT**2).sum()); out={"KL":K,"t":E/float((Hva[-1]**2).sum())}
    rng=np.random.default_rng(seed); r2=None
    for law in laws:
        if law=="TA": dA=walk(net,cod,Htr,"T"); out[law]=(net.kl(Htr[-1],Htr[-1]+dA)/K,float((dA**2).sum())/E); continue
        if law=="K0": d=walk(net,cod,Hva,"K0"); out[law]=(net.kl(Hva[-1],Hva[-1]+d)/K,float((d**2).sum())/E); continue
        if law=="v1": P=fit_static(net,cod,Htr)
        else: P=fit_probe(net,cod,Htr,"F" if law=="Fm" else law,rng)
        if law=="F": r2=np.median([p["r2"] for p in P if p is not None]); out["R2(I|G)"]=r2
        if law=="Rd": out["R2(I|d)"]=np.median([p["r2"] for p in P if p is not None])
        if law=="S": out["R2(I|scalar)"]=np.median([p["r2"] for p in P if p is not None])
        ks,es=[],[]
        for j in range(1 if law=="Fm" else draws): d=walk(net,cod,Hva,"F" if law=="Fm" else law,P,rng,noise=law!="Fm"); ks.append(net.kl(Hva[-1],Hva[-1]+d)); es.append(float((d**2).sum()))
        out[law]=(np.mean(ks)/K,np.mean(es)/E)
    return out
def show(name,o,laws=("K0","v1","S","Fm","F","Rd","iso","TA")):
    print("%-26s KL %7.4f t %6.3f | R2 of I on G %5.2f, on d %5.2f, scalar %5.2f | pred/true KL: "%(name,o["KL"],o["t"],o.get("R2(I|G)",np.nan),o.get("R2(I|d)",np.nan),o.get("R2(I|scalar)",np.nan))+"  ".join("%s %5.2f"%(l,o[l][0]) for l in laws if l in o))
    print("%-26s %s| pred/true final error energy: "%("",(" "*62))+"  ".join("%s %5.2f"%(l,o[l][1]) for l in laws if l in o))
if __name__=="__main__":
    net=Net(0); xtr,xva=net.data(1),net.data(2)
    print("toy: D %d, hidden %d, %d blocks, %d train and %d scored tokens, random weights, RMS norm, SiLU gate"%(D,NH,L,NT,NT))
    for p in (.25,.5,.75): show("deletion %.2f"%p,score(net,c_del(net,p),xtr,xva))
    for p in (.5,.75): show("deletion %.2f + refit"%p,score(net,c_del(net,p,refit=True,xtr=xtr),xtr,xva))
    for t in (.1,.2,.4): show("white weight noise %.2f"%t,score(net,c_rtn(net,t),xtr,xva))
```
