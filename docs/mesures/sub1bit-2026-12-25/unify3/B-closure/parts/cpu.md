## 6. The CPU experiment (original Qwen3-0.6B-Base and coded weights already on disk)

Bench as duel/: group 0 (block 0's attention) original, position 0 restored after every group, KL on positions 1::4.
8 validation windows of 512 tokens, CPU, 2 threads, under the slots unify3/CPU-MODEL(-2). One pass 5.0 s. Options a
group: O original, N the .5 b/w container (theory10/chen/w/q_n0.5), G GPTQ 3 bits independent (theory10/chen/w/g3i0).
Anchor A: N in every group but group 0. KL(A) = 2.2816 nat (*measured*; 2.402 on the duel's 32 windows of 1,024).
Tables and truth are read on the SAME 8 windows: a test of form, not of transfer to new text. Code cpu_exp.py,
outputs cpu/*.npz, analyses analyze*.py.

### 6.1 The anchor's moments (analyze.py; *measured*)

Along depth the amplitude deficit a rises to .29 at group 17 and falls to .12 at the last groups; R = .29, pooled angular gap
T = .36 at the end (.52 as the mean over read positions). Class numbers of the container, medians over the coded groups of each type:

| | q (own coherent loss) | D (clean relative error) | kappa | Y | r2 (residual source) | e (raw error energy at the gap) | memory c |
|---|---|---|---|---|---|---|---|
| attention (low-rank product) | .36 | .38 | .61 | .45 | 1.02 | .80 | .26 |
| MLP (neurons deleted, coded) | .29 | .31 | .43 | .62 | .63 | .55 | .18 |

Both groups of the container are projection-like in the clean metric: q/D = .95 and .93. The attention loses MORE
response than the MLPs. The original's response to the gap: rho .16 (attention), .27 (MLP); chi +.01, -.06.

### 6.2 The size of every term of the exact angular step (analyze9.py; identity closed to 1e-9)

Shares of the new angular energy (1 - a')^2 |u'|^2, medians, attention | MLP:

| term | container anchor | GPTQ anchor |
|---|---|---|
| carried gap (1 - a)^2 \|u\|^2 | .84, .86 | .78, .89 |
| response (1 - kappa)^2 \|G\|^2 | .03, .09 | .14, .24 |
| restoring 2 (1 - a)(1 - kappa) <u, G> | +.02, -.10 | -.03, -.17 |
| residual source \|xi\|^2 | .05, .05 | .13, .04 |
| C2 = 2 <xi, (1 - a) u + (1 - kappa) G> (dropped by every closure here and by the laws' blind draw) | +.08, +.05 | +.01, .00 |
| coherent mismatch (a - q)^2 \|g\|^2 | .003, .002 | .015, .001 |
| C1 (mismatch against the gap already there) | .00, .00 | -.02, -.01 |
| radial correction | .00, .00 | .00, -.01 |

In the container the dropped cross term C2 is as large as the source it goes with (the residuals of successive groups
are aligned with the gap they meet); the closure that drops it ends at T = .20 for .36. The coherent mismatch is a
third of a per cent: in the assembled container a and q are matched (2.1, case i). Under GPTQ the step is response
against restoring with a small source, and C2 is negligible.
Amplitude step, absolute, medians from group 10 on (a' about .25): dilution and own loss (1 - omega) a + omega q
+.256; overlap of the gap with the clean write -.010; starvation of the original group +.007; projection of the
residual on the stream -.018. The three small terms are of one size and of mixed signs.

### 6.3 Which numbers belong to the group and which to the trajectory (analyze9.py)

The container's numbers read at its own gap (T .3 to .5) and at the GPTQ anchor's gap (T .05 to .15), 52 groups:
kappa .61, .43 against .68, .48 (rank .87, median difference .05); Y .45, .62 against .39, .60 (rank .91,
difference .03); r2 1.02, .63 against .96, .97 (rank .17). The original's rho is the same at the two gaps (.16, .27
against .16, .26); chi moves (-.06 against -.12 on MLPs). So kappa and Y can be tabulated once on any reference
stream; the residual's energy ratio and the memory cannot.

### 6.4 One-group moves at the existing model: what ranks them (analyze2.py; sealed B3, S2-a, b, c, e)

B_m = KL(A) - KL(A with group m restored to the original), 55 groups, paired over windows (median standard error
.008 nat). B_m > 0 on 54 groups of 55. Sum of the 55: 2.514 = 1.10 KL(A); of the 27 block restorations 2.495 = 1.09.

| predictor of B_m | passes for all 55 | Spearman | its 10 best hold | share of the best 10's benefit |
|---|---|---|---|---|
| real gradient at the anchor, first order | 2 (one backward pass) + 1 | +.919 | 9 of the true 10 | .97 |
| single KL s_m (the plain sum's number) | 27.5 | -.103 | 1 | .41 |
| single KL x its type's median multiplier (two constants, in sample) | 27.5 + the moves | +.580 | | .81 |
| stream target: change of the gap energy after the group | 3 | -.078 | 2 | .48 |
| angle target: change of the angular gap after the group | 3 | +.052 | 2 | .43 |
| scalar closure: that change x downstream net gains | 3 | -.134 | 1 | .48 |
| angular closure: the same in the angle | 3 | +.098 | 2 | .57 |
| direct measurement | 27.5 | 1 | 10 | 1 |

Within a type: gradient .96 (attention), .86 (MLP); single KL .65, .34. The gradient's level is high: its sum 3.81
for 2.51 measured, median B / first order .70 (the cost of the step, as in the second reader's split).
The plain sum fails ACROSS types: B_m / s_m has median 3.07 on attention groups (quartiles 2.2, 3.8) and .53 on MLPs
(.38, .94). Its first choice, the last MLP (single KL .155, the largest), buys .007 nat. No per-group number I read
(e, r2, kappa, depth, a) ranks B_m / s_m inside a type (|rank| under .3, but -.52 with a on attention).
By block the type effect averages out in part: median B_l / s_l 1.33, Spearman(B_l, s_l) .68, gradient .93; the
energy closure read on the duel's arrays .37, and its level is wrong by a factor ten (it said .11 s_l and a sum of
.20 KL(A); measured 1.33 and 1.09).

### 6.5 Allocations: where the factor on the plain sum stops being a constant (analyze8.py, analyze3.py, analyze9.py)

Container on a subset, original elsewhere; rival = 1.173 x the singles of the coded groups (the anchor's factor).

| subset | KL | KL / its singles | subset | KL | KL / its singles |
|---|---|---|---|---|---|
| attention groups only | 1.100 | 2.11 | MLPs only | 1.254 | .88 |
| blocks 0..13 | 1.225 | 1.42 | blocks 14..27 | 1.349 | 1.25 |
| blocks 0..8 | .844 | 1.30 | blocks 9..18, 19..27 | .540, .955 | 1.22, 1.12 |
| blocks 0..20 | 1.646 | 1.35 | blocks 21..27 | .698 | .96 |
| even blocks | 1.055 | 1.11 | odd blocks | 1.063 | 1.07 |

Disjoint parts add up to the whole: attention + MLPs 1.03 KL(A), halves 1.13, thirds 1.03, even + odd .93.
On the ten depth-structured subsets: one constant 10.4 % (Spearman .93); sum of the measured block marginals 12.6;
of the group marginals 12.2; first-order gradient marginals 62.8 (rank .90: a big allocation is many steps at once).
On all twelve: one constant 15.1 %; scalar closure with clean gains 23.6; with net gains read on the anchor 86.7;
two-moment closure 60.0 (Spearman .78, .64, .66, .33). The KL read from the final angular gap with one curve fitted
on the anchor errs by 30 % over 17 allocations, from the gap energy by 50 %.
Eight random mixes (N with probability .25 to .75, the rest original or GPTQ), two class constants read on the two
pure anchors (1.173 and 1.339): errors -12 to +16 %, mean 9; the sign follows the attention-to-MLP count of the
container's groups.
Sealed B4 and S2-d: KL(blocks 14..27 only) / KL(A) = .591. Stage 1 said at least .80, the closure .727 with a line
[.65, .81]: both FAIL. The plain sum's share is .556.

### 6.6 The first factor is an instability; the thinned network (zero and thin phases; original model alone)

| run, 0.6B, 8 windows | KL, nat | final a | final tan^2 |
|---|---|---|---|
| thinning of the MLP writers of blocks 1..27 by .36, K0 form (sources -q g, original carries) | 2.479 | .19 | 4.1 |
| its 27 singles, summed | .469 | | |
| superposition of the 27 final gaps read at the head | .922 | .23 | .33 |
| the same gaps with random signs by channel (incoherent) | .510 for a sum of .471 | | |
| the THINNED network, MLPs x .64 (source and response together) | .483 | .19 | .14 |
| thinning of every group by .36, K0 form | 8.193 (12.4 x its singles) | .29 | 54 |
| the thinned network, every group x .64 | .044 | .35 | .015 |
| container: K0 (its clean errors, original carries) | 7.044 = 3.09 KL(A) | .31 | 415 |
| container: K0 of its scalar coherent parts -q_k g_k alone | 6.841 | .27 | 28 |
| container: K0 with those parts REMOVED from each clean error | 2.417 = 1.06 KL(A) | -.10 | 7.0 |
| container: the thinned network with its q_k | .435 = .19 KL(A) | .27 | .08 |
| container: the thinned network with its kappa_k | 1.901 = .83 KL(A) | .39 | .29 |
| container: thinned network (q_k) plus the clean residuals as fixed sources | 3.248 = 1.42 KL(A) | .20 | 165 |
| container: the 55 singles, summed; with the scalar parts removed, summed | 1.946; 1.197 | | |
| container: superposition of the 55 singles' final gaps; of those with the scalar parts removed | 7.293; 3.620 | | |

Reading. (i) K0 / sum is 5.3 for a pure thinning where the superposition of the singles gives 2.0 (1.4 at .3 of the
amplitude: the first-order value) and incoherent gaps 1.08: the excess is the original's response to a gap it never
meets in the assembled model. Its term is in 2.1 (iii): the original group's answer on a stream that has lost a is
weighted by 1/(1 - a)^2. (ii) The same loss with the response thinned too costs five to two hundred times less.
(iii) The container's K0 is reproduced by its 55 scalars q_k alone (6.84 for 7.04). (iv) Removing those scalars from
the clean errors brings K0 to 1.06 of the joint: a zeroth order that needs no coded group on a displaced stream; it
is close in kind to law v1 (a scalar in place of its matrix, and the original's response left whole on what remains),
and it costs one pass of the original a candidate, like K0. (v) The thinned
network alone (conjecture C2 of the synthesis, never scored) is .19 of the joint with q and .83 with kappa: it is the
zeroth order of the COHERENT part only; the joint is mostly the incoherent residuals. (vi) "Incoherent" is by the scalar test only: the
residuals' singles add to 1.20 nat and their superposition reads 3.62, three times as much; what is left after the
scalar is removed is still aligned from group to group. So K0x = 1.06 (0.6B) and 1.01 (SmolLM2) of the joint is an
OBSERVATION on two containers, not a derived equality.

### 6.7 Amplitude matching (sealed B5): FAILS

Group m := sigma_m x original (sigma_m = the stream's kept amplitude, .69 to .88 over the last two thirds) against
group m := original, inside the anchor. The scaled group is better on 15 of the 36 groups of blocks 10..27 and worse
in total by .27 nat. By type: MLPs worse on 19 of 28, and by .10 nat at the last MLP (which writes a third of the
final stream); late attention groups better on 6 of 7, by .002 to .024 nat. A single group restored at full amplitude
in a thinned stream is not harmed by the mismatch. The matching of 2.1 is a statement about the whole network's
response (6.6), not a rule for choosing one group's option.

### 6.8 The singles' table from the original (analyze9.py)

s_(k,o) = sigma_k x [ q^2 + r (D - q^2) ], sigma_k the single KL of thinning writer k by q0 (a suffix pass of the
ORIGINAL), over q0^2. Container: r = 1.24, Spearman .89 with the true singles, median error 15 %. GPTQ 3 bits: r = .88,
.96, 13 %. With r = 1 (D alone): .88 and .96. The clean error energy over the stream's, without sigma_k: .39 and .69.
So a single KL is the original's sensitivity to that writer times the option's clean relative error, coherent or
not; the plain sum's table costs G/2 passes of the original once and K sweeps, not G K / 2.
