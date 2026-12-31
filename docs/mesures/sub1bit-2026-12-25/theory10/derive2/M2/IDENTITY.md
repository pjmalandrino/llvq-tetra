# The exact identity behind "R minus half the own Gauss-Newton term" (2026-12-31)

CPU only, 4 threads, nice 10, no GPU lock. WikiText-2 train, price windows 0 to 3, assembled HAND seed 0, all 84 groups.
Labels: *measured* = read on those windows (`ident_0_4.npz`); *computed* = arithmetic on it; IDENTITY = true by algebra.
z: logits of HAND, q = softmax z. z': logits with one group put back, q' = softmax z'. delta = z - z'. p: the original.

## Verdict
1. The identity closes to 6e-15 on 84 groups x 4 windows. My correction is its second-order form.
2. At blocks 0 to 3 the **linearisation of the logits** fails. The quadratic form of the KL does not.
3. **Correction to my earlier report.** "R - GN/2" is not free. As I computed it, it costs more than the true fall. A probe version costs a few backward passes and is tested below.
4. At blocks 0 to 3 every curvature-corrected price ranks worse than R alone. The fix there is the true fall of those 12 groups.

## 1. The identity
fall = KL(p||q) - KL(p||q') = (q - p)' delta - KL(q||q'). IDENTITY.
- Closure (*measured*, float64 sums on float32 logits): max 5.7e-15, median 2.2e-16. The median fall is 9.4e-3.
- Gates: falls equal `falls.npz` within 7e-6. R equals `R.npz` within .0001 relative rms. (q - p)' delta_lin equals R within .0014. delta_lin is a central difference, step .05.

## 2. Where R and the fall part
fall = R + (a) - KL(q||q'), and KL(q||q') = GN/2 + (c1) + (c2). So **fall - (R - GN/2) = (a) - (c1) - (c2)**. IDENTITY.
- (a) = (q - p)'(delta - delta_lin): linearisation, first-order term.
- (c1) = KL(q||q') - Var_q(delta)/2: quadratic form of the KL, on the exact move.
- (c2) = Var_q(delta)/2 - Var_q(delta_lin)/2: linearisation again, inside the quadratic form.

Sums over groups (*measured*, 4 windows):

| blocks | fall | R | (a) | KL(q,q') | GN/2 | (c1) | (c2) | R - GN/2 | miss |
|---|---|---|---|---|---|---|---|---|---|
| 0 | .052 | .159 | +.033 | .141 | .288 | +.006 | **-.154** | -.129 | +.181 |
| 1 | .010 | .039 | **+.024** | .053 | .058 | +.002 | -.007 | -.019 | +.029 |
| 2 | .030 | .078 | **+.020** | .069 | .069 | +.004 | -.004 | +.009 | +.021 |
| 3 | .025 | .068 | +.006 | .048 | .048 | -.001 | +.001 | +.019 | +.006 |
| 0-3, q+k | .029 | .060 | +.008 | .038 | .050 | +.001 | -.013 | +.010 | +.020 |
| 0-3, v+o | .040 | .141 | +.031 | .132 | .254 | +.005 | **-.127** | -.112 | +.152 |
| 0-3, MLP | .047 | .143 | +.045 | .140 | .160 | +.005 | -.024 | -.017 | +.064 |
| 4-27, q+k | .037 | .107 | .000 | .070 | .073 | -.001 | -.001 | +.035 | +.002 |
| 4-27, v+o | .213 | .454 | +.014 | .255 | .259 | +.005 | -.009 | +.194 | +.019 |
| 4-27, MLP | .550 | 1.081 | +.041 | .572 | .565 | +.011 | -.004 | +.517 | +.034 |

- Blocks 0 to 3: the miss is .236. The linearisation carries +.083 through (a) and +.164 through (c2). The KL's quadratic form carries -.012, 5 % of it in size.
- **Block 0** fails through (c2). The linear logit move is far too large: for v+o, GN/2 is .197 where the exact KL is .076. This one group makes .129 of the .236.
- **Blocks 1 and 2** fail through (a). The logits bend in the direction q - p.
- **Block 3** is nearly good: miss .006.
- Direct check: with the exact delta in both terms and the quadratic KL, the sum is .128 for a fall of .117, and the rank over the 12 groups is .97.
- On blocks 0 to 3 the fall is what is left of two terms: .427 minus .311. A small error on either one is large on the fall.
- (a) is not stable: .252 on window 0, then .040, -.019, .061. (c1) stays between .003 and .027 on all four.
- From block 4 on, all pieces are small: rms a group .0014, .0006, .0013.

## 3. Which price for an allocation
What each price costs, a window:

| price | passes | note |
|---|---|---|
| true fall | 84 partial forwards, about 42 full | exact |
| (q - p)' delta - KL(q,q') | the same | nothing is saved: delta needs the restored forward |
| R - GN/2, tangent of each group | at least one tangent pass a group; two forwards by differences | **dearer than the fall. Never worth it as a price** |
| R - GN/2, by probes | 1 backward a probe, all groups at once | below |
| R | 1 backward | R/2 gives the same allocation as R |

**Probes.** Draw y_t from q_t and a random sign e_t at each position. Send back sum_t e_t (onehot(y_t) - q_t) / sqrt(N). For each group, the square of <gradient, own error> has mean GN_kk (IDENTITY, unbiased).
One backward serves the 84 groups. *Measured* on this CPU: 8.5 s a probe, against about 245 s for the 84 falls of a window.
Error against the exact GN/2 on 4 windows: .58, .42, .29, .23, .19 relative rms for 1, 2, 4, 8, 16 probes a window.

Rank with the true fall (*measured*; probes: 16 a window):

| price | blocks 4-27: all; q+k, v+o, MLP | relative rms | blocks 0-3, 12 groups | all 84: all; in kind |
|---|---|---|---|---|
| R | .94; .88, .88, .77 | .97 (R/2: .22) | **.90** | **.93**; .90, .89, .71 |
| R - GN/2, exact | **.99; 1.00, .98, .96** | **.10** | .02 | .87; .91, .76, .92 |
| R - GN/2, probes | .98; .98, .99, .84 | .17 | .10 | .87; .96, .77, .83 |
| R - S1 | .95; .94, .95, .86 | .37 | -.31 | .81; .95, .75, .84 |

- So "R - GN/2" by probes is the best price without a restored forward **from block 4 on**, and only there.
- At blocks 0 to 3 it is wrong in rank. v+o of block 0 is the 2nd dearest of 28 by the fall, 1st by R, and **last** by R - GN/2. The MLP of block 0 is 16th by the fall, 10th by R, last by R - GN/2.
- Ratios there are useless too: price over fall runs from -6.0 to +.9. From block 4 on it is .95 [.82, 1.06] for the exact term, .93 [.70, 1.14] for the probes (10th to 90th percentile of the positive falls above a tenth of the median).
- R over fall is 1.82 [1.46, 2.85] from block 4 on. A constant factor does not move a knapsack; this spread does.
- **Recommended.** True fall on blocks 0 to 3 (12 groups, about 11 full forwards a window) and R - GN/2 by probes elsewhere. *Computed* on these windows: rank .98, in kind .99, .98, .86, relative rms .16. Post hoc: the cut at block 4 was read on the same data.
- Over all 84 groups, the gain in kind over R is not separated from zero for the probes: [-.07, .23], [-.55, .21], [-.11, .41].
- A knapsack may not feel it. The 28 dearest groups by R already hold 96.9 % of the best possible sum of falls, against 97.3 % with the probes.
- All these prices describe a full restoration at HAND. None is the marginal value of a bit, and none covers 65 groups moving at once.

## 4. The two figures, 15 % and 33 %
- Confirmed, two objects. 15 % (1.154): the saved Lost Response against the model really assembled from the isolated cells. 33 % (1.326): Lost Response run on HAND's codes, against HAND. Both on 8 windows. With the same 16-window maps on windows 0 to 3 they read 1.165 and 1.293.
- Lost Response is closer on the isolated codes because HAND's last matrices were solved to cancel the error really present in the damaged stream, and an operator fitted on the clean stream does not see most of that cancellation (real KL -14 %, predicted -5 %). This is the reading that fits; the repair was not isolated from the other code differences.

## What I could not check
- One recipe, one seed, 4 windows. The 12 groups of blocks 0 to 3 make 4 a kind: ranks in kind there mean nothing.
- Whether block 0 fails from the group's size or from its place in the stream.
- The probes on a GPU, and on the 16 price windows. More windows cut their noise as more probes do.
- Any allocation solved with these prices.

Files: `ident.py` / `ident.txt` / `ident_0_4.npz`, `ident_read.py` / `ident_read.txt`, `ident2.py` / `ident2.txt`.
