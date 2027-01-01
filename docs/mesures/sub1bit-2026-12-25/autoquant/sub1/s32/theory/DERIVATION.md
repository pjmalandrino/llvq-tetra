# Why Lost Response works (2027-01-01)

Tags: [P] proved here, [A] assumption, [M] measured (file named), [C] computed from stored arrays. Brackets are not given: 1 or 2 windows.

## 1. Setting
Group k answers F_k(h) in the original, Q_k(h) when coded. E_k(h) = Q_k(h) - F_k(h) is its error AS A FUNCTION of the input.
Clean input h*, real input h = h* + d. e = E(h*), DF = F(h) - F(h*), DE = E(h) - E(h*). Group index dropped.
- Real network: d' = d + DF + E(h) = d + DF + e + DE.
- Fixed sources: d' = d + DF + e.
They differ by DE only. Write a = <DE, DF> / |DF|^2, the response gain (a < 0: the block answers less than the original).

## 2. The exact local balance
At the same d, [P] (expand the squares):

  |DF + e|^2 - |DF + E(h)|^2 = **-2 a |DF|^2** + ( |e|^2 - |E(h)|^2 )                                   (1)

and the product with d adds -2 <d, DE>.
- The first term is ODD in E: replace E by -E and it changes sign.
- The second is EVEN in E. It is zero when damage leaves the size of the error unchanged.
So the saving of the real network over fixed sources is carried by the sign of a, not by the size of the error.

## 3. Why a is negative for a structural coder
Write F = C + M, C the kept part, M the removed part, and Q = C + rho (rho: re-fit and rounding). Then E = -M + rho.

  a |DF|^2 = -|DM|^2 - <DC, DM> + <Drho, DF>                                                         (2) [P]

- **Removal forces the sign** as long as DC and DM are not strongly opposed: a = -(share of the original's answer that was removed).
- **A dead part cannot be corrupted** [P]. With M* = M(h*), fixed sources leave M(h) - 2M* from the removed part, the real network leaves -M*.
  By Cauchy-Schwarz, if |M(h)| <= |M*| then <-M*, DM> = |M*|^2 - <M*, M(h)> >= 0 and |M(h) - 2M*| >= 2|M*| - |M(h)| >= |M*|. For any damage.
  In words: fixed sources subtract what the removed part WOULD have said on the clean text, while the original block, reading the damaged
  stream, no longer says it. The subtraction misses its target and becomes a new error.
- **An error unrelated to F gives a = 0** [A: DE uncorrelated with DF]. Independent rounding noise is the model case. Then (1) predicts no saving.

## 4. Interaction of structure and reconstruction
At the same d, the four response energies combine exactly to [P]

  J_local = |DC|^2 - |DC + Drho|^2 - |DC + DM|^2 + |DC + DM + Drho|^2 = 2 <Drho, DM>                     (3)

The re-fit makes kept units imitate removed ones, so Drho points along DM. Useful when M is absent, counted twice when M is still there.
This gives the sign J > 0 and why reconstruction alone (RECON) is worse than fixed sources.

## 5. From one block to the KL
Let the response be (1 + a) DF. The damage is multiplied, block after block, by 1 + (1 + a) lambda_k, so [A: one direction dominates, small a]

  ln L(fixed) / L(live) = -a Lambda,   Lambda = d ln L / d a at a = 0                                 (4)

Lambda is not derived. It is the original network's own amplification rate, read on `T/dose.npz`: 3.5 to 8.8 under full dose, about 2 at full dose [C, `gain_law.out`].
Why the original amplifies at all: 2<d, DF> + |DF|^2 > 0. A response of size x|d| and cosine c shrinks the damage only if x < -2c, and it is
best scaled by s* = -c / x. At dose .03, s* = .44, .45, -.02, -.05 by quarter of depth, x about .3 to .5 [C, `check_stored.out`]. In the
second half the full response can only hurt. In the first half a response cut to 45 % is the best one. That is what a coded block does.

At the output the exact identity splits the same gain: L(fixed) - L(live) = (q_fs - p)' (z_fs - z_live) - D(q_fs || q_live). It adds no mechanism.

## 6. Checks
| claim | result | source |
|---|---|---|
| (1) coder, first term over the whole FS minus live growth, per group | .66 (attention), .71 (MLP) raw; .98, 1.05 token-normalised | `read_removal.out` [M] |
| (1) noise of equal clean energy: first term | .00 (from -.003 to +.007 of \|d\|^2; the coder: .10 to .26) | same |
| <-M*, DM> > 0 | 54 groups of 54 | same |
| (3) <Drho, DM> > 0 | 54 of 54; cosine .22 MLP, .12 attention | `check_stored.out` [C] |
| sign flip of E | fixed / live 2.77, 2.16 at +.5, +.25; .53, .30 at -.25, -.5 | `mirror.out` [M] |
| same with pure removal, no re-fit | 3.08, 2.13; .58, .41 | same |
| (4) with T's rate at dose .3, no number fitted on the mirror, POST HOC | 2.85, 1.78, .51, .31 for the coder; 2.50, 1.65, .53, .31 for pure removal | `gain_law.out` [C] |

## 7. The three candidate mechanisms of the brief
- **"Lower rank cannot transport the error outside its subspace."** True but second. The term it speaks of, 2<d, DF - DQ>, is +.04 of |d|^2 for
  attention, about 0 for MLPs raw, and NEGATIVE (-.07) for MLPs token-normalised. The saving comes from the clean error against the response.
- **"Errors of successive blocks are anti-correlated."** No. The clean errors add up: coherence 1.10 (1 = independent) [C, `U/shape.npz`].
- **"The kept structure aligns with what the head reads."** Not needed for the sign, not tested for the size.

## 8. Where it breaks
1. **The size is not derived.** Lambda is measured. (4) is a first-order law in a, and the rate changes with the dose by a factor 4.
2. **An energy recursion without coherence misses the amplification of the coder's errors**: 1.73 predicted, 2.42 measured (P4b). It works for isotropic
   errors (1.52 against 1.74). New errors line up with transported old ones; I have no derivation of that.
3. **Energy is not KL.** REAL has more response energy than CUT (.68 against .63) and a lower loss. REFIT has .70 and a much higher one.
4. **Near the ceiling the law is blind.** Pure removal at full dose: 8.46 live, 8.66 fixed.
5. **The sign of a is forced only if (2) has no large cancellation**, and |M(h)| <= |M*| fails for attention along the fixed-source road (1.35).
6. Everything above section 5 is at ONE group and the SAME damage. The two networks do not carry the same damage.
7. The check of (4) uses the rate at dose .3 and the pooled gain, both chosen after the fact. With the mean gain over groups: 4.33, 2.16, .39, .16
   for the coder, so up to 56 % off over the two coders. And oddness in t at small t holds for any smooth error: only the sign is a result.

## Addendum, 02:04: orientation and response (REPORT-3.md)
Fixed(+e) against fixed(-e) is a second effect, distinct from the response: the even part S of the answers points against F* (54 of 54 groups), as the removal error does.
It sets the level of the fixed network. The gap fixed minus live, at a given sign, is still the response term alone. Crossed networks separate the two.
