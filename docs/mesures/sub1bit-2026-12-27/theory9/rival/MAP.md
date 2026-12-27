# MAP: their decomposition and the local law
Labels: DERIVED (steps here), TOY (toy.log), READ (their figure 4), KNOWN (synth2/tableJ.md).

## 1. Is K0 "drop the interaction term"? Half right
DERIVED. Put I = 0 in their eq. 11: d' = T = P + C = F(h+d) - F(h) + C. With g the update, F(h+d) - F(h) = d + G(d), so **d' = d + G(d) + f. That is K0.** As a vector statement about eq. 11 the belief is exact at equal grain. It is not their recursion, for four reasons.
| | their recursion (18) | K0 |
|---|---|---|
| dropped | all of D: energy of I AND the overlaps, 2<P,C> included | only I |
| kept | one global energy | the vector, so 2<P,C> is kept |
| where the original block is read | on the TRUE damaged state (assembled pass) | on K0's own state (no assembled pass) |
| grain | whole block | attention and MLP apart |
| output | relative energy of the state | KL |

- Energy of K0: R' = G R + Q + 2<P,C>/|F(h)|^2, with G read on K0's own stream. It meets (18) only if the overlaps vanish and the two streams give the same gains.
- Grain. Their C of a block contains the coded MLP's answer to the coded attention's error in the SAME block. K0 by group drops it. rival.drop_I is K0 at their grain; bench K0 is not. KNOWN K0 numbers are by group.
- Transport. Both carry the inherited error by the ORIGINAL block. Lemma 1 of 2607.14630 carries by the quantized one; then nothing is dropped.

## 2. Where the local terms sit
v3: d' = d + (1 - Q')G + f + (c - 1)eps + sqrt(1 + nu a - c^2)|eps| z. Subtract P + C = d + G + f:
        **I(law v3) = - Q'G + (c - 1) eps + sqrt(1 + nu a - c^2) |eps| z.**
| term | theirs |
|---|---|
| d + G | P |
| f = -Qg + b\|h\| + eps | C |
| -Q'G, lost answer | in I, dropped |
| (c - 1) eps, forgetting | in I, dropped |
| redraw z | in I, dropped |

The three local terms ARE a model of I, and nothing else. v3 reduces to (11) with I = 0 when **Q' = 0, lam = 0, nu = 0**: then c = 1 and the root is sqrt(1 + 0 - 1) = 0. Checked in the code (v3.py, step3 and mem). lam = 0 alone is not enough: with nu a > 0 the redraw stays.

## 3. The algebra
Let e = |C+I|^2/|C|^2 and c = <C, C+I>/|C|^2. DERIVED: |I|^2 = |(C+I) - C|^2 = |C+I|^2 + |C|^2 - 2<C, C+I>, so **|I|^2/|C|^2 = 1 + e - 2c. Correct**, for any grain and any sum over tokens, provided the same sums are used in all three. TOY: holds to 1e-9 on 18 cells.
Two cautions. (i) This c is that of the WHOLE source C. The local c is that of eps, the part left after Q and b, by group. They are equal only if Q = Q' = b = 0. (ii) From energies alone c is only bounded: with x = |I|/|C|, sqrt(e) lies in [1 - x, 1 + x] and c is at least 1 - x (x under 1).
READ. If e = 1, their shares give c = 1 - (I/C)/2: 0.6B .87, .60, .67 by thirds; 1.7B .88, .58, .68; 4B .95, .78, .89; 8B .96, .81, .83; 14B .97, .86, .83. These are ratios of mean shares, global, first token included, whole blocks. e = 1 is an assumption.
So the earlier remark that I is "barely visible against C from 4B up" is wrong: it is .22 to .44 of C in the middle and late thirds. Weaker than on small models, not absent.

## 4. Why their fit says nothing against replacement
DERIVED. D = [ |C+I|^2 - |C|^2 + 2<P, C+I> ] / |F|^2. Take a law error with Q = Q' = b = 0: C = eps, C + I = c eps + sqrt(r2 - c^2)|eps| z, z centred and independent of P and eps. In mean
        **D |F|^2 = (r2 - 1)|eps|^2 + 2c <P, eps>.**
If r2 = 1 and P is orthogonal to eps, D = 0 FOR ANY c. Their energy balance is then exact whether the error is kept (c = 1) or wholly replaced (c = 0).
TOY, three coders with the same C (last amplitude .6): kept, I/C 0, Rhat/R .984; replaced, c 0, I/C 2.00, Rhat/R 1.005. An interaction twice as large as the source, and their recursion closes to half a per cent.
**The memory is hidden in G.** G is read on the true stream, whose direction already carries the replacement. Feed the same recursion one block at a time and the replaced toy is 10 to 11 % too high in energy and 11 to 14 % in KL; the kept toy stays within 3 %. This is a toy, not evidence about Qwen3.

## 5. The inclusion statement
A fair sentence: **"Their exact decomposition (11) contains our law: we model the term I that they set aside. With I = 0 (Q' = 0, lam = 0, nu = 0) our law is their P + C, in vector form. Their scalar recursion (18) follows from ours, in mean energy and with the gains read on the damaged stream, when the lost answer is zero (Q' = 0), the energy of the block's error does not change (r2 = 1), and the inherited error carried by the block is uncorrelated with the block's own error; the memory c may then take any value."**
What must not be written: "their recursion is ours at lam = 0". It is neither necessary (any c works in energy) nor sufficient (the overlaps). Nor "we beat their prediction": they do not predict. What ours adds is of another kind: a closure for I read on blocks alone, hence a prediction without the assembled pass, and a direction, hence a KL. Whether this helps on real models is what DUEL.md tests.
KNOWN, and to be stated beside any claim: K0 by group is already the nearest law on the hybrid GPTQ arm (+.2 %), and it fails on 1-bit neurons and products (+213, +226 %), 4 bits (-33 %) and 3 bits (-19 %).
