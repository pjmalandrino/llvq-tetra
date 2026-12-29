# Sealed predictions, lead G-general, addendum 4: a zero-byte choice whose sign depends on the class (GEN-4)

Written after GEN-1's stage a was read (out/gen1.json: magnitude pruning of the 28 MLP writers has a clean static loss
q = .0719 and a joint KL of .4036; the same Frobenius error as white noise has q = .0001 and KL .3064; a pure shrink of the MLP
writers costs .1163 nat at .2 and .318 at .3, that is 2.9 to 3.5 nat per squared unit of mismatch between the attention and the
MLP writers; shrinking all 56 writers costs .0016). Before any pass of the arms below. Same model, text and rules as GEN-1.

The statement tested (theorem G3 of the note): only the DISPERSION of the groups' kept gains costs. A perturbation that loses
response in the MLP writers alone has put a mismatch q between the attention and the MLP paths; multiplying the 28 attention
writers by 1 - q removes it, at no byte. The same multiplication applied to a model whose MLP writers carry an unbiased noise
creates a mismatch instead. The plain sum of single-group damages gives the two cases the same answer (the rescale is a
damage in both).

Arms: MAG and NOISE of GEN-1, each with every `o_proj` multiplied by 1 - q, q = .0719 (and, for the curve, by 1 - 2q and 1 + q).
- E1. KL(MAG, attention x .9281) is LOWER than KL(MAG), by 1.5 to 8 % (point value 4 %: 3 x q^2 = .0155 nat).
  KILL: not lower.
- E2. KL(NOISE, attention x .9281) is HIGHER than KL(NOISE), by 2 to 10 %. KILL: not higher.
- E3. On MAG the three-point curve in the attention scale (1 + q, 1, 1 - q, 1 - 2q) has its minimum at 1 - q or 1 - 2q; on NOISE at 1.
My odds: E1 .65, E2 .75, E3 .55.
