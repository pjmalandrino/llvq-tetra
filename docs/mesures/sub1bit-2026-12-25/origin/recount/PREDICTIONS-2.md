# Addendum, POST HOC (sealed after `an_q.out` was read, before `rc2.py` and `rc0.py` produced anything, and before any SmolLM2 array was read)

What I saw on the 0.6B: on the TRAINED stream the Gaussian and shuffled MLPs lose .16 (real gap) and .21 (iso gap) at
p = .5 under the response rule, the trained one .19 and .27. My sealed cells for gauss and shuffle (.37, bracket .28 to
.45) are KILLED from below: the direction I reasoned was right and the size was wrong by a factor two.
Hypothesis to test: his .47 is a property of his Gaussian INPUTS, not of Gaussian weights. `rc2.py`: the same four
weight variants (same matrices), the trained norm layer, an isotropic Gaussian input and an isotropic gap of the
block's real relative energy. Same rules, same split (8 fake windows to select, 8 to measure), same primary statistic.

Predictions, p = .5, response rule out of sample, median over the MLPs of blocks 1 to L-1, both models:
- gauss on Gaussian inputs: .46, bracket [.43, .49] (his .47 comes back). shuffle: .46 [.42, .49].
- trained weights on Gaussian inputs: .36 [.27, .44]. repair: .38 [.28, .45].
Lines:
- A1: his claim in his own input setting (trained below .30 and each baseline above .40): odds .10.
- A2: the Gaussian weights' lost share moves from about .2 on the trained stream to above .43 on Gaussian inputs, each
  model: odds .9. If it holds, the .47 is the inputs' doing.
- A3: on Gaussian inputs the trained weights are MORE concentrated than Gaussian weights (trained below gauss by at
  least .05 in median): odds .8. This would be the part of his sentence that survives: something in the trained
  weights (row norms, spectrum) concentrates the response when the input is isotropic.
