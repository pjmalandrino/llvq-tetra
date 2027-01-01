# derive: verdict in ten lines
1. The law has a natural form: mean plus two-point function of the block's error field K(x,x'). Memory is its off-diagonal, energy its diagonal, Q, b, Q' its mean. The Gaussian step between them is an assumption.
2. DERIVED: to first order K is the block's tangent kernel weighted by the coder's covariance.
3. DERIVED: for a normalised linear map c = 1/sqrt(1+t) with no coder in it, r2 = (1+k t)/(1+t) with the coder in k. Checked on 27 MLPs: GPTQ against rounding, c equal within .009, energy 1.40 times.
4. What forgets: the norm turns an added redraw into a replacement. The gated product supplies a second factor: c = 1/(1+t). On the trained 0.6B under isotropic displacement the exponent is 1.06 to 1.12, as in the toy.
5. Real inherited errors forget 2 to 6 times faster than that in exponent. This comes from their direction. NOT derived.
6. Attention: memory is linear in the pattern and blind to its unbiased fluctuation, energy is quadratic. Derived and seen in a toy, NOT checked on the model.
7. The located failure is mostly the FORM 1 + nu a: the probe already read 1.33 where the formula gives 1.02 and the truth is 1.47. Read the energy, do not fit it.
8. My replacement (one bounded constant kappa) is REFUTED across scales. The energy has no one-constant form that I can offer.
9. Independent pair: (c, energy of eta). c is coder-free on MLPs for noise-like coders; with 1-bit containers the relative advantage of c over r vanishes; attention is untested with a truly different coder.
10. Score: 12 lines held (P8a on the 7 cells that exist, Q1 easy), 8 refuted, 2 mixed (P2, P11), 6 open. The refuted ones are mostly my energy claims.

# What I could not do
- Check box 3 on the real model: no pattern statistic on disk. The frozen-pattern and passive/active results had not landed; F1 to F3 and A1 to A3 are hashed and open.
- Derive the direction effect (line 5), the size dependence of t, or the energy at large displacement.
- Score the overlap part of Q2: no cN file for twin G yet.
- P8a was asked on 9 cells, 7 exist.
- The predictions are not blind to the published medians of synth and synth2; PREDICTIONS.md lists what I had seen. P8, P9, P10 lean on the known ranking by the pre-norm overlap. Section 7 of DERIVE.md (exponents in t) is post hoc.
- One model, one seed; toys use Gaussian weights and no rotary embedding. No GPU, no model load, test split not touched.
Files: DERIVE.md, PREDICTIONS.md, -2, -3, PREDICTIONS.sha256, clock.txt, CHECK.md, FORM.md, TOY/.
