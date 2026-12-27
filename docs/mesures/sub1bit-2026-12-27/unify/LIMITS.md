# LIMITS
Sun Dec 27 02:12:32 CET 2026

## Where no predictor of this type can work
1. **From single damages alone.** Proved in the chantier (T6, points 143 and 162): two assemblies with equal single-group records have different joints. Any claim must say what is read beyond the singles.
2. **Saturation.** Above about half the ceiling (5 to 6 nat of 11.9 on the 0.6B) every accounting reads the ceiling. K0 is at +3.2 % at 2 bits and means nothing there.
3. **Small damage, for the opposite reason.** Under t of about .02 the memory is within a few per cent of 1 and all vector laws agree. What is left between the sum and the joint is the coherence offset, a property of one draw of the coder. No theory of memory predicts it; its mean is 1 and its size can be estimated.
4. **The first token.** Its key and value are single vectors read by about half the attention. An average over tokens cannot see them, and they do not self-average. The bench also restores position 0, so the law has not been tested where they are damaged.
5. **Sequential calibration.** The coder now depends on the assembly upstream, so "each group alone" is no longer independent of the others. The law can still be fed with the resulting weights, but then it describes a finished assembly rather than predicting one before it is made.
6. **Refits to the clean target.** They repay inherited error on purpose, so eta is correlated with d by construction and the blind draw is wrong in sign, not only in size.
7. **Size.** If t falls with width at equal bits, the memory term becomes negligible for large models at 3 and 4 bits. Published figures put the interaction at .22 to .44 of the source from 4B to 14B in the middle and late thirds (point 165, digitised, unchecked). No measurement here above 1.7B.
8. **Task quality.** Everything is KL on WikiText. Nothing links it to MMLU or GSM8K in this record.
9. **Beating the assembly.** The first correction needs a cross term that only the assembly, or something as costly, provides (GAPS.md). I see no route to a law of this type that is both more accurate and cheaper than 32 windows of the assembled model. "Predict" must therefore mean "explain which part of the damage comes from where".

## What a referee will say
"The decomposition is known, the coefficients are regressions, and the closure is a Gaussian draw. The method needs every coded group, a displaced pass of each, a D x D matrix a group and the original network, and it is then no better than running the quantized model on 32 windows. The evidence for ordinary quantizers is one 0.6B model, one seed, eight windows, with a form selected among about eighteen. The one new-looking fact, that the retained share hardly depends on the quantizer, holds on MLPs only and is expected at first order for noise-like errors. The weighted Hessian is interesting but was tested against an unusual baseline, and attention-aware Hessians exist." All of it is fair. The answer is not a better mean error. It is a fact that is not expected, tested by intervention: the token-shuffle result, if it repeats, and the weighted Hessian under sequential calibration, if it holds.

## What must not be claimed
- That v4 predicts quality, or that it is the best law.
- That V4.md's four errors are v4's (they come from v3's memory with the energy read).
- That memory is coder-independent in attention.
- That the excess forgetting is "learned". What my runs show is that it needs an error correlated with the token. Training may be what makes this possible; one model does not show it.
- That joint over sum tends to 1. It tends to 1 plus an offset.
- That sequential calibration confirms the law, if the only evidence is a lower joint.
- My own runs as a test: their frozen gate failed on one clause.
- Novelty of the unifying object. It is the Gauss-Newton form; what is ours is its use at a displaced state.
