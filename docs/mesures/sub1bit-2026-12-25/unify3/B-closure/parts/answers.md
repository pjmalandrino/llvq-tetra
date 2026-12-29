## 7. The coordinator's three questions (22:25) and the class test

(a) Does the closure PREDICT the two factors (1.135 above the sum under 1 bit, .623 below it on the 4B), with their
sign, from per-group numbers and no assembled model? No. What it gives instead:
 - the factor is a product, joint/sum = (K0/sum) x (joint/K0): 2.86 to 3.78 times .33 to .37 on eight containers,
   .91 to .94 times .65 to .69 on the 4B (disk/d3_factor.txt; another lead found the same split);
 - the first factor is not a first-order coherence. The first-order value has a closed form (the superposition of
   the transported unit writes; for the static stream the Gram-variance of 1.4) and it reads 1.4 to 2.0 where K0/sum
   reads 5.3 for a pure thinning and 3.4 for the container. The rest is the K0 recursion's instability (2.1 iii,
   6.6): it answers a thinned stream with a full response;
 - so the two "factors of 3" are one mismatch, made by K0 and undone by the coded groups' thinner response. Neither
   is a stable quantity to tabulate. The stable one is joint/sum itself, and what moves it is in (b);
 - the SIGN: above 1 when the damage is coherent and the response is thinned with it (the incoherent residuals then
   meet a stream on which C2 > 0, 6.2); below 1 on the 4B, where K0/sum is .92: no coherent blow-up, and the coded
   response's deficit acts alone. I can state this; I cannot compute either number from a table. On the 4B the
   per-group class numbers are not on disk.
(b) Where does the factor stop being constant across a candidate set? Measured on the 0.6B (6.5): with the TYPE mix
of the lossy groups, .88 (MLPs only) to 2.11 (attention only), 1.17 for all; with depth much less, .96 to 1.42 over
eight subsets, and one constant then holds to 10 %. At the margin of one group the type effect is larger: an
attention group weighs 3.07 times its single KL in context, an MLP .53. Across CLASSES of damage at equal clean error on the same MLP writers it moves most: 1.35 to 5.20 on my CPU copy of
the class test (6.10), ordered among the lossy classes by the lost response read on the original alone. A candidate
set that trades attention
against MLP groups, or one class against another, is where the plain sum cannot rank (Spearman -.10 over the 55 one-group moves) and the gradient
at the existing model can (.92). The condition from theorem E2, |dg_m| x_m > |dS_m| with opposite signs, is the right
form and the wrong currency: in gap energy it does not rank (6.4).
(c) Which second number a group? Not one that I can tabulate. Read on the anchor: kappa and Y are properties of the
group (6.3) and do not close the step; the pieces that are as large as the source, the residual's energy on the
displaced stream (r2 .63 on MLPs) and its overlap with the gap it meets (C2, equal to the source), belong to the
trajectory. That is why a law with the right share from the mask (MA) can miss the KL by 27 %. What a group does
carry: (i) its own coherent scalar q; removing the coherent part of each clean error before the original carries
the rest brings K0 from 3.09 and 2.84 to 1.06 and 1.01 of the joint on the two containers, and does NOT work on the
six writer classes (J/K0x .84 to 4.30, 6.10); (ii) its lost response kappa, read on the original alone, which
ORDERS the joint of the five lossy classes at equal clean error (post hoc, one model, my copy) and does not give
its level.

The class test (theory10/class, read-only). Sealed before any of its numbers: PREDICTIONS-3.md (e451f855, 22:53)
for its readouts K0/PS and SUP/PS by class, with the claim that at equal clean error the first factor depends on
the class through its coherent share q^2/D alone (q/D = 1.00 for pruning, SVD cut, deletion and by construction for
the activation-aware cut, .81 for the sign code, 0 for noise, on my windows); PREDICTIONS-5.md (0744f889, 23:44) for
J/PS, J/K0x and the thinned network. Its design changed after my seal of part A (block 27 left original: 26 MLPs,
as its lines say; I had read that). To be scored by the main session on its table.
