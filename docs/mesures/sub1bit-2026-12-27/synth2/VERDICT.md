# VERDICT: is the memory of law v3 a fact about LLMs or about our 1-bit containers?
2026-12-27. Trained Qwen3-0.6B-Base (T), its twins at random initialisation (G) and with trained variances (R). One coder seed, one draw of each twin, 8 validation windows of 1,024.

**Answer: neither, as the question was put. The forgetting is not made by our containers: it is there with plain rounding and with GPTQ on the MLPs. But "one curve c = 1/(1 + lam a)" is REFUTED. The memory belongs to the layer and to the error that arrives, hardly to the coder. At random initialisation it reduces to a curve with no fitted number. The trained MLPs follow that curve for an isotropic error and forget more for the error they really inherit.** Shown on one trained model.

## For "a law of LLMs"
- The same incoming error gives the same memory whatever the coder. MLPs, six coders from 1 to 4 bits: spread of c .014 within a group, .25 across groups. With the best curve in a removed, what is left still correlates .94 to .98 between coders (post hoc).
- Swapping the shape of the coder's error (toward inverse H, identity, H) moves c by .028 rms and leaves the energy ratio at 1.32, .92, .70: memory follows the layer, energy follows the coder.
- The memory read on single groups predicts the memory in the assembly: medians within .05 on every trained arm.
- On four ordinary arms v3's mean error is 9.1 %, against 62.1 (sum of the singles), 19.6 (v1), 14.0 (no answer, no memory).
- The sum of the singles is 53 to 76 % too low, even at 4 bits. These arms were informative, not trivial.

## Against it
- lam is 1.09, 1.55, 1.09 at 2, 3, 4 bits, 2.97 and 3.76 on the 1-bit containers: a ratio of 3.4 for a refutation limit of 2. Over the three rates alone the ratio is 1.42 (inside 1.5), but the points scatter by .137 around one curve for a limit of .12.
- v3 misses its 10 % line at 4 bits (-13.0) and on the GPTQ hybrid (-11.2), where v1 (-2.4) and even no memory at all (+.2) do better. On the two 1-bit compressions v1 is better too.
- One architecture trained. Nothing here says that another family shares these numbers.

## For "a fact about our containers"
- Only this: under their OWN error streams the containers forget faster at equal a. Under a common stream the gap mostly closes (lam 2.0 to 2.1 against 1.5 to 1.7). The difference is in the error that arrives.

## For "test uninformative"
- True of four arms only: 2 bits on T (at the ceiling, no memory at all gives +3.2 %), 4 bits on G (the laws differ by 2 %), the 1-bit container on G (saturated), and twin R (trained variances), chaotic at every rate.

## What the random twins say
Compared with c = <g(h), g(h+d)> / |g(h)|^2, the curve with no fitted number (rms; post hoc split by kind of group):
| | MLP, inherited error | MLP, isotropic error | attention, inherited | attention, isotropic |
|---|---|---|---|---|
| G, random initialisation | .015 to .041 (rounding) | .021 to .028 (all groups) | .031 to .048 | same |
| R, trained variances, random entries | .026 | not read | .185 | not read |
| T, trained | .151 to .160 | .021 to .022 | .127 to .176 | .148 to .245 |
- MLPs: every network follows the curve, the trained one too when the incoming error is isotropic. Only the trained network under the error it really inherits forgets more. That excess needs the trained weights.
- Attention: the excess is already in R, so it comes from the size of the weights (sharp softmax), not from what was learned.
- The sum of the singles is too high on G (+5 to +207 %) and too low on T.

## Passive or active
- By the frozen rule: "not separated". But the sign found is the opposite of active on T, so I see no support for a learned repair by the residual. See NOTES.md section PA.

## The one experiment that would settle what remains
A second trained family (Pleias-350m or Danube, already on disk), rounding at 3 and 4 bits, with the 0.6B's displacement geometry matched by group. Freeze: spread of c between coders under .03 at a common displacement, and, on the MLPs, c on the lam-free curve within .04 for an isotropic error but under it by at least .08 for the inherited one. If both hold, "the layer and the incoming error set the memory, and trained MLPs forget their own inherited error faster" is a fact about more than one LLM. If not, it is a fact about this model.
