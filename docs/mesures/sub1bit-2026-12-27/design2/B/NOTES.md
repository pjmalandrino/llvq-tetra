# NOTES.md (B, design2, 2026-12-26)

## Verdict
1. No post-training design of another kind found here can change the order of magnitude. Under 20 needs Z0 to fall
   from 1.105 to about 0.56-0.65 at 1.0 b/w, i.e. 1.0 b/w behaving like 1.5 b/w; every candidate with a new mechanism
   has a ceiling under 0.05 nat once its own bits or cost are paid (ARITH.md).
2. Killed by measurements made tonight on CPU: block deletion to rebudget (net 0 to -0.03 nat; a middle block costs
   0.043 to 0.054 to delete inside the trained compressed model, about what its 1/28 of the budget is worth), and a
   token/n-gram lexical memory (bigram-determined positions carry 1.3 % of the excess, not the 20 % I expected).
3. What the loss is, measured on saved arrays: 10.6 % of positions carry 58 % of the excess, mostly multi-token words
   and names the teacher is sure of. It is lost knowledge. Storing it again needs trainable capacity and tokens.
4. So the design I put first is a long stage, as the literature pass found: Design A moves the kept lattice words
   themselves (PV-style, trust subset), starts from the repaired container (F5: the start sets the level), and draws
   training text where the loss is. It reads Tetra48 as is. Design B is the same stage on a scalar grid (Tetra-free).
5. Leaving Tetra buys a simpler loop and costs about +0.02 to +0.05 nat, a kernel path and the one unpublished element.
   The two designs sit inside each other's uncertainty; the decisive experiment runs both.
6. Cost: the decisive test is 4 arms of 1e7 tokens, about 11 h of Mac GPU or about 6 $ on L4 cards; the stage that
   could reach under 20 is 1e8 tokens, about 10 to 15 $ (estimate).

## Calibrated probabilities (mine)
- Design A's arm A0 beats the equal-token scales-only control G by more than 0.03 nat at 1e7 tokens: 0.55.
- Design A at 1e7 tokens beats the current recipe at equal block steps by more than a seed gap (0.03 nat): 0.55
  (it is the same comparison: A adds tokens of a different kind, not block steps).
- Under 20 on test: 0.07 with 1e7 tokens; 0.30 with 1e8 tokens on the equal-steps block stage; 0.03 for any post-training
  design without a long stage (mine or the first pass's).
- Design B within 0.03 of A0: 0.6.

## Why nothing changes the order of magnitude without training (in ARITH terms)
90 % of the loss is each group's own deletion (F11); the word is within 1 dB of its bound [20]; precision is on a
plateau [132]; whole neurons are the right unit on four families. The residual is knowledge lost on few positions,
which output corrections cannot touch [133, 135] and which a scales-only stage cannot store [57].

## Files
- BLIND.md (dated 18:13:29, before any other read), TRIED.md (ledger, 157 points, BLIND marked), PRIOR.md, ARITH.md,
  DESIGN.md, this file.
- calc/: bigram.py, bigram2.py, bigram3.py and logs (excess anatomy); skip.py / skip.log (original model, block skips);
  skipc.py / skipc.log (trained compressed model CR_b1.0_s0_g512, block skips); EXPECT-1/2/3.md with sha256 written
  before each run. Scores: E1 refuted (0.013 for 0.20), E2 held (0.160), E3 held, E4 refuted (0.35 for >= 0.5), E5 held,
  E6 held.

## Process notes
- CPU only, nice 10, 2 threads, one job at a time; no mps; nothing paid; nothing written outside design2/B.
- Disclosure: deep/autopsy/analyse_tokens.txt, an existing file I read for the validation table, also prints test-split
  summary lines, and listing the keys of tokens.npz printed test array shapes. No test-split number is used anywhere in
  my analysis or designs; every computation used the validation keys only.
- The analysis arrays are from the older products model (CM_s0_g2048); the neuron container gains in every frequency
  class [68], so the shares are taken as indicative, not exact, for the recipe.
