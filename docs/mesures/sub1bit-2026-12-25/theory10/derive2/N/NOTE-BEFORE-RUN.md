# Note written before the dose arm runs (main session, 2026-12-30, after the seal, before any real-model stage)

The reviewer's objection: in high dimension a random rotation shrinks projections by construction. Worked out on
the sealed dial, it goes further than stated, and it changes which lines I regard as informative. The lines
themselves are not edited.

Per position p, write v_p = J_E d (the response) and lambda_p the adjoint. The direct term is the sum of
<lambda_p, v_p>. Split lambda_p into its part along v_p and its part across. The real term uses only the part
along v_p: that is an identity. At 90 degrees the response is S v_p with S skew, so <v_p, S v_p> = 0 exactly: the
part along is removed by construction, and what is left is the part across read on one random direction, of size
about |lambda_p| |v_p| / sqrt(D) with D = 1,024.

Consequences, stated before the run:
- P9a (mean at 90 degrees at most half the real one) is close to a restatement of "the real mean is coherent
  beyond chance", which agent C already measured post hoc (.085 against a floor of .016). In width 1,024 I expect
  it to hold whenever that coherence exists. Holding P9a alone is NOT evidence for a new mechanism.
- P9b (size ratio at least .67) is the informative line on the angle: it says whether the per-token alignment of
  the real response with the adjoint is of the size chance gives (ratio near 1), with only the SIGN biased, or far
  above chance (ratio well under 1, outcome B).
- P9c (bands of the error's spectrum) separates direction from subspace.
- P9d and the KL level under the finite dial are the lines on degradation: does the model's KL move when only the
  angle of the response moves.
- The 90-degree rotation is therefore best read as the CHANCE REFERENCE at matched norms, not as a treatment.
