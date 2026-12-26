# The universal readout, frozen before any run on Pleias (p neurons, x products) or Llama (l)
Known (old models q, s, b; hlaw_old.log, readout_q.log): (a) in EUCLIDEAN final-state energy the readout is NOT universal: a moved residual given the energy and the shrink of the true joint costs .69 to .78 of it on Qwen3-0.6B. (b) in Fisher units it is: with Qp = Q - (V/2) lamF^2,
   KL = L(lamF) + h(Qp),  h(Q) = Q (1 + 5.0 Q / (3.439 + Q)),  the two numbers fitted on the 9 MOVED rows of the old models only,
gives the true assembly within 9 % (9 of 9) and the sign-flipped one within 12 % (9 of 9). L and V come from the original model alone.
Test on p, x, l with the SAME two numbers:
U1 true assembly ("real"; all, mlp, attn): within 12 % on at least 8 of 9 rows, none beyond 20 %. This is the question. REFUTED otherwise.
U2 sign flipped in place: within 15 % on at least 8 of 9. U3 moved: within 10 % on at least 8 of 9.
U4 rival "KL = c Q" with c the median of the moved rows of the old models (1.28... computed by the script): worse than the law on the mean absolute error over the real rows.
U5 Euclidean version: a moved residual with the target's energy and shrink gives .60 to .90 of the true KL for all and for mlp, on p and l.
Composition (what is left once the readout is known):
C1 Fisher costs of the true errors nearly add for all groups together: Q_joint / sum Q_i in .80 to 1.20 on p, x, l (old: .99, .84, .97); under 1 for MLP, over 1.3 for attention (old .76 .77 .81; 1.61 1.61 1.66). So kappa above 1 for the raw assembly is mostly the softmax.
C2 the sum of the singles' final-state error VECTORS (cross terms in) overshoots: Q(f + sum d_i) over Q_joint above 1.5 on p, x, l. It describes instead the sources carried by the original network ("src"): within 35 % of its Q.
