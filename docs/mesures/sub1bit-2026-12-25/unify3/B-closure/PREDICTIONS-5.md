# B-closure: sealed lines for the six writer classes, part B (the joint), before my CPU copy of the class test

Written at 23:46 after the 0.6B container run (all of cpu/*.npz read) and before any coded pass of the six classes
by me or (as far as the files show) by the class test: theory10/class holds no result. What I carry over from the
container, MLPs only: its MLP-only allocation has joint = .88 x its plain sum; its K0 with every clean error's scalar
projection on its own clean write removed (K0x) is 1.06 x the joint; the thinned network alone is .19 x the joint.
The energy closures failed on the container (PREDICTIONS-2), so these lines come from those three empirical rules,
not from a derivation. Bench of my copy: cpu_exp.py cls1, cls2 (26 MLPs, blocks 1..26, down_proj only, six classes
tuned to the sign code's clean error in MY clean metric, 8 validation windows of 512).

D1 (the factor across classes). J / PS: N 1.05 [.90, 1.25]; S, P, R .95 [.70, 1.25]; M .90 [.70, 1.15];
   RA .80 [.55, 1.10]. The largest over the smallest of the six at most 1.6. Odds .45 for all seven clauses.
D2 (the rule "remove the coherent scalar part, carry the rest by the original"). J / K0x in [.80, 1.20] for each of
   S, P, R, RA, M. Odds .45.
D3 (coherent loss matched is cheap). The thinned network with the class's own q_k has a KL under .25 J for each of
   S, P, R, RA, M. Odds .60.
D4 (ORDER). J / K0 is highest for N and lowest for one of RA, M. Odds .55.
The same four lines hold as predictions for the class test's own readouts where it reports them (J/PS, J/K0).
