# E1, the referee's control table on the ten known container arms. Lines frozen before any number

Main session, 2026-12-28. 0 dollar, Mac GPU under the shared lock, after mask/ ends. Test split never read. Not
blind: the ten joints are known. Design and kill lines are the referee agent's, copied from
unify2/CRIT/NOTE.md, "Attack 5", experiment E1; the main session adds its odds and nothing else.

## What is run, on the ten container arms (.5 to 1.0 b/w, Qwen3-0.6B and SmolLM2-360M)
Columns: F; v1 (already run by mask/ as V1: reuse it); F with its map Q' restricted to a scalar, to a diagonal,
to rank 8 and to rank 64 (truncation of the fitted map, no new pass); F with Q' fitted OFF the law's trajectory:
at an isotropic displacement of the law's norm, token by token, and at the displacement of ANOTHER arm (the .5
b/w map used at .9 b/w and back); the plain sum times a constant fitted on the OTHER model; the assembled model on
the 32 train windows. Per-window predictions kept, paired bootstrap over windows and over arms. Every line of the
table reports KL, top-1 agreement and cross-entropy; the kill lines are on the KL.

## Kill lines (referee's words, main session's odds that each FIRES)
- (a) Q' off the trajectory is worse than 15 % on half the arms: then the claim holds only as a description of
  the assembled trajectory, and the probe-free claim is dead for containers. Odds .35.
- (b) v1 is within 5 points of F on eight arms of ten: then the displaced probe is redundant under 1 bit and the
  tautology objection is void there, in favour of a smaller law. Odds .60.
- (c) the constant is within 2 points of F in the paired bootstrap: then no law is needed under 1 bit on these
  families. Odds .50.
- (d) rank 8 is as good as the full rank (within 2 points of mean absolute error): then the law has a few numbers
  a group and can be called one. Odds .35.
Every outcome moves the claim. Nothing is rescued after the table is read.
