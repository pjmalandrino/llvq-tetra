## 9. What does not hold

- A closure in a few numbers a group as a predictor of the joint KL or of a choice: scalar (R), with class
  constants, with net gains read on the anchor, or in two moments (a, T). Sections 5.3, 5.4, 6.4, 6.5.
- The pair (kappa, Y) as "the class input": it closes the energy only with the memory or with r2, and those belong to
  the trajectory (6.3).
- The gap's energy as the currency of a choice. Change of R after the group, of the angular gap, each times its
  downstream gains: rank -.26 to +.10 on two models. Theorem E2's local number is the right form and, in energy, an
  empty one.
- "Restoring one block of a sub-1-bit model buys a tenth of its single KL" (the energy closure read on the duel's
  arrays): it buys 1.33 times it on the 0.6B and .82 on SmolLM2 (medians).
- Amplitude matching as a rule for one group (B5). The matching of 2.1 is a property of gains of angular energy in a
  network whose stream and responses are thinned or not TOGETHER; a single full-amplitude group in a thinned stream
  helps.
- The thinned network as the zeroth order of the joint: .19 and .18 of it. It is the zeroth order of the coherent
  part, which is the small part once it is matched.
- K0 / sum as a quantity to tabulate, and a first-order closed form for it.
- The additivity of marginal benefits as a general fact (1.09 on one model, .63 on the other).
- The plain sum as a ranking of one-group moves across types under 1 bit (-.10, +.02), and my stage-1 account of
  why (a depth effect of +.15 a block): the slope is zero; the effect is the type.
- One sentence of my 23:45 checkpoint (corrected at 23:50): the final angular gap does fall when a block is
  restored (23 blocks of 28) and its measured change tracks the KL's (rank .72, .65).
- My numbers for the first factor by class and the claim that it depends on the class through its coherent share
  alone (PREDICTIONS-3, C2): refuted on my CPU copy (6.10). The rule K0x = joint: two containers only.
- "The class sets the sign of the factor": not derived here; I can only say which mechanisms exist (section 7 a).

## 10. What I could not check

- Transfer to new text: the gradient, the tables and the truth are read on the same 8 windows. The second reader's
  result (the slope keeps .69 of itself on new examples) says this is where a choice can still be lost.
- Moves between two lossy options of EQUAL bytes, which is the real decision: only restorations to the original (two
  models) and exchanges container -> GPTQ 3 bits (one model, 6.11) were run.
- Several groups at once: the gradient's sum is 45 to 80 % high on whole subsets; the pair term was not measured.
- Why an attention group weighs three times its single KL in context and an MLP half. For MLPs the raw error's
  energy on the displaced stream is .55 of its clean one, the same number as the median multiplier (.53), but group
  by group the two do not correlate (rank -.14). For attention I have no number.
- A third model, a model never opened, a model above 0.6B, any Tetra-coded model on CPU (the 4B's class numbers are
  not on disk).
- The 4B's second factor (.65 to .69) from per-group numbers.
- Per-token statistics beyond the angular gap: every moment here is pooled over tokens, position 0 out.
- Whether the class test's recipe gives the q/D I read (my clean Gram is unweighted in classq and weighted by
  1/|h|^2 in the copy; 8 validation windows where it uses 32 train windows).
- Top-1 agreement: every number here is a KL.
- The proofs are elementary and written in full; nobody else has read them.

## 11. Files (all under unify3/B-closure/)

PREDICTIONS.md to PREDICTIONS-6.md with .sha256 and .date. cpu_exp.py (the experiment, phases resumable),
run_cpu*.sh (launchers under the slots), log_*.txt. cpu/ (0.6B), cpu_s/ (SmolLM2): the small result arrays only. analyze.py to analyze10.py and closure.py (each prints what the note quotes). disk/
(scripts and their .txt outputs). parts/ (the sections of this note) and build.py (assembles them). Deleted at 00:37 and 00:44 on the coordinator's
request for disk space, all regenerable: the smokes' outputs, the untarred SmolLM2 container (it is in
theory10/e1/keep), the two gradient fields (grad.pt; their contractions grad_first_order.npz are kept) and the six
classes' error matrices (cls_L.pt; rebuilt by cpu_exp.py cls1 in five minutes). The directory holds 1.7 MB.
