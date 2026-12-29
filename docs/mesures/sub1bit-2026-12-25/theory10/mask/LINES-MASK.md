# The lost response computed from the mask and the original model, put in the law. Lines frozen before any number

Main session, 2026-12-28. 0 dollar, Mac GPU under the shared lock, after ladder/ ends. Test split never read.
NOT blind: the joints of the containers used here are known (points 213, 232, and ladder part B). This is the
step where the formula is fixed on known families; Llama-3.2-1B and Pleias-350m stay unopened for the blind
test that follows, once the formula is frozen (operator's method; second reader's priority 3).

## Why
Point 232: under 1 bit the law with the lost response alone (F: one probe pass a group) is within 6.5 % on four
blind containers, the full law no better, the transport +190 %. What is still read is that response. Point 227
and 232: derivatives at the clean point do not give it (V2 drifts with the rate). Point 212: in a container the
share of an MLP's response that is lost is the share carried by the neurons it removed, computed from the mask
and the original model (rank .95 and more over MLPs; too small at 1.0 b/w, .27 for .32, the refit of down and
the coding of the kept gate and up being left out). It has never been put in the law.

## What is run
The law F with, for every MLP group of a container, the interaction's response term computed with NO pass of
the coded group on a displaced stream: the original group's own answer to the law's displacement, restricted to
the neurons the mask removed, at the real displacement (the original model is already run there for G). The
agent pins the exact form in mask/PREDICT-MASK.md before any number, with two variants named in advance if it
needs them (the kept neurons through the coded down matrix; first order instead of the real displacement).
- MA: MLPs from the mask, attention's response still read by its one probe.
- MB: MLPs from the mask, attention's response set to zero: no probe at all.
- MR: as MA with a RANDOM mask of the same number of neurons in every block (seed pinned): the second reader's
  control, to know whether the law uses which neurons were removed or only how many.
- beside: the naive share (the fraction of neurons removed) in place of the response.
Arms: every container whose joint is known on this bench for the 0.6B and SmolLM2 (.5, .6, .75, .9 b/w, and 1.0
b/w where the weights exist). Each line reports KL, top-1 agreement and cross-entropy; the lines are on the KL.

## Lines (main session's odds)
- M1. MA is within 15 % of the joint on at least three quarters of the arms. Odds .55.
- M2. MA's mean absolute error is at most F's plus 5 points. Odds .45.
- M3. The true mask is nearer the joint than the random mask on at least seven arms of eight (or all but one).
  Odds .65.
- M4. MB, with no probe at all, is within 15 % on at least half of the arms. Odds .35.
- M5. MA's predicted top-1 agreement is within 3 points on at least three quarters of the arms. Odds .50.
Written whatever comes out: the form that will be frozen for the blind test on an unseen family, or the
sentence "the lost response still needs its probe under 1 bit". No form is chosen after seeing which fits best
without that choice being counted against the blind test.
