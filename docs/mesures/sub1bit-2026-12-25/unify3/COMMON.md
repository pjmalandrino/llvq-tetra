# Second wave of theory: common frame (main session, 2026-12-28, 21:55)

## The compass (the operator's, to keep in front of every page)
    f(targets, existing model, KL, top-1) = optimum
Given an original model M, an existing state (a compressed model, or M itself), a target distribution of inputs,
a budget and a set of legal transformations (bits per matrix, units to keep, lattice points, any change of the
parameters), find the transformation that minimises the divergence to M under a floor on the agreement of
decisions. The propagation law is an INPUT of that function, the decision readout is how it is scored, the
optimisation is its use. His words tonight: "Cette loi existe nécessairement, là j'ai juste pas réussi à m'en
approcher suffisamment." and "Le 21,77 c'est cool, mais c'est un résultat Tetra c'est tout." The main session's
own position, which you may attack: the optimum exists trivially (search); what is a hypothesis is a compact,
cheap, general predictor of it; by class of perturbation it is plausible.

## The one criterion every lead is judged by
At a compute cost BELOW a direct measurement (assembling the candidate and running it on the calibration
windows), does the choice made with your predictor have a lower regret than simple rivals (plain sum of
single-block damages times a constant; the stream target; the real gradient at the assembled anchor), on a
model not used to build it? Today the answer is no, on three attempts. Say, for your lead, exactly what it
would change in that answer, and what it costs in passes.

## Where things stand: read these, in this order
1. `/Users/pjmalandrino/llvq-sub1bit-runs/unify2/SYNTHESIS.md` (783 lines): the statement that survived tonight's
   confrontation of five notes. Its first twenty lines, parts A (the statement, labelled), D (tensions), F (what
   must leave every document), G (the programme of experiments). Start from it; do not redo it.
2. `/Users/pjmalandrino/llvq-sub1bit-runs/unify2/DOSSIER.md` for notation and the arrays on disk (its section 5).
   ERRATUM to that dossier: Llama-3.2-1B and Pleias-350m are NOT unseen families (Llama is one of the duel's
   three families; Pleias had containers assembled on 2026-12-26). No unseen family is on disk.
3. The four notes behind the synthesis as you need them: `unify2/M1/NOTE.md` (the operator: theorems A and B),
   `unify2/M2/NOTE.md` (the dynamics: energy form, closure, sensitivity), `unify2/M3/NOTE.md` (top-down: the four
   levels, the class identity, the decision link), `unify2/CRIT/NOTE.md` (the referee: rivals, toys, thirteen
   questions).
4. Prior art already audited: `/Users/pjmalandrino/llvq-sub1bit-runs/priorart/A` to `E` (.md). Do not claim what
   they list as published; name the classical object when you use one (Bussgang gain, Wiener filter, tangent
   kernel, mean-field closure, Fisher metric).
5. The second reader's synthetic study, `/Users/pjmalandrino/llvq-sub1bit-runs/reader2-cpu/` (his report
   `Rapport-Claude-CPU.md`, CSV files in `results/`): the exact split of a KL change into slope, cost of the step
   and rest; a level predicted to 3.5 % that still picks 12 good swaps of 32. Read its sections 1, 3, 4, 7, 8.
   Do not run his code; you may read his CSV files.
6. The journal `/Users/pjmalandrino/llvq-sub1bit-runs/FINDINGS.md`, points 226 to 252, for the measurements.

## Rules
- Each statement labelled IDENTITY, THEOREM (proof written, hypotheses stated), APPROXIMATION (what is dropped,
  its size), OBSERVATION (file or journal point, number of arms and models), CONJECTURE. Marked OURS, PUBLISHED
  (identifier) or KNOWN UNDER ANOTHER NAME. No universal number from two models. Do not force a result: a clean
  negative with its reason is a full answer.
- At least two FALSIFIABLE predictions with a number and a kill line, written in `PREDICTIONS.md` in your own
  directory and hashed (`shasum -a 256`, date from `date`) BEFORE you read any array that could decide them.
  Say for each what it needs: arrays on disk, a pass of the original model, an assembled model, a new download.
- Computation: theory first. Small CPU scripts on the arrays of the dossier's section 5, 2 threads, nice 10.
  ONE agent at a time may load a model on CPU (the original 0.6B or SmolLM2, or coded weights already on
  disk; 8 windows of 512 at most): take the lock `unify3/CPU-MODEL` (a file with your PID; if it exists, wait on
  that PID), check `memory_pressure -Q` first and do not start under 40 % free. No GPU before the file
  `/Users/pjmalandrino/llvq-sub1bit-runs/theory10/e1/GPU-FREE` exists; after it, the GPU under the lock
  `encoder-law/GPU-BUSY` (your PID inside), one job at a time, small. Nothing is written outside your own
  directory; nothing under `theory10/`, `tetra4b/`, `unify2/` is edited; no process you did not start is
  stopped; do not list processes by command line. No download. Never read the WikiText-2 test split.
- You work alone on your lead; seven other mathematicians work on seven other leads in `unify3/`. Do not read
  their directories: a synthesis will confront the notes.
- English, no em dash, numbers labelled measured, computed or estimated. No personal or project-private detail
  in any web query.

## Deliverable
`unify3/<your lead>/NOTE.md`. First fifteen lines: your result in its final notation with the status of each
line; what it changes for the compass and for the criterion above; your predictions; the one experiment you
would run first and what it costs. Then the derivations in full, the checks on arrays, "what does not hold",
"what I could not check". A checkpoint to "main" by SendMessage when the core result is drafted (a few lines,
fact first). Final report by 06:30 on 2026-12-29 at the latest, with the first fifteen lines.
