# Common frame for the deep design pass (design2, 2026-12-26)

A first design pass returned in 6 minutes (../design/DESIGN.md, ../design/PHASE1.md). The operator rejected it as too
short. Read it: it is the floor, not the ceiling. This pass must be deep. Expect several hours of work. A return in
under ninety minutes means the work was not done. Depth is shown by the deliverables listed in your own brief, each
of which must exist as a file before you report.

Write in English, plain sentences, fact first, no em dash. Label every number measured, computed, estimated or post hoc.

## The operator's frame (binding)
- Goal: best perplexity under 1.0 bit per weight, whole model accounted, WikiText-2. Development model
  Qwen/Qwen3-0.6B-Base (28 blocks, width 1,024, MLP 3,072, FP test perplexity 12.66, validation 11.8176).
  Published references on the test split: NanoQuant 27.56, ShamAN-Q 22.96, both with about 8,000 training steps a
  block. This chantier's recipe: 26.19 on test with 896 steps a block plus 2,048 global steps (one seed, not
  preregistered); estimated 22.8 (21.4 to 23.9) at equal steps. The operator wants a method that clearly beats
  that. The grail is under 20.
- "Not a pale copy of NanoQuant. No empirical tinkering specific to one model. Everything local." A new idea is a
  mechanism derived from a measured fact, not more budget, not a sweep.
- Small means: calibration and short training on one Mac (M3 Max, 64 GB) or a few dollars of one GPU.
- Decoder: the served kernel reads one format, a 48-bit lattice word (Tetra48, about 2 bits a number). A design this
  decoder reads as is ranks first. Another decoder is allowed if the design says so and what it costs.
- Generic: stated without reference to one model; four other families are measured (Qwen3-1.7B, SmolLM2-360M,
  Llama-3.2-1B, Pleias-350m).

## Facts measured (validation split unless said; [n] are points of ../FINDINGS.md)
F1. Under 1 bit, amputating beats coarse coding: whole MLP neurons kept at about 2 bits beat low-rank products on
    28 MLPs of 28 and five models; deleting beats 1-bit coding after training.
F2. Best precision of what is kept: between 1.46 and 2 bits; at 0.5 b/w the 1.46-bit lattice wins (2.6 % of the
    excess loss on the whole model, one seed), at 1.0 and 1.5 b/w 2 bits wins [148, 156].
F3. A closed-form refit of the MLP output matrix after deletion lowers the assembled error at equal single-group
    damage on three models [146, 151].
F4. The training that follows (scales and norms under KL to the original, 512 to 2,048 steps) absorbs any
    difference that is a matter of scale. Structural differences survive at 30 to 85 % [156].
F5. Final loss follows from the untrained assembly within 5 %: final = Z0 / (1.12 + 0.18 Z0), Z0 = ln(ppl / FP)
    before training [137, 141, 142].
F6. The single-group map does not give the assembled level (proved [143]) and mis-ranks groups in place; one
    backward pass on the assembled model ranks in-place cost at .80 to .92 against -.01 to .53 for the map [153].
F7. MLP errors combine to .76 to .84 of their sum, attention errors to 1.39 to 1.67 [150]; moving bits from the
    MLP to the attention makes the model worse [156].
F8. How errors add up [155]: alignment (cost x 3), the compressed group's own answer (cost / 3), confidence of the
    prediction (1.5 to 1.8). The same errors carried by the original network cost 3.1 to 3.6 times more [144, 154].
F9. The true compression lies below all 104 random sign draws of its errors and far below the mirror [143, 144].
F10. Rotating errors closes 79 to 84 % of the excess of the assembly over the sum of singles [155].
F11. For our container the assembly is only about 1.10 times the sum of single damages [146]: composition is about
     10 % of the loss; the other 90 % is each group's own damage.
F12. Attention as whole heads against low-rank products is mixed by block [74]; block 0's attention and the first
     token are handled by a stored first-token state.
F13. The loss splits exactly into forgetting toward the unigram plus a rest; training recovers the rest more [138].
F14. Under 20 on test needs an excess of 0.457 nat, hence Z0 of about 0.56 at 1.0 b/w, which is today's assembly
     at 1.5 b/w [157].
Dead ends (measured): quality predicted from the single-group map; contraction as a criterion; orthogonal errors;
the projection defect; an optimal precision independent of the budget; an output factor; a uniform refit dose; more
bits to the attention; a shared residual rotation with a dropped tail [89, 90]; healing survivors in floats before
coding [58]; folding deleted neurons into survivors [90 B]; cross-layer sharing [58]; choosing the sign of the
coding error [65, 26].

## Where things are
Run directory /Users/pjmalandrino/llvq-sub1bit-runs/ : FINDINGS.md (157 points), ncompile.sh and the recipe scripts,
today's notes in stack2/, langs/exp/, randvs/, absorb/, qstar/, theory7b/, theory8toy/. Prior work already read:
langs/exp/PRIOR.md and the neighbours listed in FINDINGS.

## Rules
- Write only in your own folder under /Users/pjmalandrino/llvq-sub1bit-runs/design2/. Do not write to FINDINGS.md.
  No commit, no push, nothing paid.
- The GPU (mps) belongs to another agent tonight (synth). Do NOT use mps. CPU only, nice -n 10, at most 2 threads
  (torch.set_num_threads(2), OMP_NUM_THREADS=2), one job at a time, check `memory_pressure -Q` before loading
  anything large. Python: /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python, HF_HUB_OFFLINE=1.
- Never stop a process you did not start, never by name pattern. Never edit a file a running process imports.
- WikiText-2: validation and train splits only. NEVER read the test split.
- Web: allowed for prior work. Never put a person's name, an email, or this project's names in a query.
- Before any measurement that tests a claim of yours, write the expected number in a file and hash it
  (shasum -a 256 format) with the clock.
- Be calibrated. A proved ceiling ("no method of this family can gain more than x") is a full result.
