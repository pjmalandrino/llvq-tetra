# MISSED: what all three passes agreed on too easily, and what none looked at (design2/R, 2026-12-26)

## Agreed too easily
1. The base. All three start from "22.8 at equal steps" (COMMON line 15). No file on disk computes it; [77] says 23.6
   / 22.2 / 20.8 from a scaling read on the products' first two blocks at 512 windows. The neuron container scales
   flatter (REFEREE.md C5). Every "under 20 needs -0.131 nat" line inherits this.
2. The run the base comes from is not today's recipe. CN_s0 (2026-12-25) predates recipe.py's stored first-token
   state, its rule for S and its account; it sits at 0.983 b/w. rcompile.sh, the current recipe stacked at 0.973 b/w,
   ShamAN-Q's exact rate, has never run [93]. About 1 $ on an L4 [104] or 80 min on the Mac.
3. The comparison with ShamAN-Q at unequal bits. Design A runs at 0.99988 b/w (B/DESIGN.md), the base at 0.983,
   ShamAN-Q at 0.973. 0.027 b/w is about 0.03 nat on the final (computed from B/ARITH section 0). A claim to beat
   22.96 must be made at 0.973.
4. Gains read at small budget carried to the nine-times budget. [45]: a coding-quality brick's gain halved per
   fourfold (derived metric -20 % at 56 steps, -8 % at 224), while a container change kept its gain ([68] -21.5 %,
   [77] -23 %). None of the three sorted its imports by this rule. Under it, the tempered metric and widths per matrix
   shrink; value channels and allocation do not.
5. The literature as the ceiling. The two ratios under 1.58 come from a different family (OPT) and from a README on
   Qwen3-0.6B at 0.55 b/w under its own protocol (FP 20.95 against 12.66). A and B took C's reading as given; nobody
   asked what QAT buys from a start already at ratio 1.8 rather than from binary factors.
6. F5 used both ways. B uses "the start sets the level within 5 %" (measured for a scales-only stage of 512 to 2,048
   steps) to justify its start, and then expects the long stage to break that law. Nothing on disk says what F5 does
   after a stage that moves weights; the pilot K3 should log E at fixed token counts from two starts to read it.
7. Point [63]'s gap was cited by C as the windows' evidence without opening deep/budget/diag3.json, which also holds
   the difficulty control (B4_s1_g512, the same windows unseen by its own training: 1.430 / 1.432 / 1.418, flat) and
   a 64-window run (MG4: the gap closes on windows MG4 did not train on, 1.122 against 1.149). The data are better
   than the citation and support the gap as real overfit, not window difficulty.

## Not looked at, each from a measured fact
1. Fact: the excess sits on rare knowledge, 26.5 % of tokens (seen under 1,000 times) carry 50 % of it [57]; 10.6 %
   of positions carry 58 % [159, B/ARITH]. Fact: kept neurons are chosen by output energy on 128 WikiText windows
   [68], and energy favours neurons that fire often. Fact: one backward pass on the assembly ranks groups at .80 to .92
   where energy-like maps fail [153]. Not tried: choosing the kept neurons INSIDE a group by the same in-place KL
   attribution (gradient at the neuron's output times its deleted contribution, on the refitted assembly), so that
   neurons carrying rare completions are priced by the loss they cause, not by their energy. A's OBS arm is still a
   squared-error criterion. Prior against: [154] advises against KL- or Fisher-weighted calibration (0 to 2 %), [71]
   the Fisher metric gave -1.7 %. Cheapest test: single-group splices on blocks 3, 20, 26 with the subset chosen by
   attribution against energy, through the original tail, as in A/GAP.md (CPU, about 1 h); then one assembly.
2. Fact: the block stage overfits its windows and the gap builds with depth [60, 63]. Fact: at the published budget
   (about 8,200 passes a block) on 128 windows a block sees each window about 64 times. Not stated anywhere: the
   nine-times run as specified by "equal steps with the published methods" would overfit more than the measured run,
   unless windows grow with steps. The base and the windows import are one decision, not two.
3. Fact: test reads 0.069 nat above validation on CN_s0 (0.727 against 0.658) and 8 % above on CM_s0 [44]; the cause
   is not established. Every gain is chosen on validation. If the offset is partly selection on the 20 validation
   windows, test gains will be smaller than validation gains. One preregistered test read per plan, not more.
4. Fact: the token table is billed apart and frozen (B/ARITH C1). Training it at zero billed bits would add 155.6 M
   free parameters. This is an accounting choice the operator must close before any long stage, because a long stage
   that also touches norms and scales sits close to it.
5. Fact: [26] the lattice's advantage over sign flips is direction (cosine 0.71 against at most 0.63). If K3 finds
   few flips, the natural variant is not a scalar grid but moves restricted to the nearest lattice neighbours along
   the descent direction, chosen per word by the linearised global loss with no float copy at all (the [26] block
   experiment, run globally). It needs no STE and no latent state. Cheaper than A0, and [26] already says what it
   competes with: one scale step. Rate it low; it is the obvious next arm if K3.2 fails and arm B also fails.

## What none of this changes
The direction calls of all three passes held on disk: the container is the right one, the word is not the lever,
composition is about 10 % of the loss. The disagreement is about size: the base is about 0.03 nat worse than
assumed, the cheap stack about half of C's, and the long stage's odds about half of B's.
