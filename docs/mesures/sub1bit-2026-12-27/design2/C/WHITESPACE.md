# WHITESPACE (2026-12-26)

Two lists, both strict. "Searched" = what I did to look for it: web searches with generic terms, and reading of the
related-work and method sections of the papers in READ.md. Absence in that reading is not proof of absence.

## A. What the chantier's facts allow and I did not find in print

1. **Whole-neuron deletion plus a 2-bit lattice word under 1 bit an original weight, held after training (F1, F2).**
   Searched: web search on structured pruning + closed-form recovery + 2-bit; related work of DBW, TOGA, FLAT-LLM,
   QPruner, Half the Experts, the FFN benchmark. Nearest: DBW (SVD components, scalar, about 3 bits kept, trained),
   FLAT-LLM + GPTQ 3 bit (around 2 b/w), Half the Experts (MoE experts, 4-5 bits). None goes under 1 b/w with whole
   neurons, none uses a lattice word, none measures a loss-against-width curve with a 1-bit arm. Still white.
   Caveat: the PRINCIPLE (budget buys the count at fixed precision) is published (DBW, Mallat-Falzon, Kuzmin).

2. **The compressed network damps its own errors three times more than the original does (F8, [144, 154]).**
   Searched: web search on self-repair / error contraction in compressed LLMs; Hydra effect; 2604.19884; RDQ; the
   already-read 2609.11716. Published: self-repair of ablated layers (Hydra), opposition to inherited error at 4 bits
   (2609.11716), two failure modes of PTQ (2604.19884). Not found: the comparison of the compressed response with the
   original's on the same errors. White, and the mechanism story should cite Hydra's late-MLP "erasure".

3. **MLP errors combine sub-additively (0.76-0.84 of the sum), attention errors super-additively (1.39-1.67) (F7).**
   Searched: same queries; LEMS (2610.32878, known to the chantier) has joint above sum for low rank; no split by
   module found. White.

4. **The zero-step closed-form loss fixes the trained loss within 5 % (F5).** Nearest: EagleEye (CNN), "Damage
   Predicts Recovery" (2609.26241, already cited by the chantier). NanoQuant table 6 shows the opposite for binary
   factors (init only 206 against 12.47 after training) because its init is not a repaired model. White for LLMs
   with closed-form repair, as the chantier already says.

5. **Pricing the allocation on the compressed, refitted assembly by one backward pass (F6 used for D1).**
   Searched: ShamAN-Q's allocator (read in full), GLVQ's salience allocation, SlimGPT, FLAT-LLM's IPRS, DarwinLM.
   All price per layer on the original or by search with training. ShamAN-Q's probe is a per-layer Gauss-Newton
   weight error. Not found: the in-place adjoint price on the assembled compressed model. White but NARROW: the
   allocation itself is published (see B.1).

6. **A cheap route between PTQ and QAT that the facts suggest and nobody reports: train the global stage on more than
   scales only, but only the parameters that change "structure" (F4: scale-type differences are absorbed, structural
   ones survive).** Concretely, re-choosing which neurons are kept, or the refit of `down`, inside the global stage,
   instead of codes. Searched: NanoQuant, ShamAN-Q, LittleBit, PV-Tuning, DarwinLM (evolutionary structure with short
   training is the nearest). Not found at sub-1 bit. This is an idea, not a result; it is derived from F4 and from
   ShamAN-Q's appendix E (feature distillation and trainable norms do nothing when only scales move).

7. **The overfit of the block stage to its 128 calibration windows as the measured reason to scale windows (fact [63]).**
   NanoQuant's table 9 shows the gain of more windows but gives no reason and no held-out gap. The diagnosis is the
   chantier's; the remedy is published.

## B. What the chantier believes or wrote as new, and is published

1. **"NanoQuant and ShamAN-Q prune nothing and give every block the same rate" (first design pass, DESIGN.md D1).**
   Half wrong. ShamAN-Q section 4.2 and appendix B redistribute ranks at bit parity across layers and depth (measured
   probes x depth prior, the last block 1.8 times the first), worth -2.5 ppl at 0.6B. Rank zero is not allowed there, so
   "prune nothing" holds. D1 must cite ShamAN-Q's allocator as its baseline and beat it, not uniform ranks.

2. **"Deleting beats coarse coding below 1 bit" as a principle (F1).** Published as principle and in numbers on SVD
   components: DBW table 7a (uniform precision at 1.61 b/w: 650 ppl) and table 16 (it prunes 65 % at 1.0 b/w and 82 % at
   0.5); Kuzmin et al. (pruning wins at an equivalent of 2-3 bits); Half the Experts (boundary at 3 bits). LittleBit
   appendix E reads the other way in FP16 (SVD 52.6 against unstructured Wanda 1,842 at 25 % kept): unstructured, no
   refit. New in F1: neurons against products at equal coded bits, and the 1-bit arm after training.

3. **"Optimal precision of what is kept is near 2 bits and drifts with budget" (F2).** DBW: about 3 bits, nearly
   constant (3.05 -> 2.82) from 1.61 to 0.50 b/w; per matrix 1.8 bits for q, k up to 4.2 for down. The interior optimum
   is published; the chantier's value (1.46-2 bits for neurons) and its drift are its own. Must be presented as a
   measurement against DBW, not as a discovery.

4. **First-token handling.** Sink-aware distillation that drops position 0 from the hidden-state loss is in a public
   LittleBit reimplementation on Qwen3-0.6B (README), besides IntactKV and SinkRound already known. The stored
   first-token state [70] is stronger and not found, but the diagnosis is not new.

5. **Hidden-state targets lose to logit targets at moderate cuts, and help when the cut is severe.** Minitron (best
   practices 6-7: logits alone unless depth is pruned) and OneBit (-0.28 nat with hidden MSE at 1 bit, full QAT);
   ShamAN-Q: within noise for scale-only KD. Any claim about loss targets must cite these three.

6. **Closed-form LS refit of the consumer after neuron deletion (F3).** ZipLM, OSSCAR, CORP, the FFN benchmark
   (which shows it halves the gap between selectors, the same as the chantier's [118] reading). Already cited by the
   chantier; the new part is only "at equal single damage the refit lowers the assembled error".

7. **Width beats depth; heal longer rather than plan healing.** Minitron, 2611.00877. Known.

8. **Training budget beats preparation of the float model.** ParetoQ (90 % / 10 % split), already in [118].
