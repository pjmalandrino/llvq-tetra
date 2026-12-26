# Fourth family, two more budgets: frozen before their maps (2026-12-26, file date is the record)

Model: PleIAs/Pleias-350m-Preview, revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Budgets: 0.75 and 1.5 b/w.
State when this is written: the 1.0 b/w map of this model is still running its second pass, its numbers file does not
exist, and no zero-step run of this model has started. Nothing of this model at 0.75 or 1.5 b/w has been computed.
Why: the referee asks for a level rule that holds blind on an unseen model at more than one budget. The rule was fitted
on SmolLM2 at 1.0 b/w and missed SmolLM2 at 0.5 b/w, where one group alone cost 0.89 nat.

Read on each map (same tool, same options as the 1.0 b/w map): S = summed coded KL of the neuron candidate in every MLP
and of the product candidate in every attention, with the first-position-restored rows for blocks 0 to 4; A0 = the
restored coded KL of block 0's attention. Run: `z0g.sh` at that budget, validation, 20 windows, seed 0.

1. Z0 = 0.94 (S - A0), REFUTED outside 0.91 to 1.09 times that value. Unchanged from the 1.0 b/w file.
2. Given the measured Z0, final = Z0 / (1.12 + 0.18 Z0), REFUTED outside 6 %. This is the sixth mathematician's line N
   (theory6/PREDICT-2.md, eedfa7ea), fitted on the Qwen3-0.6B over budgets; I extend it to these two budgets here.
   The rival, final = 0.72 Z0 with 0.68 to 0.77 for the ratio, is reported beside it. I expect it to fail at 1.5 b/w
   (the 0.6B read 0.81 there) and to hold at 0.75.
3. From the map alone: final = z / (1.12 + 0.18 z) with z = 0.94 (S - A0), REFUTED outside 12 %.
4. Containers, read on the map: neurons win at least 21 of the 23 blocks 3 to 25, products win at least 18 of 26
   attentions. Carried over from the 1.0 b/w deviation file; I have no evidence that it is independent of the budget
   beyond the 0.6B.

Domain: if the largest single group of a map costs more than 0.4 nat, lines 1 and 3 are OUT OF DOMAIN at that budget,
and the run is reported, not scored. One seed. A line that holds is not a proof. The test split is not read.
