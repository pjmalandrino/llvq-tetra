# A fourth family, never seen: the rule is frozen before the model is downloaded (2026-12-26, 01:35 CET)

Model: h2oai/h2o-danube3-500m-base, revision 0ac6d9d2999a15761bf1cb03d480a1f8e2c845a6 (Apache 2.0; 16 blocks, hidden
1,536, MLP 4,096, 16 query heads on 8 key-value heads, vocabulary 32,000). Nothing of it has been read but its
config.json. No constant below is refitted: each comes from the earlier models and keeps its value.

Chain, all on the Mac, validation only, one seed, 1.0 b/w:
(a) `carto_any.py` at 1.0 b/w, every block, then blocks 0 to 4 with the first position restored;
(b) `predict4.py` turns the map into numbers, written and hashed in `PREDICTION-fourth-family-numbers.md` BEFORE (c);
(c) `z0g.sh`: zero gradient steps, closed forms only (Z0), then the global stage, 512 steps (final).

Definitions, mechanical: S = sum over the 16 blocks of the coded KL of the MLP in whole neurons and of the attention in
products, taking the first-position-restored row where the second pass gives one (blocks 0 to 4); A0 = the restored
coded KL of block 0's attention in products. Excess = ln(perplexity / FP perplexity) on the run's 20 validation windows.

Lines:
1. LEVEL BEFORE TRAINING. Z0 = 0.94 (S - A0). Refuted if the measured Z0 is outside 0.91 to 1.09 times that value
   (the width frozen for the Qwen3-1.7B, which held at +1.3 %).
2. LEVEL AFTER THE GLOBAL STAGE. final / Z0 inside 0.68 to 0.77 (law v4, line 1, unchanged). Refuted outside.
3. BOTH TOGETHER, the line that matters for a user: final = 0.72 x 0.94 (S - A0), from the map alone. Refuted if the
   measured final excess is outside 0.88 to 1.12 times that value.
4. CONTAINERS. MLP, blocks 3 to 15: whole neurons win at least 12 blocks of 13, coded. Attention: products have the
   lower summed KL over the 16 blocks and win at least 11 of them against heads.
Domain, stated beforehand: the rule was read on maps where no single group exceeds 0.4 nat (it missed SmolLM2 at
0.5 b/w, where one group is 0.89). If a single group of this map exceeds 0.4 nat, lines 1 and 3 are reported as OUT OF
DOMAIN, neither held nor refuted; line 2 stands in every case.

What it decides. Held on 1 to 3: a level law fitted on other families predicts an unseen one, the first such case in
this work (the referee's count: level predictions fail when they leave their model). Refuted: the referee's sentence
stands, and the level stays a measurement per model.
My expectation, for the record: line 2 holds; line 1 is the exposed one (the rule's constant was fitted on SmolLM2 at
one rate and the first block's term A0 is model-specific).
