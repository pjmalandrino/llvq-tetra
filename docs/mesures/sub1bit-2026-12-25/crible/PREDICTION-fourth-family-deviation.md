# Deviation to PREDICTION-fourth-family.md (sha e9859816...), written 2026-12-26 01:45 CET, before any splice on any fourth model

h2oai/h2o-danube3-500m-base was REFUSED by the map tool in 11 seconds, before any splice: its output head is not tied to
its token table, and the loader would drop it. Nothing of it was measured. The tool is not changed tonight.
Replacement, chosen on config.json alone among open models the tool reads (model_type llama, tied head, no bias):
PleIAs/Pleias-350m-Preview, revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6 (Apache 2.0; 26 blocks, hidden 1,024,
MLP 2,560, 16 query heads on 8 key-value heads, vocabulary 65,536; a base model of another lab, trained on another,
multilingual, open corpus). Nothing of it has been read but its config.json and the Hub's file list.
Lines 1, 2, 3 and the domain clause: UNCHANGED, same constants, same widths.
Line 4, rescaled to 26 blocks at the same proportions: MLP, blocks 3 to 25, whole neurons win at least 21 blocks of 23;
attention, products have the lower summed KL over the 26 blocks and win at least 18 of them against heads.
Numbers go to `PREDICTION-fourth-family-numbers.md`, hashed before the zero-step run, as planned.
One more reserve, stated before the run: this model's corpus and tokenizer are far from WikiText-2, so its original
perplexity may be high; the lines are on the excess loss and do not move for that.
