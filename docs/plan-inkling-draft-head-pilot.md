# Pilot: retrain Inkling 2 Mini's draft head on our own model

The question: does a draft head retrained on the outputs of our quantized model accept more tokens a pass, the
output staying token-identical to plain decoding? The pilot answers it for about 1.80 $ of card time (*estimated*),
under a cap of 3.60 $. A free test on the Mac comes first and can stop the pilot before any card runs. The probability
that the pilot passes is about 0.25 before that test (*estimated*, section 5).

Nothing here is run, preregistered or scripted. The operator decides on the budget first. The numbers of sections 1,
2 and 5 come from `ops/inkling/draft_ceiling.py`, which reads raw files already in git and loads no model.

## 1. What the head is

The head is `mtp.safetensors` of `thinkingmachines/Inkling-2-Mini` at revision ed40e7da: 317,897,872 BF16
parameters, 635.8 MB (*measured*, safetensors header). It has no vocabulary table of its own. Its drafts are read
through the target's output table, which we serve in int4 g64 (`tv_emb_q4_xf`, 259 MB, shared with plain decoding).

Its inputs are four hidden states of the target at every committed position (`target_layer_ids` 5, 23, 41, 48: the
inputs of layer visits 5, 23 and 41 of the 48, and the final normed state), the target's normed int4 embedding of the
anchor token, and the last committed position's taps. `fuse_weight [4, 4]` mixes the four taps, one softmax row per
layer and one for the recurrent head (`llvq-llm/src/inkling/draft.rs`, `Drafter::mix`).

A draft pass has two stages. The block `[embed(anchor), mask_embed x 7]` at positions `P..P+7` runs through 3 dense
layers that attend to a context cache and bidirectionally to the block; the cache holds, per layer, a key and a value
projected from the mixed taps of every committed position (window 1,024 on layers 0 and 2). Then the recurrent head
walks `s = 1..K`: from its rank-256 state, the row of `markov_w1` for the previous token, block row `s` and the mixed
last taps (5,120 inputs), `rnn_proj` gives a gate, a candidate and an output; `hidden_out` turns the output into a
correction added to row `s`. The target's table and its softcap of 30 give draft `s`, which feeds step `s + 1`. One
block serves up to 7 drafts; the headline rule of `inkrun` (`--spec-k auto`) stops at 5.

| part | tensors | parameters | trainable alone, format unchanged |
|---|---|---|---|
| 3 dense layers | attention q, k, v, o; context k, v; MLP gate, up, down; norms | 261,903,744 (87,301,248 a layer) | yes, or as a merged low-rank update |
| of which context projections | `k_proj_ctx`, `v_proj_ctx`, `k_norm_ctx`, `dflare_norm` | 14,163,072 | yes |
| recurrent head | `rnn_proj` (768 x 5,120) and bias, `hidden_out` (2,304 x 256) and bias, its `dflare_norm` | 4,527,360 | **yes, the pilot's part** |
| recurrent token table | `markov_w1` (201,024 x 256) | 51,462,144 | yes |
| mixes and norms | `fuse_weight`, `mask_embed`, final `norm`, every RMS norm weight (some counted above too) | 28,816 | yes |
| low-rank update, rank 16, merged at export | all 7 matrices of the 3 layers, or the context k and v only | 2,813,952, or 319,488 | yes, once merged into the BF16 weights |
| per-depth bias | 7 vectors of 2,304 added before the table | 16,128 | no: a new tensor and new code in `draft.rs` |
| the vocabulary projection | the target's int4 table | 0 in the head | no: a second table costs 259 MB and 0.08 b/param |

The 636 MB are 82 % layers and 18 % recurrent head, 51.5 M of which is `markov_w1` (*computed*). A retrained file
goes back into `inkrun` unchanged in format when it keeps every name, shape and the BF16 dtype: `--mtp <file>` reads it
as it reads the original, and the fused kernels read BF16 matrices.

## 2. What a better head is worth

Acceptance falls with depth and with the entropy of the usage. The table gives, for each depth, the share of drafts
equal to the plain token among chains whose earlier drafts were all equal.

| usage | depth 1 | 2 | 3 | 4 | 5 | source |
|---|---|---|---|---|---|---|
| edit | 0.956 | 0.961 | 0.965 | 0.978 | 0.969 | L40S served auto, depths 2 to 5 selected by the rule |
| reasoning | 0.857 | 0.814 | 0.800 | 0.785 | 0.747 | L4 trace, chains of 7 at every position |
| code | 0.765 | 0.720 | 0.725 | 0.717 | 0.748 | same |
| chat | 0.637 | 0.602 | 0.580 | 0.588 | 0.628 | same |

All *measured*: the trace of job 6b1c9f7c (`inkling-nuit-cuda-2026-12-12-brut/inkling-spec-trace-l4x1-2026-12-12/`,
18 prompts, base, 3,244 positions) and the timed rounds of job 6b1d5681 (`inkling-headline-final-2026-12-12-brut/`).
The trace is not selected by any rule. Acceptance depends on the target's tokens and the drafter's bits, not on the
card, so the L4 trace holds for the L40S. The six held-out prompts read higher than the twelve others on reasoning
(0.899 against 0.834 at depth 1), so a pilot read on them alone carries a prompt effect.

The ceiling below is *computed*: a chain model with independent passes, the best fixed number of drafts from 1 to 5,
and the L40S base costs of job 6b1d5681 (plain step 13.8 ms, a pass of 2 to 6 rows 19.7 to 28.2 ms, drafting 1.66 ms
plus 0.55 ms a draft). The model reads 122.5 tok/s on reasoning where auto measures 135.1, because auto picks its
length position by position. So the table applies the model's ratio, new head over old, to the measured speed.

| usage, L40S base | auto, measured | +5 points at every depth | +10 | +20 | +5 at depths 1 and 2 only |
|---|---|---|---|---|---|
| edit | 155.2 tok/s | x1.070, 166 | x1.070, 166 | x1.070, 166 | x1.049 |
| reasoning | 135.1 | x1.111, 150 | x1.251, 169 | x1.480, 200 | **x1.073** |
| code | 103.7 | x1.100, 114 | x1.212, 126 | x1.516, 157 | x1.074 |
| chat | 80.6 | x1.071, 86 | x1.160, 94 | x1.426, 115 | x1.061 |

A better head is worth 7 to 11 % at +5 points and 16 to 25 % at +10, on every usage but edit. Edit is capped by the
rule's 5 drafts, not by the head: at 0.96 a depth, more acceptance cannot buy more than x1.07 there. On reasoning,
x1.08 needs +6 points at depths 1 and 2 alone, or +4 at every depth.

## 3. Where the data comes from

The head needs, per position, the target's four taps and the token our model emits next. Free generation gives both
exactly: the labels at depths 1 to 7 are the model's own next tokens, and the taps come from the model's own text, as
in serving. Teacher-forced passes over a corpus give exact labels at depth 1 only. Deeper labels follow the text, and
the text leaves the model's greedy path at the first token where the two disagree; the share of positions that keeps
an on-path chain of 3 is not measured.

| source | machine | rate, tokens/s | 1 M positions | cost |
|---|---|---|---|---|
| teacher-forced, prompt path of 2026-11-24 | L40S | 340 to 377 (*measured*, 2,000 and 9,000-token prompts) | 44 to 49 min | 1.33 to 1.47 $ |
| teacher-forced, first token of the served config today | L40S | 113 to 117 (*measured*, `first_s` at 2,000 to 2,109 tokens, unexplained) | 142 to 147 min | 4.3 to 4.4 $ |
| free generation, plain | L40S | 72.5 (*measured*) | 230 min | 6.90 $ |
| free generation, `--spec-k auto`, the four usages in equal shares | L40S | 111.5 (*computed* from 155.2, 135.1, 103.7, 80.6) | 150 min | 4.48 $ |
| free generation, `--spec-k auto`, three usages | L4 | 44.8 (*computed* from 56.8, 44.0, 37.4) | 372 min | 4.96 $ |
| free generation, plain | M3 Max | 30.1 (*measured*, `inkling-mac-decode-2026-11-26`) | 9.2 h | 0 $ |
| teacher-forced | M3 Max | 84.4 (*measured*, 2,000 tokens in 23.69 s) | 3.3 h | 0 $ |

Prices are card time at 1.80 $/h (L40S) and 0.80 $/h (L4), queue unbilled. Drafted generation is token-identical to
plain decoding and its rows pass is bit-identical to the one-row step (24 cases of 24, job 6b1d098d), so its taps are
the plain taps.

Storage is 18,432 bytes a position: four taps of 2,304 in BF16 (*computed*). 1 M positions take 18.4 GB, 36.9 GB in
f32, and 46.1 GB in the five-slot f32 layout of `drafter_replay.py`. Labels cost 4 bytes a position, and the target's
top-32 logits, if a soft loss is wanted, 192 bytes.

The pilot uses free generation with `--spec-k auto` on the L40S. At 200 k positions it costs about 1.20 $, so the
gap with teacher forcing is under 1 $, and its labels are exact at every depth. Three `inkrun` processes fit one L40S
(peak 11.8 GB each, 48 GB card). Decode is bound by launches more than by bandwidth, so they could give x2 to x3 in
aggregate (*estimated*, not measured); the data job reads it in its first minutes.

## 4. The pilot

**Step 0, the free test (Mac, 0 $, about 1 h with the model loaded).** It reads whether the mismatch exists before
anything is trained. The Mac already holds greedy generations of the served model on the 18 spec prompts with their
taps (`~/llvq-inkling-mini/mtp-ed40e7da/work/`, `gen.json`, `taps.f32`, journal
`inkling-brouillon-mac-2026-12-11.txt` on branch `recherche/inkling-brouillon-2026-12-11`). The native model is run
teacher-forced over each prompt and generation with the `evalkl.py` harness (layer-major, float32 on MPS, about 4.5 min
for 16 k positions on 2026-12-11). At every position where the drafter's first draft is rejected, the test counts the
share `f` of drafts equal to the native model's argmax. A rejected draft that matches the native model is the
signature of the mismatch; one that matches neither model is the drafter's own error. The bound on what fixing the
mismatch gives at depth 1 is `f x (1 - 0.857)` on reasoning. Stop if `f < 0.15`. Continue if `f >= 0.25`. Between the
two, the operator decides.

**Step 1, code (0 $).** A taps dump in `inkrun` on CUDA (`--taps-out`): the tensor the drafter's `append` already
receives, written in BF16 with the token ids. A training script that extends `drafter_replay.py` with autograd. An
export that writes `mtp.safetensors` with the same names, shapes and dtype. A replay that reads acceptance by depth on
held-out taps and feeds `spec_sim.py` for the speed.

**Step 2, data (L40S, about 40 min, 1.20 $, cap 60 min and 1.80 $).** About 1,000 training prompts at 200 new tokens,
200 k positions, from sources disjoint from every evaluation prompt: GSM8K train, public code instructions, public chat
prompts, and whole-file edits built by `build_copy_prompts.py` from files other than the four of
`spec-prompts-copy-edit-2026-12-12.json`. The same job writes the taps of the evaluation set: the six prompts of
`ops/inkling/spec-prompts-heldout-2026-12-12.json` and an extended held-out set of about 50 prompts from the same
families (GSM8K test 7 to 56, unused MT-Bench questions), about 10 k positions. Nothing from either set is trained on.
3.9 GB of taps go to the bucket.

**Step 3, training (Mac, 0 $, 1 to 2 h; or L40S, about 20 min, 0.60 $).** The trained part is the recurrent head,
4,527,360 parameters. The block stays frozen, so its 7 output rows per anchor are computed once. The loss is the
cross-entropy of draft `s` against our model's token at `P + s`, for `s = 1..7`, through the frozen int4 table and the
softcap. The previous token fed to step `s` is the label, which is exact on the accepted chain. A KL term towards the
original head's outputs, weight 0.1, keeps it near where it starts. AdamW, learning rate 1e-4, cosine decay after 100
warm-up steps, batches of 64 anchors, 2 epochs, about 5,000 steps. Early stop on a 5 % validation slice of the
training prompts. The cost is the table product: 13 GFLOP an anchor and an epoch, 6 PFLOP in all (*computed*). The
export rounds to BF16, and the replay reads the rounded file.

**Step 4, the gate (offline, 0 $).** Read on the held-out taps, both heads on the same positions, paired bootstrap
over prompts.
- Pass: on reasoning, conditional acceptance at depths 1 and 2 each up by at least 5 points; on no usage is depth 1
  down by more than 1 point; and the auto rule replayed with the L40S costs reads at least x1.08 on reasoning over the
  old head and at least x1.00 on code, chat and edit.
- Kill: depth 1 up by less than 2 points on reasoning, or any usage down by more than 1 point.
- Otherwise: the operator decides whether the 20 to 40 $ training of a larger part is worth it.

**Step 5, the card (L40S, only after a pass, about 20 min, 0.60 $, cap 0.90 $).** `inkrun --mtp <new file>` on the
six held-out prompts and the two timed edits, base, plain, auto on the old head and auto on the new one, round 0 the
token gate, 3 timed rounds. The two heads run in one process if `inkrun` gets a second drafter arm, which is a small
change; otherwise in two processes, and the ratio is a quotient of medians with its envelope. Keep: token gate 0
mismatches and auto on the new head at least x1.05 over the old on reasoning.

| line | machine | time | cost, expected | cap |
|---|---|---|---|---|
| step 0, mismatch test | Mac | about 1 h | 0 $ | 0 $ |
| step 1, code and image build | Mac, Space | agent time, 20 min build | 0 $ | 0 $ |
| step 2, data | L40S | 40 min | 1.20 $ | 1.80 $ |
| step 3, training | Mac (or L40S) | 1 to 2 h (or 20 min) | 0 $ (or 0.60 $) | 0 $ (or 0.90 $) |
| step 4, offline gate | Mac | 20 min | 0 $ | 0 $ |
| step 5, card confirmation | L40S | 20 min | 0.60 $ | 0.90 $ |
| total | | | **1.80 $** (2.40 $ with card training) | 2.70 $ (3.60 $) |

All *estimated*, from the job lengths of 2026-12-12 (draft levers 16.5 min, consolidated headline 42.7 min).

The probability that the pilot passes is about 0.25: three facts weigh against it and one for it. Most rejections
sit where the drafter is itself unsure: at depth 1, 84 % of rejections happen at a drafter probability under 0.8, and 3 % at 0.99 or more
(*computed*, trace). Those positions are hard for any head, and a 4.5 M-parameter part trained on 200 k positions
moves them little. Then, the drafter was trained against the native model, which is itself NVFP4, and our served file
agrees with it on 88.7 % of teacher-forced positions (*measured*, `inkling-attn-int8-mac-2026-12-11.txt`). At most
the other 11 % can carry a mismatch, and fewer on the model's own low-entropy continuations. In favour, the
drafter is overconfident by 5 to 10 points between probabilities 0.5 and 0.95 (0.645 predicted against 0.546
accepted, 0.888 against 0.790): that is what a shifted target would produce, though a drafter's own error produces it
too. Against again, the block stays frozen, so the context side of the head cannot adapt. Step 0 moves the estimate: about 0.4 if `f >= 0.25`, under 0.1 if `f < 0.15`.

## 5. Risks

**The mismatch hypothesis can be false, and the dumps already lean that way.** The calibration of section 4 puts
most rejections at positions where the drafter spreads its probability, which is the text's entropy more than a
shifted target. A mismatch would show as confident misses, and confident misses are 3 % of rejections. The bins do
not separate the two causes cleanly, because quantization flips near-ties and near-ties are also where the drafter is
unsure. Step 0 separates them. One reading points the other way: under q8+five, whose logits sit at KL 0.0009 from
base, edit's depth-1 acceptance reads 0.920 against 0.956. The texts differ between the two configurations, so this
is not paired evidence.

**Overfitting to the prompts.** The six held-out prompts are 1,183 positions and read 6 points above the others on
reasoning at depth 1. The gate therefore reads the extended held-out set, paired over prompts, and the training set
shares families with it, not prompts. A gain on GSM8K-style reasoning says little about open chat.

**The replay is not the card.** The training and the replay run f32 arithmetic on BF16 weights, and the card runs
the fused BF16 kernels. A near-tie can flip a draft between them. Step 5 reads the card.

**Licence.** The model card copy on this Mac (`~/llvq-inkling-mini/native/README.md`, downloaded 2026-11-21) states
Apache 2.0 and links a Model Acceptable Use Policy. Apache 2.0 allows a modified file to be redistributed with the
licence, a notice of the changes and any NOTICE file kept. The card was not read at revision ed40e7da of
`mtp.safetensors`, and the policy's text was not read. Both are checked before any retrained head is published.

**A Mac alone can run the pilot, slowly, and not its last step.** Steps 0, 3 and 4 run on the M3 Max in torch on MPS,
as `drafter_replay.py` already did. The data of step 2 can come from the Mac too: `inkverify gen` writes taps, and 200
k positions take about 1.9 h at 30 tok/s (*computed*), with 11.4 GB resident and the GPU busy. That makes a 0 $ pilot
of 4 to 6 hours of the Mac's GPU, which the operator is using. MLX is not needed. Step 5 still needs a card: the speed
figure is an L40S figure, and on the Mac a 3-row verify step cost 5.01 decode steps on 2026-12-11.

**What the full training would be.** If the pilot passes, the next part is the whole head or a merged rank-16 update
of its layers, on 1 to 5 M positions. Data costs about 4.5 $ a million positions on the L40S (section 3), so 20 to 40 $
covers 3 to 5 M positions and the training.
