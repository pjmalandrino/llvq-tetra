# Prereg: what a k-row verify step costs Inkling 2 Mini on the Mac, and how many experts k positions route to (2026-12-11)

Written before the first measurement of this lot. Not edited after its timestamp; deviations go in `-ECARTS.md`
beside it.

## Question

Inkling 2 Mini's checkpoint ships a block drafter (`mtp.safetensors`, 317.9 M parameters, 3 layers, a block of 8
positions, so up to 7 drafted tokens a pass). It is not on this Mac and is not downloaded in this lot. Two readings
need no drafter and decide whether a draft route can pay at all on this Mac:

- V. With the engine as it is, what does one step that reads k rows cost against a one-row decode step, for k = 2
  to 8, after a held context of about 500 and about 4,000 tokens?
- U. Over text the served model generates, how many distinct experts does one layer visit route k consecutive
  positions to, for k = 1 to 8, against 8 for one position?

## Object

The served LLVQ_S file of Inkling 2 Mini on this Mac: `~/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3/inkling.json`,
loaded through the runtime's own load (`llvq-runtime/src/inkling.rs`, `load_model`): Metal, the fused stack, the
int4 embedding and head tables, 24 resident layers, the long-prompt settings of Metal (pieces of 512, scores in
chunks, bounded sliding slots). Release build with `--features metal` of a measurement-only binary `inkverify`
(crate `llvq-runtime`), off the served path: nothing the server runs changes.

## Method

Machine. M3 Max, 64 GB. Every model load goes through `~/.llvq-guard/heavy.sh` (nice, `LLVQ_THREADS` 6), one heavy
job at a time, after `uptime` and `memory_pressure -Q`; a load above 6 or free memory under 30 % waits.

V, verify cost. The context is the first N ids of `docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json`
(WikiText-2, sha256 776675c5...), N = 500 and N = 4,000, read through the served prompt path. The model then
decodes its 8 greedy tokens g0..g7 by one-row steps, and the cache is rolled back to the end of the context
(`InklingCache::mark`, `rollback`). Arms, each one call on the held context followed by a rollback:
- `d1`: the served one-row decode step (fused glue), fed g0, logits of its row.
- `vK`, K = 2..8: the prompt path fed g0..g(K-1) in one call, logits of every row, the argmax of each row read on
  the host. This is the verify pass the engine has today (`forward_chunked`).
- `c1`: the prompt path fed g0 alone, the fused glue switched off for the call: it splits `vK - d1` into the cost of
  leaving the fused one-row path and the cost of the extra rows.
Every call ends on reading its result to the host. One warm-up round is discarded, then 7 rounds; in a round each arm
is called 3 times in a row and keeps its median, and the arm order rotates by one each round. The figure of an arm is
c(K) = its median over the d1 median of the same round; the journal gives the median of the 7 round ratios and their
range [min, max], and the absolute medians in ms. After the rounds, one pass of `d1`, `c1`, `v3` and `v8` with the
phase clock (`inkling::layers::phases`, device drained at every boundary) splits each into embedding, attention
products, scores, MoE, norms and gates, head, read-back.

U, expert union. Greedy generation by the same loaded model (one-row steps, routing of every visit recorded), effort
the template's default (0.9, what the server uses when a request names none), at most 400 new tokens a prompt,
prompts in file order until 2,000 generated positions a kind or the end of the set:
- chat: the MT-Bench first turns of `ops/data/spec-chat-mtbench-v1.jsonl` in the categories writing, roleplay,
  humanities and stem;
- code: the same file's coding category;
- reasoning: the GSM8K rows of `ops/data/spec-gsm8k-200.jsonl`.
For each generation, each of the 48 visits and each window of k consecutive generated positions, the number of
distinct experts the window routes to. The journal gives, by kind and k, the mean over windows and visits with a
bootstrap 95 % interval over prompts (2,000 resamples), the 10th, 50th and 90th percentiles over windows and visits,
and the mean by visit. The thinking and text parts of each generation are also reported apart. The generated ids are
kept for the acceptance reading of the drafter, if it comes.

## Gate and decision rule

V gives the gate. A 3-row verify step is CHEAP ENOUGH if the median c(3) is at most 1.5 at N = 500 and at N =
4,000. If it is at most 1.5 at one length only, the journal says at which. Otherwise it is NOT cheap enough on this
evidence, and the journal gives c(3) and c(8) with their ranges and names the phase whose time grows most from `d1`
to `v3` in the phase split.

U carries no gate; it is read against the predictions below and feeds the cost model of the draft route.

Stop rules. The sentinel's critical alert, a load or memory alert, or free disk under 60 GiB stops the lot. If a
step cannot be done in about 4 hours of work, the lot stops there and the journal says what blocks.

## Signed predictions (the main session, 2026-12-11; copied as given)

- A 3-row verify step on Metal costs 1.5 to 2.5 decode steps.
- An 8-row step costs 3 to 6 decode steps.
- Distinct experts per layer over 3 consecutive positions: 14 to 20.
- Distinct experts per layer over 8 consecutive positions: 28 to 45.
