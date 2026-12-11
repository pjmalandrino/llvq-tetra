# Prereg: how many tokens a pass Inkling 2 Mini's own block drafter gets accepted by the served model, on the Mac (2026-12-11)

Written before the first acceptance measurement. Not edited after its timestamp; deviations go in `-ECARTS.md`
beside it. Companion of `preregistration-inkling-verify-mac-2026-12-11.md` (the k-row verify cost and the expert
union), whose verify reading enters the gate below.

## Question

The checkpoint `thinkingmachines/Inkling-2-Mini` at revision ed40e7da ships `mtp.safetensors` (635,801,416 bytes,
sha256 7c3b6513...a1d2, 317,897,872 BF16 parameters), downloaded on the operator's go of 2026-12-11 into
`~/llvq-inkling-mini/mtp-ed40e7da/` and checked against that sha256. It is a block drafter: 3 layers over a block of
8 positions (the anchor token, then 7 mask tokens), fed by four hidden states of the target (the inputs of layer
visits 5, 23 and 41 and the final normed state), then a rank-256 recurrent head that turns block row s into draft
token s through the target's output table. With the served LLVQ_S model as verifier, how many tokens does a pass
emit, for chains of K = 1 to 7 drafted tokens?

## Object and method

Verifier: the served LLVQ_S file (`~/.llvq/models/sha256-1e9314db.../inkling.json`) loaded as `llvq serve` loads it
on Metal, through `inkverify gen` (`llvq-runtime/src/bin/inkverify.rs`). It generates greedily (one-row steps, the
template's default effort 0.9, at most 400 new tokens a prompt, prompts in file order until 2,000 generated positions
a kind), and writes for every position it reads (prompt and generated) the four taps and the normed embedding of the
token read, f32. The taps are the compressed model's: the drafter runs on what the engine has.

Kinds, the same generations as the expert union of the companion prereg: chat (MT-Bench first turns, categories
writing, roleplay, humanities, stem, `ops/data/spec-chat-mtbench-v1.jsonl`), code (its coding category), reasoning
(GSM8K rows of `ops/data/spec-gsm8k-200.jsonl`, the model's thinking and its answer).

Drafter: offline replay in `ops/inkling/drafter_replay.py` (torch on Metal, f32 arithmetic on the BF16 weights).
The anchor's embedding is the served int4 embedding row the engine read; the argmax of each draft step is over the
served int4 g64 output table decoded to f32 (`inkverify head`). Chain only, no tree.

Acceptance: greedy and lossless. A draft token is accepted while it equals the token the served model generated at
that position given the accepted prefix. Because the generation is greedy, the prefix of every pass is the
generation itself, so one replay over the saved taps gives every pass exactly. For each K the replay walks the
passes from the first generated position: accept a, emit a + 1, the next anchor is the token emitted last. Tokens
per pass = emitted tokens over passes, pooled by kind, with a bootstrap 95 % interval over generations (2,000
resamples). Also given: the mean accepted drafts over every generated position taken as an anchor, and the thinking
and text parts apart. A last pass that runs past the end of a generation is counted with the tokens it has.

Drafter cost: the drafter's own pass (block, then K recurrent steps with the dense f16 head) timed in torch on Metal
with a held context of 500 and 4,000 positions, K = 3 and 7, median of 7 rounds after one warm-up. This is a torch
implementation, not an engine kernel: it bounds the cost from above. The journal also computes the bytes one pass
reads with the int4 head.

Projection (*computed*): speedup(K) = tokens per pass (K) / (c(K + 1) + drafter pass in decode steps), with c(k) the
k-row verify cost of the companion reading (a pass reads the anchor and K drafts, K + 1 rows), at the 500-token
context. The journal also states which verify cost c(K + 1) would reach x1.2 and x1.5 at each K.

## Gate and decision rule

The draft route is WORTH BUILDING if tokens per pass on reasoning text, at its best K, is at least 2.0 AND a 3-row
verify step costs at most 1.5 decode steps (median c(3) of the companion reading at 500 and at 4,000 positions).
Otherwise it is NOT, on this evidence, and the journal says which of the two failed.

Machine rules as the companion prereg. If implementing the drafter replay exceeds about 4 hours of work, the lot stops
and the journal says where it stands.

## Signed predictions (the main session, 2026-12-11; copied as given)

Tokens per pass (accepted + 1) at the best block length:
- chat 1.7 to 2.5;
- reasoning 2.0 to 3.2;
- code 2.2 to 3.6.

The drafter's own pass costs 0.15 to 0.5 of a decode step on Metal.
