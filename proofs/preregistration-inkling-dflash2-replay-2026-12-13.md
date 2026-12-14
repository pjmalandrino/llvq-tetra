# Prereg: does the public DFlash2 drafter accept more tokens a pass than Inkling 2 Mini's own head, on our sealed file? (2026-12-13)

Status: timestamped on 2026-12-13 before the first run on real taps (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, on the M3 Max (64 GB). No model load of the target: the replay reads taps already written by the served
model on 2026-12-11. About 30 minutes of CPU (*estimated*: about 13 GFLOP an anchor for DFlash2, 6,393 anchors, torch
on the CPU with 4 threads under `nice -n 10`). The CPU is chosen over MPS because another agent measures on the GPU.
Hard stops: more than 24 GB resident (the script is watched), or more than 3 hours.
Measured code: `ops/inkling/dflash2_replay.py` (written after this prereg, committed before the first run on real
taps; the journal names its commit) and `ops/inkling/drafter_replay.py` (unchanged).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-dflash2-replay-2026-12-13-ECARTS.md`.

## Why

A port of DFlash2 into the engine is a large piece of work (a new drafter, its selector, its cache). It is worth
starting only if DFlash2 drafts better for our target than the head we already serve. The publisher measured
DFlash2 against the head's architecture on the NVFP4 target at T = 1.0: acceptance length 4.96 against 3.52 on GSM8K,
4.80 against 3.66 on HumanEval, 3.90 against 2.95 on MT-Bench. Our target is the sealed LLVQ_S file at about 2.47
b/param, whose hidden states differ from the native model's. Both drafters read the same four target features, so the
same taps feed both.

## Objects

- Head: `thinkingmachines/Inkling-2-Mini` `mtp.safetensors` at ed40e7da, sha256 7c3b6513..., replayed by
  `drafter_replay.Drafter` exactly as on 2026-12-11.
- DFlash2: `incoai/Inkling-2-Mini-DFlash2` at revision 4f9088ea66c2, `model.safetensors` sha256 217980ab... (equal to
  the LFS hash the Hub lists), 494,983,424 BF16 parameters, Apache-2.0, in `~/llvq-inkling-mini/dflash2-4f9088ea/`.
  Implemented in `ops/inkling/dflash2_replay.py`, written for this test from the MIT reference `z-lab/dflash`
  `dflash/model.py` (commit 1a3834c3) and, for the Inkling settings, from the publisher's `sglang_inkling_dflash2.py`
  and SGLang's Apache-2.0 `srt/models/dflash.py` (read, not run).
- Taps and tokens: `~/llvq-inkling-mini/mtp-ed40e7da/work/gen.json` (4ffd742d...), `taps.f32` (95622baf...),
  `unembed.f32` (a02ce003...): 18 greedy generations of the served LLVQ_S file on Metal, at most 400 new tokens,
  chat MT-Bench 081 to 086, code MT-Bench 121 to 125, reasoning GSM8K test 0 to 6. Their taps are the inputs of layer
  visits 5, 23, 41 and the final normed state (SGLang captures the same set for both drafters: "Both drafts use native
  post-residual visit features and final norm"), plus the normed int4 embedding of each token.
- The mask token's embedding (id 200056): row 200056 of the sealed int4 g64 embedding table
  (`tables/embed.q4g64.llvqraw` of the served file), normed by `model.llm.embed_norm.weight`, as SGLang's Inkling
  `get_input_embeddings` does (`embed_norm(embed_tokens(ids))`).
- The selector reads the target's output table as served (`unembed.f32`, the int4 g64 table decoded, 200,058 rows:
  the valid vocabulary of the publisher's patch). `selector_softcap_mode` is `after_correction`: the top 16 are taken on
  the raw logits and the score is softcapped after the bilinear term, so the greedy path is the argmax of raw unary
  plus bilinear term.

## Quantity

Greedy, lossless verification against the served model's plain tokens: a draft counts while it equals the token the
served model generated at that position. Both drafters run on every generated position as an anchor, with the context
of every committed position before it.

- **Primary, L(u)**: tokens a pass of the walk at K = 7 drafts (accept a, emit a + 1, the next anchor is the token
  after), pooled per usage u, as `drafter_replay.walk` defines it. This is the publisher's "acceptance length".
- **Ratio R(u) = L_DFlash2(u) / L_head(u)**, point estimate pooled per usage; interval by a paired percentile
  bootstrap over generations (2,000 resamples, seed 0).
- Per-depth acceptance at K = 7: for depth s = 1..7, the share of anchors whose draft s equals the token among anchors
  whose drafts 1..s-1 all did. Depth 1 is the first-token acceptance.
- Secondary: L at K = 1..7; the six held-out prompts (`spec-prompts-heldout-2026-12-12.json`) apart from the twelve
  others; thinking and text parts apart.
- Edit is not in the decision. The TypeScript edit prompt (`edit-ts-lru`) has no taps; capturing them loads the full
  model on Metal. It is run only if the GPU is free during this session, through `inkverify gen` from an existing
  binary; otherwise it is reported as not done.

## Estimated speed (*estimated*, not measured)

tok/s = 72 x L / (R8 + d / 13.9 ms), with R8 = 2.35 plain steps (a pass of 8 rows, L40S base, from
`inkling-tree-replay-2026-12-12.txt` section 2) and d the drafting time of one pass. Head: d = 2.5 + 0.615 x 6 =
6.19 ms at 7 drafts (linear from the 1- and 5-draft medians of the same table). DFlash2 has no measured cost on any
card. Two values are given: d = 3.8 ms (its 5 layers read 1.41 times the bytes of the head's 3, so the head's fixed
part of 1.885 ms is scaled by 5/3, plus one table product of 0.615 ms) and d = 6.19 ms (the head's own). The head's
row is put beside its measured server and `inkrun` figures so the formula's error is visible.

## Controls (read before the numbers)

- **C1, the head reproduces 2026-12-11.** The head's replay on the CPU gives, per generation, the same
  `first_draft_hits` as `accept.json` of 2026-12-11 (branch `recherche/inkling-brouillon-2026-12-11`), and L at K = 7
  within 1 % of 3.616 / 3.140 / 2.194 per usage. A difference of at most 2 hits on a generation (near-ties between
  MPS and CPU arithmetic) is reported as a deviation, not a failure; a larger one stops the test.
- **C2, DFlash2 equals the MIT reference.** The reference `DFlash2DraftModel` (z-lab `dflash/model.py` at 1a3834c3,
  imported from a clone outside the repository, transformers at 046bdb8cc2 as `draft_mismatch.py` pins it) and my
  module load the same downloaded weights in f32 on the CPU. On 4 fake sequences (seeded random taps for 37 to 300
  context positions, random normed anchor and the mask embedding), the backbone's 8 output rows agree within 1e-3
  relative max error, and the selector's 7-token path is identical in the reference's own `before_correction` mode on
  the real output table. The `after_correction` mode the Inkling config asks for is not in the MIT reference; it is
  checked against SGLang's formula by reading, and by a unit test that it changes only the softcap's place.
- **C3, the mask embedding path.** My normed int4 embedding of every token in the 18 sequences equals the taps'
  fifth slot within 1e-5 absolute, so row 200056 is built by the path the served model uses.
- **C4, a drafter that cannot read reads near zero.** DFlash2 with the taps rolled by one position (each anchor sees
  features shifted by one) or with a wrong tap order is run on one reasoning generation; its first-token acceptance
  must fall well below the correct wiring's. This guards against a tap order that happens to work.

## Decision rule (written before any run on real taps)

- **GO** for the port if R(reasoning) >= 1.20 and R(code) >= 1.20 and R(chat) >= 1.00, on the point estimates.
- **NO-GO** otherwise.
- In between: a GO whose paired interval for reasoning or code reaches below 1.20, or for chat below 1.00, is a
  fragile GO: the port's first stage must re-read acceptance on a larger held-out set before any kernel work. A NO-GO
  with R between 1.10 and 1.20 on both reasoning and code means the acceptance gain alone does not pay a port; only a
  cheaper drafting pass than the head's could, and the estimated tok/s line says by how much.
- If C1, C2 or C3 fails, no verdict is given.

## Prediction (signed before the run)

- R(reasoning) about 1.30 (range 1.10 to 1.50), R(code) about 1.25 (1.05 to 1.45), R(chat) about 1.25 (1.00 to
  1.45). The publisher's ratios are 1.41, 1.31 and 1.32. Greedy verification lifts both drafters; the compressed
  target's features hurt both, and DFlash2, which drafts the whole block from them in parallel, may lose a little more
  of its lead than the head, whose recurrent walk corrects step by step.
- L_DFlash2 about 4.6 on reasoning, 3.9 on code, 2.7 on chat.
- First-token acceptance of DFlash2 within 5 points of the head's (0.835, 0.787, 0.610); its gain sits at depths 3
  to 7, where the head decays.
- Probability of GO: 0.55.
