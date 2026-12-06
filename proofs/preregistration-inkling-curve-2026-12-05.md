# Prereg: the size ladder of Inkling 2 Mini, ours against unsloth's, 2026-12-05

Written before the first measurement. Operator's go: 2026-12-05, "go to launch measurements and make a model in
front of each size, and a graph with them and us". Cost: $0, the Mac only. Script: `ops/inkling/curve.py`.

## Question

At each file size of unsloth's ladder for `thinkingmachines/Inkling-2-Mini`, how does a file of ours of that size or
smaller agree with the native model, against theirs? The answer is one graph: top-1 agreement with the native model
on the vertical axis, file size on the horizontal one, their curve and ours.

## Measure

The harness of 2026-11-22, unchanged (`ops/inkling/evalfull.py`, journal
`docs/mesures/inkling2-mini-whole-model-2026-11-22.txt`). WikiText-2 test, windows of 2,048 tokens from token 0, the
reference forward pass of `transformers` 046bdb8cc2 in float32 on MPS. The teacher is the native model. Per window:
KL(teacher || student) on the next token, top-1 agreement, the perplexity ratio. Intervals are 95 % bootstraps over
the windows, 10,000 draws. A rival file is read by transplanting every one of its tensors into the reference forward
pass: it measures the file's weights, not llama.cpp's kernels.

The curve is read on windows 0 to 7, the 8 windows of 2026-11-22 (fingerprint `f1acc067bf1b610c`), 16,376 positions.
The teacher logits of those windows were deleted since and are computed again.

## Their rungs

`unsloth/Inkling-2-Mini-GGUF`, file sizes read on the Hub API on 2026-12-05: UD-IQ1_S 7.764 GB, UD-IQ1_M 8.024,
UD-IQ2_XXS 8.486, UD-Q2_K_XL 9.139, UD-IQ3_XXS 11.663, UD-Q3_K_XL 13.632, UD-IQ4_XS 15.734, UD-Q4_K_M 16.611,
UD-Q4_K_XL 17.630, UD-Q8_K_XL 22.867. UD-IQ2_XXS and UD-Q2_K_XL keep their rows of 2026-11-22. The eight others are
downloaded, mapped and verified by `ggufmap.py`, read whole, then deleted.

## Our rungs

No new encoding. A rung keeps the lattice experts of 2026-11-22 on some layers and the native experts, as shipped,
on the others. The native model is already a 4-bit model, so "as shipped" is its own 4-bit form: 0.653 GB a layer
against 0.260 GB in the lattice code (*computed* from the native header and the 2.037 bits of the journal).

- Below the served file: `whole` (all six attention matrices coded), `attn_int4` (the four int4 ones), `attn_lattice`
  (the two lattice ones), all with the lattice experts and the int4 g64 tables.
- `k00`: the served file.
- `k01` to `k24`: native experts on k layers, lattice on the 24 - k others, int4 g64 tables.

Which layers go back to native first is decided on other text: the lattice experts of each layer alone, 24 arms, on
windows 8 to 11, which the curve never reads. The order is by decreasing KL and is frozen in `order.json` before
the first rung is read. No rung is dropped after it is read.

Sizes. Theirs is the file on disk. Ours is 8.143 GB for the served pair of files (*measured*), plus or minus what
the changed tensors weigh in the other form (*computed*). The vision tower is in neither. Bits per parameter are
over the 26,070,385,152 parameters of the text model.

Int4 g128 experts are not a rung: the native experts are 4-bit already, and writing them again as int4 would save
0.11 GB a layer for a loss, where keeping them as shipped costs nothing.

## What is reported

Every point, with its interval. For each unsloth file, our largest rung that is not larger, and the paired
difference by window in KL and in top-1. The graph shows every measured point of both. Only `k00` is a file that is
sealed and served today; every other rung of ours is a configuration read in the reference forward pass, and the
report says so on the graph.

## Controls

- C1: the teacher logits computed again reproduce the 8 recorded NLLs of 2026-11-21 exactly.
- C2: `k00` reproduces the 8 rows of the served file of 2026-11-22 exactly (KL, top-1, NLL).
- C3: the native arm reads KL 0 and top-1 100 % on window 8.
- The 24 single-layer arms are the non-blindness check of the new windows: each must read a KL above zero.

A control that fails stops the run.

## What I expect, written before reading

From the journal of 2026-11-22: level with unsloth near 8 GB, and slightly under their curve above 9 GB, because a
layer given back to native buys 0.019 to 0.026 KL a GB where their ladder moved by 0.0285 between its two files
read. Below 8 GB their two smallest files have never been read whole here.
