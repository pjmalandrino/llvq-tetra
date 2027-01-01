# BLIND.md, candidate mechanisms from COMMON.md alone

date: Sat Dec 26 18:13:29 CET 2026 (written before opening any file other than COMMON.md)

Starting arithmetic from COMMON.md only (computed). The target excess on test is 0.457 nat, which needs an
untrained assembly Z0 of about 0.56 at 1.0 b/w, the level today's assembly reaches at 1.5 b/w (F14). So a method of
another kind must make 1.0 b/w behave like 1.5 b/w: a 1.5x bit efficiency, or remove about a quarter of Z0. F11 says
90 % of the loss is each group's own damage and only 10 % is composition, so anything that acts only on composition
is capped near 0.1 Z0 before training. F5 compresses every Z0 gain by about 1.12 + 0.18 Z0, so a Z0 gain of g is a
final gain of about g / 1.25.

Families: (i) what is stored, (ii) what is shared, (iii) where bits go in the graph, (iv) what training changes,
(v) what the error is allowed to be, (vi) the accounting, (vii) my own: corrections at the output distribution.

## B1. Frequency-weighted token table (family vi and v)
Mechanism: the token table (embedding, tied or not with the output head) is about a quarter of the parameters of a
0.6B model with a 152k vocabulary. Its rows are used in proportion to token frequency, both as inputs and as output
logits. Spend bits per row by frequency: frequent rows at 2 bits or more, the long tail at a shared low-rank code or
a cluster centroid, near zero bits. The freed bits go to the MLP neurons.
Facts: F14 (the budget counts the whole model, tables included); F2 (precision of what is kept has an optimum).
First reason to fail: the recipe may already code the table cheaply, so the freed budget is small; or the tail rows
matter as output logits (the softmax denominator), so near-zero rows add mass to wrong tokens.

## B2. Unigram de-mixing at the output, zero bits (family vii and v)
Mechanism: F13 says the compressed model's loss contains a part that is forgetting toward the unigram, and training
recovers it least. If the compressed distribution behaves like p_c = mixture of the right answer and the unigram u,
an exact inverse exists in log space: logits' = (1 + a) logits_c - a log u, with a set per context from the
entropy of p_c (one or two scalars, or a tiny table). Costs one stored unigram vector, 0.2 % of the budget.
Facts: F13 (forgetting toward unigram, least recovered); F8 (confidence of the prediction multiplies cost).
First reason to fail: forgetting may not be a mixture but a loss of context that no output-side map can restore;
the KL training on logits may already have absorbed any global temperature or bias (F4: scale differences absorbed).

## B3. Global-objective re-encoding of the lattice codes (family iv)
Mechanism: today the codes come from a local Hessian objective and only scales are trained after. F4 says scale is
absorbed and structure survives, so the remaining lever is the discrete structure. Re-encode each 24-dim word to
minimize the assembled model's loss using its gradient and a Fisher diagonal on the output side (a backward pass
on the assembled model, F6 shows this ranks in-place cost at .80 to .92). Alternate: train continuous shadow weights
under KL, then project to the nearest codeword, keep the change only where the global loss drops.
Facts: F4, F6, F9 (the direction of error matters more than its size).
First reason to fail: published (PV-tuning style); per-step gains at 2 bits are known to be modest; a Mac CPU may not
afford enough passes.

## B4. Linear bypass for the deleted neurons (family i)
Mechanism: deleting MLP neurons removes their output entirely. Their summed output, as a function of the input,
has a linear part (a SiLU gate is near linear on much of its range). Store a low-rank linear map U V^T x, fit in
closed form on calibration activations to the residual left by the deleted neurons, alongside the refit of F3.
Facts: F1 (amputation wins), F3 (closed-form refit helps).
First reason to fail: F1 says low-rank loses to whole neurons per bit; the refit already captures what is linear
through the survivors; the linear part of a gated MLP may be small.

## B5. Drop or merge whole blocks, spend their bits on the rest (family iii)
Mechanism: delete the k cheapest blocks of 28 (or merge adjacent pairs into one), and redistribute their 2k/28 of
the budget to the others, lifting them from 1.0 toward 1.0 x 28 / (28 - k) b/w.
Facts: F14 (1.5 b/w reaches the target Z0, so the slope of Z0 per bit is known from the recipe); F8 (the compressed
network damps its own errors, so losing a block may be partly absorbed).
First reason to fail: in small models each block carries unique work; dropping a block typically costs more than
0.1 nat, while 4 blocks of 28 only buy 0.17 b/w.

## B6. Shared neuron dictionary across layers (family ii and i)
Mechanism: the 86k MLP neurons of 28 blocks, each an (input vector, output vector) pair, are not independent; store
a dictionary of K atoms shared by all blocks and give each neuron a sparse code (a few atom indices and signs).
Facts: F1 (neurons are the right unit). Cross-layer sharing was tried once [58] in another form.
First reason to fail: weights of different layers are close to orthogonal in most LLMs; the sparse code needs
several atoms per neuron to reach 2-bit quality, which costs more than the 2 bits it replaces.

## B7. Output side nearly free: down-projection from a per-block shared basis (family i and ii)
Mechanism: a kept neuron costs gate, up and down columns (3 x 1024 weights). Fit the down matrix of the kept neurons
in closed form (F3) but constrained to rank r per block, so each extra kept neuron costs only its gate and up rows
plus r numbers. At equal bits, about 1.4x as many neurons survive.
Facts: F1, F3.
First reason to fail: F1 (low-rank dominated); the down matrix of an MLP is usually near full rank.

## B8. Hesitation-placed error: entropy-weighted calibration (family v)
Mechanism: F11 says errors placed where the model hesitates compose better; F8 says confidence multiplies cost by
1.5 to 1.8. Weight each calibration token in every Hessian and refit by a function of the teacher's confidence so
the encoder puts its error on tokens where the teacher is unsure anyway.
Facts: F8, F11.
First reason to fail: it is a reweighting, an increment; composition is only 10 % of the loss (F11), and F4 may
absorb most of it.

## B9. Stored per-token correction table at the output (family vii and i)
Mechanism: forgetting is context loss, so a pure unigram fix is not enough. Store a small bigram-shaped correction,
a low-rank map from the current input token's embedding to a logit bias, trained under KL after the rest. Costs
r x (vocab) if untied, or reuses the token table if tied.
Facts: F13.
First reason to fail: the bigram information is already in the original model and the compressed one; a low-rank
token-to-logit map costs table-sized bits.

## B10. Seed-generated weights (family i)
Mechanism: store each 24-dim block as a pseudo-random generator seed plus a few coefficients, so the weights are
regenerated at decode. Sub-1-bit would need very short seeds.
Facts: none of F1 to F14 directly; it is a different container.
First reason to fail: published at 3 to 4 bits with accuracy below lattices; a random basis is worse than a lattice
at equal bits by the rate-distortion argument. Ranked last.

## B11. Accounting of the first-token state and norms (family vi)
Mechanism: check what the 1.0 b/w currently spends on things that are not matrix weights (norms, first-token state,
scales, masks) and move them to the cheapest representation.
Facts: F12 (a stored first-token state exists).
First reason to fail: these are small, under 1 % of the budget.

## B12. Recursive block plus per-depth low-rank deltas (family ii, iii)
Mechanism: share one block across several depths and store only low-rank differences per depth.
Facts: F8 (self-damping).
First reason to fail: needs heavy uptraining (billions of tokens in the literature), days not hours. Ranked last.
