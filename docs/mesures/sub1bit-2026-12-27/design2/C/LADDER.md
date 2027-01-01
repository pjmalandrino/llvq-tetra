# LADDER: published WikiText-2 perplexities of small models under 2 bits (read 2026-12-26)

All numbers *reported* by their source unless labelled. "Ratio" = compressed / FP perplexity, *computed* by me. Bits:
"proj" means the projection weights only (embedding and head excluded), which is the accounting of every sub-1-bit
paper below and of the chantier's 0.9834 b/w. None of them accounts the whole model. Training: what the paper states.

## Qwen3-0.6B-Base, WikiText-2 test, FP 12.66 (the chantier's bench)

| method | bits (proj) | ppl | ratio | training | source |
|---|---|---|---|---|---|
| target "under 20" | ~1.0 | 20.0 | 1.58 | | operator |
| ShamAN-Q | 0.973 | 22.96 | 1.81 | PTQ: 3 stages x 8 epochs x 128 windows a block + scale KD, 1 h 59 A100 | 2609.38521 t.1 |
| **chantier, estimated at equal steps** | 0.983 | 22.8 (21.4-23.9) | 1.80 | ~8,000 steps a block (estimate) | FINDINGS 77, COMMON |
| **chantier, measured** | 0.983 | 26.19 | 2.07 | 896 steps a block + 2,048 global steps, one seed | FINDINGS 77 |
| NanoQuant (paper) | 1.0 | 27.56 | 2.18 | as ShamAN-Q, 1 h 12 | 2602.06694 t.2 |
| ShamAN-Q | 0.773 | 27.51 | 2.17 | same | 2609.38521 |
| NanoQuant (rerun by ShamAN-Q) | 1.0 | 29.21 | 2.31 | same | 2609.38521 |
| NanoQuant | 0.8 | 33.79 | 2.67 | same | 2602.06694 |
| ShamAN-Q | 0.527 | 38.80 | 3.06 | same | 2609.38521 |
| NanoQuant | 0.55 | 52.94 | 4.18 | same | 2602.06694 |
| QTEA (ternary + sparse FP8) | 1.7 | 63.58 | 5.0 | PTQ, GPTQ-style | 2609.00224 |

Qwen3-0.6B under another protocol (FP reference 20.95, full test split, embeddings frozen and not stated as counted):
LittleBit reimplementation with a sink-aware KL + hidden-MSE loss, 0.55 b/w: 36.43 (ratio 1.74) after ~107 M tokens,
30.64 (1.46) after ~1 B tokens (GitHub README, not a paper). The ratio is the only comparable quantity.

## Other small models, under or near 1 bit

| model (FP) | method | bits | ppl | ratio | training |
|---|---|---|---|---|---|
| Qwen3-1.7B-Base (9.39) | ShamAN-Q | 0.986 / 0.783 / 0.535 | 16.72 / 18.84 / 25.63 | 1.78 / 2.01 / 2.73 | PTQ |
| same | NanoQuant | 1.0 / 0.8 / 0.55 | 19.21 / 25.31 / 33.74 | 2.05 / 2.70 / 3.59 | PTQ |
| Llama-3.2-1B (9.74) | NanoQuant | 1.0 / 0.55 | 25.59 / 49.01 | 2.63 / 5.03 | PTQ (1.0 row seen in the earlier note; 0.55 read) |
| Gemma-3-1B (10.60) | NanoQuant | 0.55 | 78.22 | 7.4 | PTQ |
| OPT-1.3B (14.62) | LittleBit | 1.0 / 0.8 / 0.55 / 0.3 / 0.1 | 20.33 / 21.32 / 23.35 / 28.30 / 53.76 | 1.39 / 1.46 / 1.60 / 1.94 / 3.68 | QAT, ~200 M tokens |
| OPT-1.3B | OneBit / BinaryMoS | ~1.0 | 20.27 / 18.09 | 1.39 / 1.24 | QAT (OneBit: 132 k x 2,048 tokens, 50 epochs) |
| FBI-LLM 1.3B (binary from scratch, 14.41) | BTC-LLM codebook | 0.8 / 0.5 | 18.23 / 20.91 | 1.27 / 1.45 | binary pretraining, then PTQ |
| MobileLLM-600M (~9.0) | ParetoQ ternary | 1.58 | ~11.4 | ~1.27 | QAT from scratch-scale budget (not verified) |

Larger references for the "which ingredient" question (ratio only): Llama-2-7B NanoQuant 1.0 b/w 10.34 (1.89) with
0.26 M tokens, 8.85 (1.62) with 2.1 M tokens; DBW 1.0 b/w 12.62 (2.31) and 0.5 b/w 22.89 (4.18); GLVQ 1.0 b/w 7.83 (1.43);
PV-Tuning 1.02 b/w 8.28 (1.51); BTC-LLM 0.8 b/w 6.60 (1.21).

## Where the chantier sits
- Measured, 26.19: between ShamAN-Q (22.96) and NanoQuant (27.56), with about one ninth of their block steps.
- Estimated, 22.8: level with ShamAN-Q. In excess loss over FP: 0.59 nat for both, 0.78 for NanoQuant [127].
- Under 20 needs ratio 1.58, excess 0.457 nat. No PTQ paper reaches that ratio on a model under 2 B at ~1 b/w.
  Only QAT with 10⁸ to 10⁹ tokens does: LittleBit on OPT-1.3B (1.39 at 1.0 b/w) and its reimplementation on Qwen3-0.6B
  (1.46 at 0.55 b/w, 1 B tokens). The 1.7B under ShamAN-Q sits at 1.78: model size does not rescue PTQ here either.

## What the leaders do that the chantier does not (ingredient, gain in the source)

| ingredient | who | measured gain in the source | in the chantier |
|---|---|---|---|
| 9 x more block steps (8 epochs x 128 windows x 3 stages) | NanoQuant, ShamAN-Q | not ablated; chantier's own curve: 0.82 of excess per 4x [62] | 896 steps; estimate 22.8 at equal steps |
| full-precision tuning of the block before coding ("TuneFP"), repeated between groups | NanoQuant, ShamAN-Q | Qwen3-8B: 206 -> 15.07 with init (t.6); one round per group instead of 7: +0.28 ppl on a screen | yes: still-float matrices trained after each stage (pipeline) |
| STE refinement of the codes themselves | NanoQuant, LittleBit | Qwen3-8B: 15.07 -> 13.58 with both (t.6) | no; codes frozen after the coder; ceiling of code refinement measured 0.096 nat [38] |
| dense two-sided Kronecker metric, KL-fitted, tempered p = 1/2 | ShamAN-Q | 1.7B: 19.21 -> 16.72 (-0.14 nat), tempering alone -0.095 nat (t.4) | partly: derived metric for q, k, v [29]; no tempering, no output-side metric for neurons |
| non-uniform rank allocation at bit parity (probes x depth prior, last block 1.8x) | ShamAN-Q | 0.6B: -2.5 ppl against uniform (about -0.10 nat) | no: same count in every block (D1 of the first design pass) |
| more calibration windows in the block stage | NanoQuant D.1 | Llama-2-7B: 128 -> 512 windows -0.125 nat; Qwen3-4B 0.26 -> 1.05 M tokens -0.12 nat | 128 windows; block stage overfits them, 0.23 nat gap [60, 63] |
| hidden-state MSE beside KL | LittleBit, OneBit | OneBit Llama-7B: 13.48 -> 10.19 (-0.28 nat) in full QAT; ShamAN-Q: within noise with scales only | block MSE yes; global stage KL only |
| QAT of all latent weights, 10⁸-10⁹ tokens | LittleBit, OneBit, DBF | ratio 1.39 to 1.46 on 0.6B-1.3B | no (small-means frame) |

What the chantier does that none of the leaders do: whole-neuron deletion with a closed-form refit and a 2-bit lattice
word (F1, F3), the derived first-token handling with a stored state [70], and the zero-step level law (F5).
