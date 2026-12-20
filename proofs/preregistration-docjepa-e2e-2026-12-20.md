# Prereg DOCJEPA-E: does the JEPA loss help once the encoder is trained with the predictor? (2026-12-20)

Status: **draft until stamped.** The operator stamps this file on the Mac (`ots stamp`) before the first full run;
`ops/docjepa/run-mac.sh` refuses to start without the `.ots`. Once stamped this file is no longer edited, and a
deviation is written in `preregistration-docjepa-e2e-2026-12-20-ECARTS.md`.
Origin: research side branch, off the served LLM path. It follows the exploratory run DOCJEPA-M of the same day
(`docs/mesures/docjepa-match-2026-12-20.json`), whose prereg draft was never stamped. Operator go, 2026-12-20: write
what the run needs, the operator launches it on the Mac.
Cost: **$0.** Mac only, no HF job, no card. Duration *estimated* 4 to 12 h, never measured on a Mac (§7).

## 1. Question

On Docling Studio's section-ranking bench, with the same encoder and the same data, does training encoder and
predictor under a latent prediction loss (JEPA) put the right section first more often than training them under a
retrieval loss?

DOCJEPA-M answered for a frozen encoder: no established difference, JEPA 2.1 points under the retrieval loss,
interval [-5.0, +0.9] (*measured*, exploratory). The operator's objection was that a predictor over frozen vectors is
not a trained JEPA. This run removes that limit and nothing else.

## 2. Bench and scoring

The bench is `experiments/laya-nav-test/finetune/` of `scub-france/docling-studio` at `955515f7`: Qasper, 2,098
train, 888 validation and 1,309 test questions, each with the sections of its paper and a relevance per section.
The scoring rule is the branch's `shared.attempts`: sections are opened by decreasing score, and the measures are the
share of questions whose first relevant section is found within 1, 3 and 5 openings. The headline is first try.

## 3. Arms

All arms use `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243`, mean-pooled and normalised. A text
is its first window of 254 tokens. The predictor is the one of DOCJEPA-M (4 layers, width 384, 7.7 M parameters): one
token for the question and one per section, the answer `z` read at token 0.

| arm | trained | loss | score of section i |
|---|---|---|---|
| `cos` | nothing | none | `cos(q, c_i)` |
| `frozen` | predictor | `1 - cos(z, y)`, y the evidence vector | `cos(z, c_i)` |
| `bi` | encoder | cross-entropy over the paper's sections, temperature 0.05 | `cos(q, c_i)` |
| `ctr` | encoder and predictor | same cross-entropy | `cos(z, c_i)` |
| `jepa` | encoder and predictor | `1 - cos(z, y)`, y the evidence through the target encoder | `cos(z, target(c_i))` |

The target encoder of `jepa` starts as a copy of the encoder, follows it by moving average (0.99 a step) and takes
no gradient. The rankers the branch measured come from its stored per-question rows, so every difference is paired:
BM25 32.7 %, Granite as published 45.1 %, Laya as published 41.8 %, Laya fine-tuned 59.6 %.

Fixed in `ops/docjepa/e2e.py`: AdamW, weight decay 0.01, batch 8 questions, predictor learning rate 3e-4, gradient
norm clipped at 1, at most 10 epochs, stop after 3 epochs without a better validation first try, the best epoch
kept. The encoder's learning rate is chosen in {1e-5, 3e-5} on validation with seed 0, then seeds 0, 1, 2 run at
that rate. The test rows of every training are written to disk; only the rate chosen on validation is reported.

## 4. Controls, read before any result

1. The rebuilt questions, passages and relevance are identical to the branch's files (the script asserts it).
2. BM25 recomputed gives the branch's stored rows, question for question (the script asserts it).
3. Collapse: the mean cosine between candidate section vectors is logged every epoch. `cos` gives its starting
   value. An arm whose value ends above 0.9 is reported as collapsed, not as a ranking result.
4. `frozen` is expected near the 42.9 % of DOCJEPA-M. It is not a gate: its sections are one window, not the mean
   of all windows.

## 5. Decision

Differences are first-try hit rates in points, paired by question, 95 % interval from 2,000 resamples of the
questions on seed 0. A verdict K1 or K3 also needs the same sign on all three seeds.

Table K, the JEPA question: `jepa` minus the better of `bi` and `ctr` on validation.

| row | condition | reading |
|---|---|---|
| K1 | interval above 0 | the JEPA loss helps here; pretraining on unlabelled documents is worth costing |
| K2 | interval contains 0 | no established effect; this run gives no reason to pay for pretraining |
| K3 | interval below 0 | the JEPA loss hurts here; the lead is closed on this bench |

Table M, the product question: `jepa` minus Laya fine-tuned (stored rows).

| row | condition | reading |
|---|---|---|
| M1 | lower bound above -5 | on a par; a candidate ranker for Docling Studio if it is faster |
| M2 | otherwise | not a ranker candidate |

The time a question takes (question encoded, predictor, scores, sections encoded beforehand) is reported as a
median on the Mac. It is comparable with the branch's Mac timings only on the same machine.

## 6. Signed predictions

Written before any full run, by the session that wrote the script. First try on test, median of three seeds.

| quantity | prediction | range |
|---|---|---|
| `cos` | 36 % | [30, 42] |
| `frozen` | 42 % | [37, 46] |
| `bi` | 50 % | [43, 57] |
| `ctr` | 50 % | [42, 57] |
| `jepa` | 46 % | [36, 55] |
| `jepa` minus better of `bi`, `ctr` | -4 | [-10, +3] |
| `jepa` minus Laya fine-tuned | -13 | [-23, -4] |

Predicted rows: K2 or K3, and M2.

## 7. What is known before the run

The script was run once on a Linux CPU with `--smoke` (48 train, 40 validation and 40 test questions, one epoch):
the four arms train and score and the controls pass. Its numbers are not results. On that CPU a step of an
encoder-training arm took about 12 s (*measured*, one run), which is why the run goes to the Mac's GPU. No step time
has been measured on a Mac: read the `seconds` field of the first epoch to project the whole run. MPS is not
bit-reproducible, so a seed fixes the data order and the initial weights, not the result to the last digit.

## 8. Limits

One corpus, one small encoder, 2,098 training questions. The fine-tuned Granite of Docling Studio's design note 462
(63.0 %) is not in this run: its weights were not found, so Laya fine-tuned is the reference. The rerankers read
400 characters of a section, these arms up to 254 tokens. A result here says nothing of a JEPA pretrained on
unlabelled documents, which is the step this run decides whether to cost.
