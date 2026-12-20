# Prereg DOCJEPA-M: does a JEPA predictor rank the sections of a document as well as Docling Studio's reranker? (2026-12-20)

Status: **draft, not timestamped.** Nothing below has been measured. Two operator decisions block the timestamp
(§12). Once timestamped this file is no longer edited, and a deviation is written in
`preregistration-docjepa-match-2026-12-20-ECARTS.md`.
Origin: a research side branch, off the served LLM path, like LEWM. The operator asked on 2026-12-19 for a way to
use a JEPA in document reading, then on 2026-12-20 for the simplest test: "le jepa devrait aider à deviner les
sections, on pourrait le mettre en concurrence avec ce qu'on a fait avec le reranker". Operator go, 2026-12-20:
"Go", to the question set and the measurement protocol. No run is authorised by that go.
Cost: **$0.** Mac only, no HF job, no card. Duration *estimated* under 3 h, never measured (§10).

## 1. Question

Given a question and the sections of one document, does a small predictor over section vectors computed once put the
section that holds the answer first as often as a cross-encoder that reads the question with each section?

The question has two halves, and the second is the one the operator asked. The first is the match: the JEPA arm
against the rankers Docling Studio ships. The second is whether the JEPA objective is what helps, which only a
control with the same network and the same inputs under a retrieval loss can say. Without that control a win reads
"a trained ranker over vectors works", which DocHopper showed in 2021 ([arXiv 2106.00200](https://arxiv.org/abs/2106.00200)).

**Scope.** One corpus (Qasper, English scientific papers, text from the papers' sources), one embedder, ranking
only. No answer is generated, so no LLM runs. Sets of sections, stopping, the hierarchy and Docling-parsed PDFs are
out of this prereg. They come after it, on its result.

## 2. What exists already

Docling Studio ranks sections behind one port, `SectionRanker.rank(question, passages)`, one score per passage
(`document-parser/domain/ports.py:918` at `scub-france/docling-studio@418a173`). Each passage is the section's
breadcrumb, a colon, and the first 400 characters of its text (`domain/ask_sections.py:41`, `build_passage`).

Its design note gives the numbers this prereg starts from (`docs/design/462-ask-local-chat.md` §5, same commit,
Qasper test, one seed for Granite, from the private work `experiments/qwen-nav-test`, which this session cannot
read):

| ranker | first try | within 5 |
|---|---|---|
| Granite reranker r2, fine-tuned with a null logit (`GRN-s0`, 150 M) | 63.0 % | 93.0 % |
| Qwen3-Reranker-0.6B, fine-tuned with a null logit | 65.2 % | 92.6 % |
| Granite reranker r2, as published | 45.1 % | 82.8 % |
| BM25 | 32.7 % | not given |

The same note gives about 70 ms per question on a Mac for the fine-tuned Granite, 140 ms above 20 sections. These
are the note's numbers, not ours.

The bench behind the two published rows is on the branch `experiment/laya-nav-test` of Docling Studio, in
`experiments/laya-nav-test/finetune/` at `955515f` (found on 2026-12-20). Its stored reports give, on 1,309 test
questions (`results/zero-shot.json`, `results/qasper-v1.json`, run on 2026-09-25):

| ranker | within 1 | within 3 | within 5 |
|---|---|---|---|
| random order, computed | 12.1 % | 33.2 % | 51.0 % |
| BM25 | 32.7 % | 59.0 % | 71.3 % |
| Granite reranker r2, as published | 45.1 % | 70.7 % | 82.7 % |
| Laya, as published (421 M) | 41.8 % | 68.3 % | 81.2 % |
| Laya, fine-tuned on Qasper train (`qasper-v1`) | 59.6 % | 82.1 % | 89.2 % |

BM25 and the published Granite agree with the note to the decimal on first try, so this is the note's bench for
those rows. The two fine-tuned rerankers of the note, `GRN-s0` and the Qwen one, are in no branch of the six
repositories this session can list, and not among the operator's public models on the Hub.

That directory holds the builder (`build_qasper.py`), the scorer (`evaluate.py`, per-question rows) and the
training script of the Laya row (`train.py`, about 1 h 15 on an M3 Max by its README). This prereg uses the builder
and the scorer as they are.

## 3. The bench

Qasper as `build_qasper.py` of the branch builds it, from the Hub's Parquet conversion of `allenai/qasper`, with its
own train, validation and test splits, which are split by paper. Its README gives 888, 281 and 416 papers, and
2,098, 888 and 1,309 questions kept.

- **Candidates.** One per `section_name`, the breadcrumb read from the `:::` separators of the name, the passage
  `Section › Subsection: <first 400 characters>`. A paper has about 15 sections.
- **Gold.** The sections an evidence paragraph of any annotator falls in. The builder maps 96 % of the text
  evidence to a section and ignores the rest.
- **Questions kept.** Evidence that cites a figure or a table is skipped, and a question every annotator marks
  unanswerable is dropped.
- **Metrics.** Found within 1, 3 and 5 openings, as the branch's scorer reports them. "First try" below is within 1.
  Five is Studio's `max_reads`.

## 4. The arms

| arm | what it is | trained here | reads of the section |
|---|---|---|---|
| `bm25` | Studio's `LexicalRanker`, its own code | no | breadcrumb + 400 characters |
| `granite` | `ibm-granite/granite-embedding-reranker-english-r2@d09d3d69` through Studio's `CrossEncoderRanker` | no | breadcrumb + 400 characters |
| `granite-ft` | `GRN-s0`, if the operator provides the weights (§12) | no | breadcrumb + 400 characters |
| `laya-ft` | Laya fine-tuned on Qasper train, retrained with the branch's `train.py` | by the branch's recipe | breadcrumb + 400 characters |
| `cos` | cosine between the question vector and the section vector | no | whole section, as a vector |
| `ctr` | the predictor of §5 under a retrieval loss | yes | whole section, as a vector |
| `jepa` | the predictor of §5 under the latent prediction loss | yes | whole section, as a vector |
| `jepa+a` | `jepa`, first trained to predict a masked section | yes | whole section, as a vector |

The passages of the first four arms are the builder's, the form those rankers were measured and trained on. The
reference arm `R` of §7 is `granite-ft` when it is present and `laya-ft` otherwise: `laya-ft` is the strongest
ranker this session can rebuild, 3.4 points under `GRN-s0` in the note.

## 5. The predictor

**Vectors, computed once per paper.** The embedder is `sentence-transformers/all-MiniLM-L6-v2@1110a243`, 384
dimensions, the default of Studio's embedding service. It truncates at 256 tokens (`sentence_bert_config.json`), so
a section vector `c_i` is the mean of the vectors of consecutive 256-token windows over the whole section, then
normalised. The breadcrumb has its own vector `t_i`. Three scalars go with them: the rank of the section over the
number of sections, the log of its character count, and its depth.

**Network.** A transformer encoder, 4 layers, width 384, 6 heads, about 7 M parameters (*computed*: 1.77 M a layer).
Its input is one token for the question vector `q` and one token per section, a linear map of `(t_i, c_i, scalars)`.
Its output `ẑ` is read at the question token, in the embedder's 384 dimensions.

**Scoring, the same for the three trained arms.** `score_i = cos(ẑ, c_i)`.

**Losses.** This is the only thing that differs between `ctr` and `jepa`.

- `jepa`: the target `y` is the embedder's vector of the gold evidence text, the mean over its paragraphs, from the
  frozen embedder with no gradient. Loss `1 − cos(ẑ, y)`. The target encoder is frozen, so there is nothing to
  collapse onto.
- `ctr`: cross-entropy over the paper's sections on `cos(ẑ, c_i) / τ`, the gold sections as labels, `τ` chosen on
  validation among 0.02, 0.05 and 0.1.
- `jepa+a`: before the `jepa` training, the same network is trained on the train papers with no question: the
  content vector of one section is replaced by a learned mask vector, its breadcrumb and scalars stay, and the
  network predicts `c_i`, loss `1 − cos`. The papers are those of the train split only, so no arm sees more data.

**Training.** Train split only. AdamW, learning rate chosen on validation among 1e-4, 3e-4 and 1e-3, early stopping
on validation first try, three seeds per trained arm. The test split is scored once, after every choice is frozen
and written in the journal.

## 6. Controls, read before any result

1. **The instrument discriminates.** A ranker that returns the gold section scores 100 %. A ranker that returns a
   seeded random order scores the mean of `1 / n` over the questions, inside its 95 % interval. The reverse of the
   oracle scores 0 % on first try. Mutants of the gold builder and of the scorer turn these tests red.
2. **The bench is the branch's.** `bm25` and `granite` are run again and compared with the stored 32.70 % and
   45.07 % on 1,309 questions. If either is more than 1 point away, the bench was not rebuilt as it was, and nothing
   is read until the cause is found. `laya-ft` is compared with the stored 59.6 %; a retraining may move it, so its
   gap is reported and voids nothing.
3. **Split hygiene.** No paper of the test split appears in training or in any choice. If `granite-ft` is present,
   the operator states which papers trained it; if test papers are among them, `granite-ft` is reported and `R`
   falls back to `granite`.
4. **Same questions.** Every arm is scored on the same list of question ids; a missing prediction is a miss.

## 7. Decision

All differences are in points of first try on the test split, by a paired bootstrap over the scorer's per-question
rows, 2,000 resamples, seed 0, written and tested before the timestamp, on the seed-0 model of each trained arm. "On three seeds" means the difference has that sign
for each of the three seeds.

**Table M, the match: `jepa` − `R`.**

| row | condition | reading |
|---|---|---|
| M1 | 95 % interval above 0, on three seeds | the JEPA arm ranks better |
| M2 | interval inside [−5, +5], not M1 | equivalent within 5 points |
| M3 | interval below −5 | the JEPA arm ranks worse |
| M4 | otherwise | not settled |

**Table K, the objective: `jepa` − `ctr`.**

| row | condition | reading |
|---|---|---|
| K1 | interval above 0, on three seeds | predicting the latent helps over a retrieval loss |
| K2 | interval inside [−3, +3], not K1 | the objective makes no difference at this size |
| K3 | interval below 0, on three seeds | the retrieval loss is better |
| K4 | otherwise | not settled |

**Table A, the structure stage: `jepa+a` − `jepa`.** Same rows as K, named A1 to A4.

**Latency, reported and not decisive.** Median time per question at ranking time, on the Mac, five rounds, range
round by round, for `R`, `cos` and `jepa`, on the same device. The JEPA arm's time includes embedding the question.
Indexing time per paper is reported apart.

**What each outcome leads to.** M1, or M2 with a JEPA latency at most half of `R`'s, opens the integration behind
`ASK_RANKER`. M3 closes the JEPA as a ranker on this embedder, and says nothing of planning sets of sections. K2 or
K3 means the result, whatever its row in M, is not evidence for JEPA: it is evidence for a trained ranker over
vectors.

## 8. Signed predictions

| quantity | point | interval |
|---|---|---|
| `bm25`, first try | 33 % | [28, 38] |
| `granite`, first try | 45 % | [40, 50] |
| `granite`, within 5 | 83 % | [78, 88] |
| `granite-ft`, first try | 63 % | [58, 68] |
| `laya-ft`, first try, retrained | 59 % | [55, 63] |
| `cos`, first try | 30 % | [20, 40] |
| `ctr`, first try | 48 % | [38, 56] |
| `jepa`, first try | 45 % | [34, 54] |
| `jepa` − `granite-ft` | −17 | [−28, −8] |
| `jepa` − `laya-ft` | −14 | [−25, −5] |
| `jepa` − `granite` | 0 | [−10, +9] |
| `jepa` − `ctr` | −2 | [−7, +3] |
| `jepa+a` − `jepa` | +1 | [−2, +4] |
| `jepa` time per question over `R`'s | 0.2 | [0.05, 0.5] |
| row of M against `granite-ft` or `laya-ft` | M3 | |
| `jepa` − `granite`, described outside M | not separated | |
| row of K | K4 | |
| row of A | A4 | |

**Rationale.** I predict that the JEPA arm loses to the fine-tuned cross-encoder and does not separate from its
retrieval control. A cross-encoder attends from the question to the passage's words, which a model over one vector
per section cannot do, and the fine-tuning bought 18 points over the published model on this very task. The JEPA
arm's chance is the body of the section, which the cross-encoders do not read past 400 characters, and its speed.
Against the published Granite I expect a draw. Between the two losses I expect little: with a frozen target and a
gold label, both pull `ẑ` toward the same region, and listwise cross-entropy sees the negatives.

**Known flaws.** The JEPA arms read the whole section through a 22 M embedder while the cross-encoders read 400
characters through a 150 M model, so a loss in M cannot be put on the JEPA objective; `cos` and `ctr` are there for
that. One embedder and one corpus: a stronger embedder could move every vector arm. Qasper's text is cleaner than a
Docling parse of a PDF, which the next prereg takes up.

**Power, computed before the run.** With 1,309 questions and 30 % of discordant pairs, the standard error of a
paired difference is 1.5 points and the interval's half-width 3.0 (*computed*, `sqrt(0.30 / 1309)`). So M2 is
reachable only when the observed difference is within about 2 points of zero. Between `jepa` and `ctr` the pairs
should disagree less; at 15 % the half-width is 2.1 points, which leaves K2 a margin of 0.9. A K4 is therefore
likely, and it asks for more questions, not a looser rule.

## 9. Pinned objects

| object | pin |
|---|---|
| Qasper | `allenai/qasper@fdc9d8214fbab5dd782958601db4d678e6934a54` |
| embedder | `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| cross-encoder | `ibm-granite/granite-embedding-reranker-english-r2@d09d3d6971b689bf9c23839e45a470874d46e13a` |
| Studio's port and rankers, for §2 | `scub-france/docling-studio@418a173` |
| bench builder, scorer, Laya training | `experiments/laya-nav-test/finetune/` at `scub-france/docling-studio@955515f` |
| Laya | `convaiinnovations/laya`, revision to pin before the timestamp |
| code of this prereg | to be written and tested before the timestamp; its commit goes here |

## 10. Cost

$0, on the Mac. The branch's records give 132 s for Granite and 422 s for Laya over the test split, and 1 h 15 to
retrain Laya (*measured* there, M3 Max). The vectors and the trainings of three small arms on three seeds have no
measurement behind them: *estimated* under 2 h. Total about 4 h. Hard cap 8 h; past it the run stops and the cap is reported.

## 11. What is not measured here

The answer's quality, tokens read, sets of sections, stopping, French documents, Docling-parsed PDFs, the Tetra
quantization of the predictor. Each needs this prereg's result first.

## 12. Open before the timestamp, for the operator

1. **`GRN-s0`.** The fine-tuned Granite is in no branch this session can reach. With its weights the match is
   against Studio's incumbent, and the operator states which papers trained it (control 3). Without them the
   reference is `laya-ft`, rebuilt here.
2. **Where the code lives.** `ops/docjepa/` here, beside `ops/lewm/`, or `experiments/` in Docling Studio, which
   this session can read and cannot push to.
