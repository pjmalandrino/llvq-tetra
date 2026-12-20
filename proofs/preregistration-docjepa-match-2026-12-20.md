# Prereg DOCJEPA-M: does a JEPA predictor rank the sections of a document as well as Docling Studio's reranker? (2026-12-20)

Status: **draft, not timestamped.** Nothing below has been measured. Three operator decisions block the timestamp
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
are the note's numbers, not ours: how its candidates and its gold were built is not in the public repository, so §6
measures every arm again on one bench and control 2 says whether that bench is the note's.

A scoring harness exists on the branch `claude/section-selection-model-1kndsw` of Docling Studio
(`experiments/section-selection/` at `f5cb50b`): prediction files as JSON lines, hit rates with Wilson intervals,
an exact McNemar test and a paired bootstrap. This prereg writes its predictions in that format and scores them
with that `evaluate.py`.

## 3. The bench

Qasper, `allenai/qasper@fdc9d821` on the Hub, its own train, validation and test splits, which are split by paper.
The sizes are read from the files when the bench is built and written in the journal.

- **Candidates.** For each paper, its sections in reading order, one candidate per `section_name`, with the
  breadcrumb rebuilt from the section name. The builder writes `candidates.jsonl` in the harness's format.
- **Gold.** For each question, the sections that contain an evidence paragraph of any annotator, by exact match of
  the paragraph in `full_text`. No alignment score is needed, because evidence and text come from the same source.
- **Questions kept.** A question counts when at least one textual evidence paragraph is found in a candidate. A
  question every annotator marks unanswerable, or whose evidence is only a figure or a table (`FLOAT SELECTED`), is
  left out and counted.
- **Metrics.** First try: the top section is a gold section. Within 5: one of the top five is. Five is Studio's
  `max_reads`.

## 4. The arms

| arm | what it is | trained here | reads of the section |
|---|---|---|---|
| `bm25` | Studio's `LexicalRanker`, its own code | no | breadcrumb + 400 characters |
| `granite` | `ibm-granite/granite-embedding-reranker-english-r2@d09d3d69` through Studio's `CrossEncoderRanker` | no | breadcrumb + 400 characters |
| `granite-ft` | `GRN-s0`, if the operator provides the weights (§12) | no | breadcrumb + 400 characters |
| `cos` | cosine between the question vector and the section vector | no | whole section, as a vector |
| `ctr` | the predictor of §5 under a retrieval loss | yes | whole section, as a vector |
| `jepa` | the predictor of §5 under the latent prediction loss | yes | whole section, as a vector |
| `jepa+a` | `jepa`, first trained to predict a masked section | yes | whole section, as a vector |

The passages of the first three arms are built by Studio's `build_passage`, imported from the pinned commit, so the
cross-encoders read the form they read in the product. The reference arm `R` of §7 is `granite-ft` when it is
present and `granite` otherwise.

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
2. **The bench against the note.** `bm25` and `granite` are compared with 32.7 % and 45.1 %. If either is more than
   8 points away, the bench is declared different from the note's, no number of this prereg is set beside a number
   of the note, and the paired tables of §7 still read.
3. **Split hygiene.** No paper of the test split appears in training or in any choice. If `granite-ft` is present,
   the operator states which papers trained it; if test papers are among them, `granite-ft` is reported and `R`
   falls back to `granite`.
4. **Same questions.** Every arm is scored on the same list of question ids; a missing prediction is a miss.

## 7. Decision

All differences are in points of first try on the test split, by the harness's paired bootstrap over questions,
2,000 resamples, seed 0, on the seed-0 model of each trained arm. "On three seeds" means the difference has that sign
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
| `cos`, first try | 30 % | [20, 40] |
| `ctr`, first try | 48 % | [38, 56] |
| `jepa`, first try | 45 % | [34, 54] |
| `jepa` − `granite-ft` | −17 | [−28, −8] |
| `jepa` − `granite` | 0 | [−10, +9] |
| `jepa` − `ctr` | −2 | [−7, +3] |
| `jepa+a` − `jepa` | +1 | [−2, +4] |
| `jepa` time per question over `R`'s | 0.2 | [0.05, 0.5] |
| row of M against `granite-ft` | M3 | |
| row of M against `granite` | M4 | |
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

**Power, computed before the run.** With about 1,000 kept questions and 30 % of discordant pairs, the standard error
of a paired difference is 1.7 points and the interval's half-width 3.4 (*computed*, `sqrt(0.30 / 1000)`). So M2 is
reachable only when the observed difference is within about 1.6 points of zero. Between `jepa` and `ctr` the pairs
should disagree less; at 15 % the half-width is 2.4 points, which leaves K2 a margin of 0.6. A K4 is therefore
likely, and it asks for more questions, not a looser rule.

## 9. Pinned objects

| object | pin |
|---|---|
| Qasper | `allenai/qasper@fdc9d8214fbab5dd782958601db4d678e6934a54` |
| embedder | `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| cross-encoder | `ibm-granite/granite-embedding-reranker-english-r2@d09d3d6971b689bf9c23839e45a470874d46e13a` |
| Studio rankers and `build_passage` | `scub-france/docling-studio@418a173` |
| scorer | `experiments/section-selection/evaluate.py` at `scub-france/docling-studio@f5cb50b` |
| code of this prereg | to be written and tested before the timestamp; its commit goes here |

## 10. Cost

$0, on the Mac. *Estimated*, with no measurement behind it: under 3 h for the vectors, the trainings of three arms
on three seeds, and the scoring. The only timing on record is the note's 70 ms per question for the cross-encoder.
Hard cap 6 h; past it the run stops and the cap is reported.

## 11. What is not measured here

The answer's quality, tokens read, sets of sections, stopping, French documents, Docling-parsed PDFs, the Tetra
quantization of the predictor. Each needs this prereg's result first.

## 12. Open before the timestamp, for the operator

1. **`GRN-s0`.** The fine-tuned weights are in a private bucket. With them the match is against the real incumbent;
   without them it is against the published Granite, 18 points lower in the note. Which papers trained it (control 3)?
2. **The note's bench.** `experiments/qwen-nav-test` and `laya-nav-test/build_trees.py` would let this bench be the
   note's, candidate for candidate. Without them control 2 only says whether the two agree.
3. **Where the code lives.** `ops/docjepa/` here, beside `ops/lewm/`, or `experiments/section-selection/` in Docling
   Studio, which this session can read and cannot push to.
