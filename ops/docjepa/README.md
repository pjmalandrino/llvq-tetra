# DOCJEPA: can a JEPA guess which section of a document answers a question?

Research side branch, off the served LLM path. The idea is to put a JEPA in competition with the section rankers of
Docling Studio's Ask feature, on Docling Studio's own bench. Total cost so far: $0.

## Where it stands (2026-12-20)

1. **DOCJEPA-M, done, exploratory.** A predictor (7.7 M parameters) trained over frozen MiniLM vectors. It does not
   beat the rerankers and the JEPA loss does not beat a retrieval loss on the same network. Raw report and log:
   `docs/mesures/docjepa-match-2026-12-20.{json,txt}`. Its prereg draft was never stamped.
2. **DOCJEPA-E, written, not run.** The encoder trained with the predictor, on the Mac. Prereg:
   `proofs/preregistration-docjepa-e2e-2026-12-20.md`, to stamp before the full run.

First try on the 1,309 test questions of Qasper (*measured*; DOCJEPA-M rows are medians of 3 seeds with their range):

| ranker | first try | within 5 | source |
|---|---|---|---|
| BM25 | 32.7 % | 71.3 % | stored on the branch |
| cosine, no training | 38.0 % | 81.7 % | DOCJEPA-M |
| Laya as published | 41.8 % | 81.2 % | stored |
| JEPA, frozen encoder | 42.9 % [41.8, 45.6] | 82.7 % | DOCJEPA-M |
| JEPA + masked-section stage | 44.2 % [42.8, 45.6] | 81.9 % | DOCJEPA-M |
| Granite reranker as published | 45.1 % | 82.7 % | stored |
| same predictor, retrieval loss | 46.3 % [43.9, 46.4] | 85.7 % | DOCJEPA-M |
| Laya fine-tuned | 59.6 % | 89.2 % | stored |

Paired on seed 0, 95 % interval: JEPA minus Laya fine-tuned -17.8 [-21.2, -14.4]; JEPA minus Granite -3.3
[-6.9, +0.5]; JEPA minus the retrieval loss -2.1 [-5.0, +0.9]. The JEPA forward took 2.4 ms a question on a Linux
CPU, sections encoded beforehand; not comparable with Mac timings.

## Run DOCJEPA-E on the Mac

Needs `uv`, `git`, a clone of `scub-france/docling-studio`, and `ots` (`pip install opentimestamps-client`).

```bash
ops/docjepa/run-mac.sh <docling-studio clone> --smoke     # instrument check, a few minutes, not a result
ots stamp proofs/preregistration-docjepa-e2e-2026-12-20.md && git add proofs/*.ots && git commit -m "docjepa: stamp the e2e prereg"
ops/docjepa/run-mac.sh <docling-studio clone>             # the run; resumes where it stopped
```

The work directory is `~/docjepa-e2e` (third argument to change it). The run writes `out/report.json`,
`out/log.txt` and one file a training in `out/runs/`. Duration *estimated* 4 to 12 h: read `seconds` on the first
epoch line of an encoder-training arm and multiply (at most 10 epochs, 15 trainings, 3 of them cheap).

When it ends: copy `out/report.json` and `out/log.txt` to `docs/mesures/docjepa-e2e-<date>.{json,txt}`, commit, and
read the result against tables K and M of the prereg. Controls first: the script stops if the bench is not the
branch's; check `test_candidate_mean_cos_per_seed` stays under 0.9 (collapse).

## What decides what

- `jepa` against the better of `bi` and `ctr` (table K) says whether the JEPA loss itself helps. Only a K1 justifies
  costing the next step, pretraining on unlabelled documents (*estimated* 20 to 40 h of L40S, $36 to $72).
- `jepa` against Laya fine-tuned (table M) says whether it is a ranker candidate for Docling Studio.

## Files

| file | role |
|---|---|
| `build_embed.py` | rebuilds the branch's bench with full section text and evidence; `--check` against the branch's files; vectors for `match.py` |
| `match.py` | DOCJEPA-M: predictor over frozen vectors, arms `cos`, `ctr`, `jepa`, `jepa+a` |
| `e2e.py` | DOCJEPA-E: encoder trained, arms `cos`, `frozen`, `bi`, `ctr`, `jepa`; `--smoke`; resumable |
| `run-mac.sh` | fetches the bench, builds its data, runs `e2e.py`; refuses the full run without the stamp |

## Facts a new session needs

- **The bench** is `experiments/laya-nav-test/finetune/` on branch `experiment/laya-nav-test` of
  `scub-france/docling-studio`, commit `955515f7`: `build_qasper.py`, `shared.py` (scoring rule `attempts`),
  stored per-question rows in `results/zero-shot.json` and `results/qasper-v1.json`. Its BM25 and Granite numbers
  match design note `docs/design/462-ask-local-chat.md` §5 to the decimal.
- **Not found**: the fine-tuned Granite of that note (`GRN-s0`, 63.0 % first try) and `experiments/qwen-nav-test`,
  searched in every branch of docling-studio and on the public Hub. The operator dropped it for now, so Laya
  fine-tuned is the reference.
- **Where a ranker plugs into Docling Studio**: port `SectionRanker.rank(question, passages)`
  (`document-parser/domain/ports.py`), chosen by `ASK_RANKER`; a passage is the breadcrumb plus the first 400
  characters of the section.
- **Traps met**: indexing an open `.npz` per question reloads the whole array (out of memory); the embedder is read
  at a pinned revision; on a machine that cannot reach the Hub's large-file store, pass `--embedder <local dir>`.
- **Prior art checked on abstracts only**: DocHopper (arXiv 2106.00200) is the closest; no work found that trains a
  JEPA to pick the sections of a document.
- **Wider design** (reading world model, structure stage, plan and costs): a private page of the operator, not in
  this repository.
