# Prereg DRAFT: the chained glue of Inkling 2 Mini on two cards (2026-12-11)

DRAFT, NOT TIMESTAMPED. No run starts from this file. It becomes a prereg when the operator gives the go, the job
script exists, and the file is renamed without `-BROUILLON` and stamped; deviations then go in `-ECARTS.md`.

## Question

Stage 1 of `docs/plan-inkling-4e.md` replaces eleven glue kernels with three that end in a ticket tail, so a decode
step counts 721 launches instead of 889 (*computed*). On a card, does `inkrun --glue chain` give the tokens and the
logits of `--glue fused` byte for byte, does it count 721 launches a step, and what does it change in tok/s on an
L4 and an L40S? The host probe proves the expressions equal under clang; it does not prove NVRTC contracts both
texts alike, nor the fence and the ticket with blocks truly concurrent.

## Object and method

The commit that carries stage 1, the CUDA image rebuilt from it (`inkrun` in both lists of `ops/Dockerfile.cuda`).
A job script to write from `ops/jobs/inkling-cuda-glue.sh`: the staged inputs of 2026-11-22 with their four pins,
24 layers resident, `--moe four`, 32 greedy tokens from `tokens.json`, `--logits-out` on every run. Two flavors,
`l4x1` and `l40sx1`, one job each. On each card, 5 rounds; a round runs `--glue fused` then `--glue chain`, the
order alternated from one round to the next. The NVRTC compile of the chained unit happens before the first timed
step and is reported apart.

Read from each run: the step median of the report and the launches a step it counts. Read across runs: tokens,
SHA-256 of the logits file.

## Decision rule

1. Identity: on each card, every chained run has the tokens and the logits SHA-256 of the fused runs, and the fused
   runs agree with each other. One differing byte is a FAIL of stage 1, whatever the speed.
2. Launches: 721 counted a step on the chained arm, 889 on the fused arm. Another number is a FAIL of the map.
3. Speed: the per-round ratio fused step over chained step, reported as median and range over the 5 rounds, per card,
   *measured*. No threshold makes it pass; it is read against the prediction below. A ratio is never divided across
   the two cards (hard rule 5).

Stage 1 stays NOT SERVED whatever the result; serving it is a decision for the operator after the journal.

## Signed prediction (the stage 1 agent, before the run)

| quantity | predicted |
|---|---|
| identity on both cards | probability 0.85 |
| launches a step, chained / fused | 721 / 889, probability 0.95 |
| L40S, fused step over chained step, median | 1.00 to 1.05; L40S fused step 0.0137 to 0.0141 s |
| L4, fused step over chained step, median | 1.00 to 1.03; L4 fused step 0.0268 to 0.0278 s |
| chained arm slower than fused on either card | probability 0.15 |

The prediction is written low on purpose: the four previous speed predictions on this path were too high
(`docs/mesures/inkling-cuda-kernels-2026-11-24.txt`). 168 launches at 1 to 4 µs is 0.17 to 0.67 ms of 13.9 ms
(*estimated*).

## Cost (*estimated*, `ops/run.py` flavor table)

10 inkrun runs a card at about 25 s each after the load, plus the image pull, the staging and the load, about 46 s.
`l4x1` at $0.80/h: about 12 minutes, $0.16. `l40sx1` at $1.80/h: about 10 minutes, $0.30. Total about $0.46,
$1.30 if both reach a 30-minute timeout. The earlier single-arm jobs of this path billed 4 to 5 minutes, $0.05 on
an L4 and $0.10 to $0.16 on an L40S (`docs/data/jobs.csv`).
