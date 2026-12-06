# Prereg: release v0.1.5 installed as a stranger would, serving LLVQ_XXS (2026-12-06)

## Object

`ops/jobs/inkling-install-card.sh`, the job of `preregistration-inkling-install-card-2026-11-24.md`, on an L4,
with three settings it gained today: `MODEL=inkling2:mini-xxs`, `RUN_NAME=inkling2:mini-xxs` and
`SOON=inkling2:mini-m`. `REL=v0.1.5`, `RETRY=v015`. Image nvidia/cuda:12.4.1-base-ubuntu22.04: no cuBLAS, no
NVRTC, no compiler, no `llvq`.

LLVQ_XXS is the smallest size of Inkling 2 Mini, 7.14 GB, and the one the operator puts first since today. It has
run on an L4 once, with the `llvq` of our image and a 25-token prompt (`docs/mesures/inkling-range-card-2026-12-06.txt`).
It has never read a long prompt on a card, and no release archive has served it on NVIDIA.

## What is done

The steps of the job, unchanged: `install.sh` of the release, `llvq serve`, an anonymous `llvq pull`, `llvq run`,
then the requests (a) to (f) of `ops/inkling/serve_checks.py`, all on LLVQ_XXS. One step more, after the pull:
`llvq pull inkling2:mini-m`, a name this release must refuse.

## Criterion

PASS when the job's summary reads 13 correctness checks of 13, as for LLVQ_S. The refusal is PASS when
`pull-coming-soon.txt` holds "is coming soon", a non-zero exit, and the store has not grown.

Read, with no gate: the seconds of the pull, nvidia-smi after the load and after the 8,791-token prompt, the first
token of that prompt and of its repeat.

## What this run does not say

It is not a quality score. It is one run on one card. It says nothing of LLVQ_XS, and nothing of LLVQ_S on this
release: LLVQ_S passed the same job on v0.1.4 two hours before, and the two releases differ by the four names
refused.

## Signed predictions

- 13 correctness checks of 13: 0.85. The likeliest failure is a check that names the model, since the job was
  written for `inkling2:mini`: 0.1.
- The refusal of `inkling2:mini-m` is as written above: 0.95.
- nvidia-smi after the load: 7,756 to 7,790 MiB. After the 8,791-token prompt: 11,100 to 11,300 MiB, the 11,210 of
  LLVQ_S within 1 %.
- First token of the 8,791-token prompt: 78 to 86 s (LLVQ_S: 81.72 s). Of its repeat: under 0.5 s.
- Pull: 15 to 30 s.

## Cost

About 4 minutes of an L4, $0.05, *estimated*; the 40-minute timeout caps it at $0.53. Card spend on this model
before it: $9.12 of $25, *computed*.
