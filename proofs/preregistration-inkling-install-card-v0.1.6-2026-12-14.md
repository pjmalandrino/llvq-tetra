# Prereg: release v0.1.6 installed as a stranger would, LLVQ_S served by the speculative loop (2026-12-14)

## Object

`ops/jobs/inkling-install-card.sh`, the job of `preregistration-inkling-install-card-2026-11-24.md`, on an L4 (Ada,
sm_89, 24 GB), with `REL=v0.1.6`, `RETRY=v016`, `SPEC_CHECK=1`, and `MODEL` and `RUN_NAME` at their defaults
(`inkling2:mini`, LLVQ_S; `inklingmini-2-tetra`). Image `nvidia/cuda:12.4.1-base-ubuntu22.04`: no cuBLAS, no NVRTC,
no compiler, no `llvq`. The archive is `llvq-0.1.6-linux-x86_64-cuda.tar.gz` of the GitHub prerelease `v0.1.6`,
installed by its `install.sh`.

The library of that release pins `inkling2:mini` to `Pier-Jean/Inkling-2-Mini-LLVQ-Tetra` at revision
`a51a4a901fa2c9327517c65d5bb89a1206439ab3`, index sha256
`96d6faad69478d4fdaddde1dcae1a49d53d5ac77d7b034b1e16b826b641409cc`, 8,781,115,286 bytes to download. Against the
index of 2026-12-06 it adds two files, the block drafter `mtp.safetensors` (635,801,416 bytes) and its
`mtp-config.json` (762 bytes), and names them in the local file the pull writes (`"mtp"`, `"mtp_config"`,
`"drafter": "head"`). The release claims that on an NVIDIA card `llvq serve` then decodes greedy answers through
the speculative loop by default, with the answers of the plain loop. This job reads that claim on the released
binary, on pulled files, for the first time: every earlier speculative figure ran a `--local` file built inside our
image.

## What is done

The steps of the job, unchanged: `install.sh` of the release, `llvq serve`, an anonymous `llvq pull`, `llvq run`,
then the requests (a) to (f) of `ops/inkling/serve_checks.py`. `SPEC_CHECK=1` adds, before (f):

- (g) `llvq -v` names version 0.1.6; the server's log shows the speculative loop on with the head drafter on the
  fused path, and no line saying it fell back to the plain loop; then six greedy requests on `/api/chat`: the two
  reasoning, two code and two chat prompts of `ops/inkling/serve-prompts-perf-2026-12-13.json` (sha256 2c158b97),
  think on, temperature 0, 200 new tokens, as `serve_perf_client.py` sends them.

and after (f), once the first server has stopped:

- (h) a second `llvq serve --speculative off` on the same store and port, loaded, sent the same six requests. Its
  log must show the speculative loop off and no drafter loaded. Each of the six answers (thinking and content) must
  equal the first server's.

Each server's decode speed on the six answers (eval_count over eval_duration, summed by kind, one round) is printed
as a reading of an install test. It is not a benchmark: one round, two prompts a kind, after the other requests.

## Criterion

PASS when the job's summary reads 17 correctness checks of 17: the 13 of the 2026-11-24 job, and `version`,
`spec-on`, `spec-off` and `greedy-identity` (6 of 6). Anything else is a FAIL and names the check.

Read, with no gate: the seconds of the pull and the store's size; nvidia-smi after the load and after the 8,791-token
prompt; the first token of that prompt and of its repeat; the two servers' decode speeds by kind.

## What this run does not say

One run on one card. It is not a quality score and not a speed measurement. It says nothing of sampled answers
(only their path is exercised, by the requests that set no temperature), nothing of LLVQ_XS and LLVQ_XXS, which keep
the plain loop in this release, and nothing of a card with 16 GB.

## Signed predictions

- 17 correctness checks of 17: 0.75. The likeliest failure is `spec-on`, the drafter not loading from the pulled
  files in the base image (0.1); then a check of (a) to (f) (0.1); then `greedy-identity` (0.05).
- `greedy-identity` 6 of 6 when both servers answer: 0.95. Inside our image the same six prompts gave 24 of 24
  equal answers (`docs/mesures/inkling-l4-arrival-2026-12-14.txt`).
- The pull: 20 to 60 s (21 s for 8.15 GB on v0.1.5).
- nvidia-smi after the load: 7,600 to 8,800 MiB. After the 8,791-token prompt: 10,800 to 12,400 MiB.
- First token of the 8,791-token prompt: 65 to 95 s (82.20 s on v0.1.5). Of its repeat: under 0.5 s.
- Decode, default server: reasoning 52 to 72, code 46 to 64, chat 38 to 52 tok/s (the arrival job's served whole
  64.31 / 56.46 / 45.85). `--speculative off`: 34 to 46 tok/s on each kind (that job's plain server, 40.19 / 40.47 /
  40.47, ran without the experts lead and the quad attention).

## Cost

About 12 minutes of an L4 at $0.80 an hour, $0.16, *estimated*; the 40-minute timeout caps it at $0.53.
