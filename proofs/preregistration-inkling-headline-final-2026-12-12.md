# Prereg: the consolidated headline of Inkling 2 Mini's speculative decode on CUDA (2026-12-12)

Status: timestamped on 2026-12-12 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-headline-final.sh`, on `l40sx1`: about 45 minutes, $1.35 at 1.80 $/h (*estimated*,
section Duration), between 42 and 50 minutes. Hard cap: the 65-minute timeout, $1.95. On `l4x1` about 75 minutes,
$1.00 at 0.80 $/h, cap 110 minutes and $1.47. It needs a new image, published at the commit that adds the job script.
Measured code: commit `b9c0b961` on `debit/inkling-nuit-refacto-2026-12-12` (`inkrun --draft-path`).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-headline-final-2026-12-12-ECARTS.md`.

## Why

The levers kept today were measured apart and never together. The fused drafter (`--draft-levers fused`) and the int8
attention with the phase 1 levers (`--attn-q8 on --p1 five`) were timed together on reasoning, code and chat: 142.6,
109.7 and 88.9 tok/s against 85.0 plain on the L40S (*measured*, `docs/mesures/inkling-draft-head-2026-12-12.txt`).
Whole-file edits were timed in base only, on the old drafter path: plain 67.1, auto 145.2 (*measured*,
`docs/mesures/inkling-copy-cuda-2026-12-12.txt`). The edit usage has never run under q8+five nor on the fused drafter.

This job decides nothing new. It puts the kept levers into one table, configuration by usage, with the memory peak at
the bench's largest context. No lever is kept or dropped on its result. The copy source was not kept and is absent.

## Object

`inkrun --draft-path fused`, added for this job (`llvq-llm/src/bin/inkrun.rs`, 25 lines): it sets the drafter's path
of every drafted arm and adds no arm. Without it, `--draft-levers old,fused` would add the `auto` arm on the old path
and a lever check of every position, which on 2,400-token edits costs about 16 minutes of card (*computed*). The path
itself is the one `--draft-levers` ran: `drafter.set_lever(fused)` before each drafted generation, `old` after it.
Absent, the flag is `old` and the run is the one it was. It is refused without `--spec` and `--spec-auto`, and with
`--draft-levers`.

The served NVRTC units do not move: the change is in the binary only, and every other tracked file keeps its blob
(section Host evidence).

## Host evidence (before the job, *measured* on the Mac)

- `git diff --stat 22877b0e b9c0b961`: one file, `llvq-llm/src/bin/inkrun.rs`. The sha256 of `git ls-tree -r` without
  that file is `bf1f1ce7` at both commits, so every other blob is the same, the kernel sources and the Rust that joins
  them into units included. The served units keep their sha256 as the card logs give them: glue 83b2073f, phase 1
  glue e7013f96, attn 52fcac0a, attn q8 bd8772a9, attn rows cc33d1d4, draft b1702bfa.
- `cargo clippy -p llvq-llm --all-targets`, and `ops/check-linux-cuda.sh clippy -p llvq-llm --features cuda
  --all-targets`: zero warnings. The Linux half is type-checked; nothing of it ran.
- `cargo test -p llvq-llm` (debug, no feature): 89 `test result:` lines, 722 passed, 0 failed, 39 ignored, the counts the
  copy journal gives for its branch. No test reaches the flag, which lives in the CUDA path of a binary; the card's gate is its test.

## Arms, usages, configurations

- Arms: `plain` and `auto`, `auto` on the fused drafter, rule 5,0.8,0,0,8,0, the shared-experts rows
  (`--spec-moe shared --spec-k auto`), in one process. The arm order rotates a prompt and a round. Round 0 is the token
  gate, then 3 timed rounds. Medians of the 3 rounds, ranges formed round by round from same-round ratios.
- Configurations: base, and `--attn-q8 on --p1 five` (q8+five).
- Usages:
  - edit: the first two prompts of `ops/inkling/spec-prompts-copy-edit-2026-12-12.json`, Python (2,109 prompt tokens)
    and TypeScript (1,743), 2,400 new tokens, the two the copy job ran. Four would add about 25 minutes and $0.75 on the
    L40S (*computed*), so two are kept, and the edit row stays comparable with the copy job's base figures.
  - reasoning, code, chat: the six held-out prompts, `ops/inkling/spec-prompts-heldout-2026-12-12.json`, 200 new tokens.
- Memory, `--peak-probe on`, drafter loaded, both arms, both configurations, `--spec 1`:
  - a 2,000-token prompt (the first 2,000 ids of `w0`), 64 new tokens;
  - the Python edit prompt with 2,400 new tokens, 4,509 positions: the largest context of the bench.
  The probe drains the card after every layer visit, so these runs time nothing. They run one round past the gate
  because the first drafted generation of a process stays on plain steps: in every raw file of today the first auto
  arm of round 0 chose a plain step at all but one or two of its passes (62 of 63 to 2,398 of 2,399), and the
  next drafted generation did not (for example
  `inkrun-spec-base.txt` of the draft-levers job: 36.7 tok/s, then 139.0). A peak read on that generation alone would
  miss the 8-row passes.

Run order, the job stopping on a failed gate: memory 2,000 under q8+five, held-out q8+five, edits q8+five, held-out
base, edits base, edit peak q8+five, edit peak base, memory 2,000 base.

## Gate

Token identity: every generation of every arm equals plain's, prompt by prompt, in every round of every run
(`gate_identical`), and every report names the path `fused` (`draft_path`). A failure stops the job, no speed of that
run is read, and the fault is looked for first. The drafts' bit identity with the old path was gated on the held-out
prompts by the draft-levers job and is not re-run here.

## What is reported

One table: configuration by usage, plain tok/s, auto tok/s, the ratio with its range, tokens a pass, and the peak in
GB. The peak of reasoning, code and chat is the 2,000-token reading, an upper bound for their contexts of at most 350
positions; the peak of edit is the 4,509-position reading. Each figure *measured*, from the job's `summary.txt`.

## Duration (*estimated*, from the copy job's and the draft-levers job's raw files)

The copy job was estimated at 28 minutes and took 34.4. Its error was the prefills: every arm of every round prefills
its prompt again, 18.1 s for the Python edit prompt and 14.8 s for the TypeScript one on the L40S (*measured*,
`first_s`), which the estimate had priced at a few seconds. Its q8+five preflight took 3.9 minutes against 1. This
estimate prices every run from those raw files: a model load of 33 s (62 s for the first), the measured prefills,
and the decodes at the speeds predicted below.

| run | L40S | L4 |
|---|---|---|
| inputs, oracle | 2.2 min | 3 min |
| edits q8+five, 2 prompts x 4 rounds | 11.6 min | 21 min |
| edits base | 12.4 min | 22.4 min |
| held-out, both configurations | 6.2 min | 10.5 min |
| memory 2,000, both, 2 rounds | 3.7 min | 5.5 min |
| edit peak, both, 2 rounds | 8.4 min | 13 min |
| total | about 45 min | about 75 min |

An edit round on the L40S in base is 2 x (18.1 + 14.8) s of prefill, 2 x 35.8 s of plain decode and 2 x 15.5 s of
auto, 168 s; round 0 adds about 38 s for the first auto generation on plain steps. The L4 prefills at 27.2 s for
2,000 tokens against 17.9 on the L40S (*measured*, memory runs of the headline-levers jobs), and decodes plain at 36.2
tok/s. Range on the L40S: 42 to 50 minutes.

## Signed predictions (this agent), L40S

Basis (*computed*): the fused drafter gained x1.053 to x1.068 over the old path on the held-out prompts, with the
drafter at 13 to 16 % of auto's decode; on edits the drafter is 16 % of auto's decode (2.62 s of 16.0, *measured*), so
the gain should be about x1.065. q8+five raised auto on reasoning x1.060 and plain x1.177; at the edits' longer
contexts plain's gain should stay close.

| configuration | usage | plain tok/s | auto tok/s | ratio | tokens a pass | probability |
|---|---|---|---|---|---|---|
| base | edit | 66.0 to 68.5 | 149 to 160 | 2.22 to 2.38 | 5.0 to 5.2 | 0.70 |
| q8+five | edit | 75 to 82 | 155 to 172 | 1.95 to 2.20 | 4.9 to 5.3 | 0.65 |
| base | reasoning | 70.5 to 74 | 130 to 137 | 1.82 to 1.88 | 3.6 to 3.75 | 0.85 |
| base | code | 70.5 to 74 | 99.5 to 105.5 | 1.39 to 1.44 | 2.45 to 2.55 | 0.85 |
| base | chat | 70.5 to 74 | 77.5 to 82 | 1.08 to 1.13 | 1.75 to 1.82 | 0.85 |
| q8+five | reasoning | 83 to 87 | 138.5 to 147 | 1.65 to 1.70 | 3.7 to 3.9 | 0.85 |
| q8+five | code | 83 to 87 | 106.5 to 113 | 1.25 to 1.31 | 2.4 to 2.5 | 0.85 |
| q8+five | chat | 83 to 87 | 86 to 91.5 | 1.02 to 1.07 | 1.75 to 1.82 | 0.85 |

The probability is that of the auto tok/s and the ratio both falling in their ranges. The held-out cells repeat the
draft-levers job in a new process, whose auto figures moved by under 0.5 % between jobs; the edit cells are new.

- Edit under q8+five on the fused drafter at or above 150 tok/s: 0.85. At or above 171.9, the copy arm's base figure:
  0.30. Above 2.0 times its own plain: 0.65.
- Edit, fused base over the old path's 145.2 of the copy job (two processes, *computed*): x1.03 to x1.10, 0.75.
- Gate passes in every run: 0.97. The risk is the fused drafter on 2,400-token generations, never run.
- Peaks, both arms, drafter loaded: at 2,000 tokens, base 11.55 to 11.85 GB, q8+five 10.95 to 11.30; at 4,509
  positions, base 12.3 to 12.9, q8+five 11.7 to 12.4. Every peak under 16 GB: 0.99; under 14 GB: 0.95.
- Duration on the L40S between 42 and 50 minutes: 0.70.
