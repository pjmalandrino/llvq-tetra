# Prereg: lossless drafted decoding of Inkling 2 Mini with an adaptive draft length, on the Mac (2026-12-12)

Status: timestamped before any timed run of this lot (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, local Mac only. Deviations go in `preregistration-inkling-spec-auto-mac-2026-12-12-ECARTS.md`.
This lot follows `preregistration-inkling-spec-mac-2026-12-11.md` and its deviations 1 to 6, and reuses that prereg's
setup, prompts and S2 protocol.

## Question

1. With the rings committed after the pick (deviation 6), do the fixed-K arms of S2 still emit the plain tokens, and at
   what ratio against plain decoding?
2. Does an adaptive draft length (`K = auto`) hold the operator's gate: at least x0.98 of plain on chat and code, and
   at least the best fixed K on reasoning?
3. How much memory do the drafter and the verify path add, once the drafter is loaded one tensor at a time in f16?

## Setup

The code is `llvq-llm/src/inkling/spec.rs::greedy_auto` (`AutoK { kmax: 7, tau: 0.5 }`), `Drafter::draft_probs`, and
`InklingCache::commit_rows`. Binary `inkspec` with `--verify exact --rows-kernels on --level 2 --dtype f16`.

The adaptive loop works as follows:

- It starts with 2 plain one-row steps, which time the plain step.
- It then drafts. Each pass drafts up to 7 tokens and stops before the first draft whose probability under the drafter
  is below 0.5.
- It tracks an exponential mean (weight 0.3) of the wall seconds per emitted token, separately for plain steps and for
  drafted passes. The time of a drafted pass includes its drafting.
- After 3 drafted passes, whenever drafted passes cost more per token than plain steps, it switches to plain one-row
  steps. The first pause is 8 steps; each failed try doubles it, up to 128.
- After a pause it tries drafts again. Its taps go to the drafter in one batch when drafting resumes.
- A pass with no draft left is a plain one-row step.

The fallback decides only how fast the tokens come, never which tokens come out.

Steps, each through `~/.llvq-guard/heavy.sh` after `uptime` and `memory_pressure -Q`:

1. S1b, identity: `inkspec ident --kinds math,code,chat --per-kind 3 --max-new 200 --k 3,5,7,auto`. These are the 9
   prompts of S1, and 36 drafted lists are compared with their plain list. `/usr/bin/time -l` reports the peak
   footprint.
2. Plain footprint: the same command with `--k none`, which never loads the drafter.
3. S2b, speed: `inkspec bench --kinds math,code,chat --per-kind 2 --skip 3 --max-new 200 --k 3,5,7,auto --rounds 5`.
   These are the 6 prompts and the protocol of S2, with five arms per prompt rotated each round and one warm-up round
   dropped. The ratio is the arm over plain in the same round, given as the median of 5 [min, max].

## Decision rule

- S1b holds if all 36 lists equal their plain list. If any differs, no speed is reported as a gain.
- The `auto` arm passes if its median ratio is at least 0.98 on chat and on code, and at least the best fixed K's
  median on math.
- Memory: the added peak footprint (drafted run minus plain run) must be under 1.0 GB.

## Signed prediction (this agent, 2026-12-12, before any run)

The inputs are the following. The verify call costs 1.76 decode steps at 4 rows. A pass in S2 cost about 3.5 steps
with its bookkeeping (mark, rebuild, host syncs), which the commit removes. Drafting costs about 0.45 steps at K = 3.
Accepted drafts a pass at K = 3 in S1: math 2.0, code 1.6, chat 0.9.

- S1b: all 36 lists equal, probability 0.9.
- S2b fixed K = 3 ratios: math 1.0 to 1.3 (point 1.1); code 0.8 to 1.1 (point 0.95); chat 0.55 to 0.85 (point 0.7).
- The `auto` arm: math within 0.05 of the best fixed K (point 1.1); code 0.95 to 1.1; chat 0.93 to 1.0 (point 0.97).
  The chat gate is the one I expect to miss, because every try at drafting costs passes that lose.
- Added memory: 0.7 to 1.3 GB (point 0.9).
