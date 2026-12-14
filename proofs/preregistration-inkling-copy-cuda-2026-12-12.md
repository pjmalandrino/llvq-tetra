# Prereg: drafts copied from the context, on CUDA (2026-12-12)

Status: timestamped on 2026-12-12 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-copy.sh`, on `l40sx1`: about 28 minutes, $0.84 at 1.80 $/h (*estimated*, section
Duration). Hard cap: the 45-minute timeout, $1.35. On `l4x1` about 55 minutes, $0.73, cap 75 minutes and $1.00. It
needs a new image, published at the commit that adds the job script. The Space build itself costs nothing.
Measured code: commits `b5b75226` (the loop) and `dd065e3c` (the edit prompts), branch
`debit/inkling-copy-cuda-2026-12-12` from `cfbf509d` of `debit/inkling-nuit-refacto-2026-12-12`.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-copy-cuda-2026-12-12-ECARTS.md`.

## Why

On the Mac, drafts copied from the context made a whole file rewrite x1.298 [1.168, 1.322] faster than the fast plain
path, token for token the plain output (*measured*, `docs/mesures/inkling-recopie-mac-2026-12-12.txt` on
`debit/inkling-recopie-2026-12-12`). They gained nothing on fresh code, maths or chat. The card should pay more for
two reasons. A verify pass is cheaper there in plain steps: 8 rows of the shared kernels cost 2.546 steps on the L40S
in base, against 4.35 on the Mac (*measured*, `docs/mesures/inkling-nuit-cuda-2026-12-12.txt` section 12). And a
copied draft costs no drafting, while the block drafter takes 14 to 16 % of auto's decode there (*measured*, same
journal). Whether this is enough to beat auto, which already drafts with the head, is the question.

## Object

`inkrun --spec-draft head,copy,copy+head,copy-follow,copy-follow+head`. `head` is the `auto` arm as it ran before;
each other source adds one auto arm. Absent, no arm is added.

- The matcher, `llvq-llm/src/inkling/copy.rs`, is the Mac's file, byte for byte (blob `eef78f55`). It proposes the
  tokens that followed the last earlier occurrence of the text's last 4, 3 or 2 tokens, longest first, the text being
  the prompt and every emitted token. `copy-follow` first tries where the last copy's source stands now.
- The loop, `llvq-llm/src/inkling/spec_auto.rs`, holds every decision of `greedy_auto` on the host, behind a device
  trait. `spec_cuda.rs` supplies the served one-row step, the rows pass and its commit, and the block drafter.
- A copy source asks the matcher at every pass after the first, for up to 7 tokens (`ROWS_MAX - 1`). How many are
  verified is the auto rule's cost model with a zero drafting cost: with `q` the copy acceptance rate, `i` copies are
  expected to give `1 + q + .. + q^i` tokens for the cost of a rows pass of `i + 1` rows, measured or priced from the
  prior table, and `i = 0` is a plain step. The `i` of most tokens a second wins. `q` starts at 3 in 4, counts the
  copies kept and the first refused, and moves 5 % back toward 3 in 4 at every proposed match.
- With no copy verified, the pass is the head's (`+head`) or a plain step. A copied pass goes through the same rows
  pass, the same token gate and the same commit of the anchor and the drafts kept.

## Host evidence (before the job)

- The matcher's 8 unit tests, two against a brute-force reference, pass on this branch.
- Six loop tests drive `auto_loop` with a host model and a fixed-cost clock: every source emits the plain tokens
  (two models, eight caps from 1 to 1,000, stop token inside a copy), every rows pass commits its anchor and the
  drafts kept, the drafter reads every committed position when the head is a source and none otherwise.
- The head source decides as before: a transcription of `greedy_auto` at `cfbf509d` gives the same tokens, passes,
  draft counts, timings and commits as `auto_loop` with `head`, under three rules and four caps.
- Mutant, one site, counted: every copied draft accepted (`copy_gate` returns `rows.len() - 1`). Two loop tests go red,
  the token identity first.
- The served NVRTC units do not move: glue 83b2073f, phase 1 glue e7013f96, attn 52fcac0a, attn q8 bd8772a9, attn
  rows cc33d1d4, draft b1702bfa, the same sha256 before and after (*computed* on the host from their composition).

## Prompts

- Edits: `ops/inkling/spec-prompts-copy-edit-2026-12-12.json`, built by `ops/inkling/build_copy_prompts.py`. Four
  source files written for this set (Python, TypeScript, Rust, Go, 168 to 198 lines, 1,660 to 2,066 tokens), each
  with a request to rewrite it whole with one rename, in the served chat template. The job uses the first two,
  Python (2,024 file tokens) and TypeScript (1,660).
- Reasoning, code, chat: the six held-out prompts, `ops/inkling/spec-prompts-heldout-2026-12-12.json`, unchanged.
- On the Mac the model wrote about 250 tokens of reasoning before the file. So edits run to 2,400 new tokens, past the
  end of either file.

## Job

`ops/jobs/inkling-copy.sh`, the inputs and pins of `ops/jobs/inkling-headline-levers.sh`. Arms in every spec run:
plain, auto (head), auto-copy-follow, auto-copy-follow+head, `--spec-moe shared`, rule 5,0.8,0,0,8,0, one process,
the arm order rotated a prompt and a round, round 0 the gate, then 3 timed rounds.

1. `pre-q8five`: `--attn-q8 on --p1 five`, the two edit prompts, 400 new tokens, round 0 only. It gates the copy arms
   under the int8 rows past the preamble. The job stops on a failure.
2. `edit-base`: base, the two edit prompts, 2,400 new tokens.
3. `held-base`: base, the six held-out prompts, 200 new tokens.
4. `mem-base`: base, a 2,000-token prompt of w0, 64 new tokens, the four arms, drafter loaded, `--peak-probe on`.

## Duration (*estimated*)

Edits: 2 prompts x 4 rounds x (2,300 tokens at about 63, 85, 95 and 100 tok/s for the four arms, plus four
2,100-token prefills) = 8 x 116 s, 15.5 minutes. Held-out: 24 x 9 s, 3.6 minutes. Preflight 1 minute, memory 0.5,
four model loads 4, inputs and oracle 4. About 28 minutes on the L40S.

To fit 30 minutes the design was trimmed: edits on two prompts of the four, and in base only. q8+five keeps the
token gate on edits (step 1) and has no timing. Held-out and memory run in base only.

## Gate

Token identity: every generation of every arm equals plain's, in every round, both configurations
(`gate_identical`). A failure stops the job and the reading of every speed; the fault is looked for first.

## Keep criterion

Ratios are of tok/s, arm over arm of the same round and process, median of the 3 timed rounds, with the range of
the rounds.

- Edits: `auto-copy-follow` or `auto-copy-follow+head` at least 1.25 times auto (head) in the median, and above 1.10
  in every round.
- Reasoning, code and chat: `auto-copy-follow+head` not below 0.98 times auto (head) in the median, each usage.
- Memory: the peak at 2,000 tokens is reported. It is not a criterion.

Both met: `copy-follow+head` is proposed as a flag for editing workloads, and the operator decides. The edit
criterion met and the other not: `copy-follow` alone is proposed for editing workloads, off by default. Otherwise
the copy source stays off on CUDA and the reading is written down.

## Signed predictions (this agent)

Basis (*computed*). On the file the copy is aligned, and on the Mac 90 % of copy-follow's copies were kept
(14,948 of 16,616). At `q = 0.9` the rule verifies 7 copies: 5.70 tokens expected for 2.546 steps, x2.24 over plain
on the file, before the host read of 8 rows of logits, which the rows-ab figure does not count. The 250 tokens of
preamble run at plain speed for copy-follow and at about auto's reasoning speed for copy-follow+head. The block
drafter alone is the unknown: on the Mac it kept more on an edit (2.11 tokens a pass) than on maths (1.63), and
on the L40S maths gives 3.67 tokens a pass and x1.752, so auto on an edit may be as fast as on reasoning.

- Gate passes for every arm, both configurations: 0.95. The risk is the card's 8-row commit under a new pattern
  of passes, or the copy-only arm's rows pass without taps, never run on a card.
- Over plain on edits, base: auto 1.45 to 1.90; copy-follow 1.70 to 2.05; copy-follow+head 1.75 to 2.15.
- Over auto on edits: copy-follow 0.95 to 1.25, copy-follow+head 1.00 to 1.25. The edit criterion is met: 0.25.
- Over auto, copy-follow+head: reasoning 0.94 to 1.01, code 0.95 to 1.03, chat 0.96 to 1.02. All three at least
  0.98: 0.45. The risk is copies of short n-grams taking passes from a better head.
- Copy-follow over plain on reasoning, code and chat: 0.97 to 1.06.
- Share of copied passes on edits, copy-follow: 0.55 to 0.85.
- Peak memory at 2,000 tokens, base, four arms: 11.5 to 11.7 GB (the copy source holds no device memory; auto's
  peak was 11.581 GB in section 12).
- Both criteria met: 0.15.
