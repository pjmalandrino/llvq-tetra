# Deviations from the prereg of the sampled card levers (2026-12-13)

The prereg `preregistration-inkling-headq-2026-12-13.md` is stamped and is not edited. Deviations are listed here.

## E1. One preflight line removed before the first submission

The job script searched the `llvq` binary for the log string `sampled phases: `. The same kind of check, a search of
the `inkrun` binary for `fold_packs`, stopped the pass-levers job 6b1eecd5cc12545d6566ee2d wrongly on the same day
(`preregistration-inkling-pass-2026-12-13-ECARTS.md`, E1). The line is removed before any submission of this job:
`llvq serve --help` is already required to name `--sampled-phases` and the five other options, and gate lines of the
job read the phases from the servers' logs. Arms, prompts, rules and predictions are unchanged.

## E2. Gate 4 compared two different mappings at a degenerate position; written after the job, from its raw files

Job 6b1f0229cc12545d65671610 printed gate 4 as failing for `plain` and `h2` alike: chi2 1289654789195.8 on 1 df
against 11.2, 2,000 answers each. The cause is in the gate, not in either sampler
(`docs/mesures/inkling-headq-2026-12-13-brut/gate4_diagnosis.py`, its output `gate4_diagnosis.txt`):

- The dumped position is the assistant's role marker. The 61 held-out ids end with `<|end_message|>`, and the server
  reads the same 61 tokens (`prompt_eval_count` 61), so the first sampled token is `<|message_model|>` (id 200001) at
  probability 1 - 1.55e-9 (*computed* from `first-logits.f32`).
- The job keyed each expected token by its vocabulary string, the special token as its literal text
  `<|message_model|>`. The server writes no special token in `thinking` or `content`, so all 2,000 answers of each
  server are the empty text. They all fell in the pooled rest cell, of expected count 3.1e-6:
  (2000 - 3.1e-6)^2 / 3.1e-6 = 1.29e12, the printed figure to 6 digits.
- With the server's mapping (a special token renders as nothing) the same answers against the same dump read chi2
  0.000003, and all 2,000 empty has probability 0.999997 under the dump: consistent. The position carries no
  information: any sampler that picks the role marker passes. The prereg's power figures were computed on stand-in
  rows, not on this position.

The literal verdict stays as the prereg's rule gives it: a gate failed, so both levers read OFF.

The reading with a valid gate, beside it: gate 4 repaired by the server's mapping passes and says nothing, so every
gate that carries information passes (1, 2, 3, 5, 6, and 7 by the guard lines). Under the keep rule the head's q on
the card reads x1.107 on reasoning and x1.090 / x1.067 / x1.083 on code / chat / edit at T 1.0 over `h0`: it passes,
and is proposed as the served default; the operator decides. The rows' p on the card reads x1.022 on reasoning over
`h1`, under x1.03: it stays off whatever gate 4 says.

What a later job must do instead (`ops/jobs/inkling-sampled2.sh`): dump the logits after the server's own preamble
(the role marker and the reasoning opener `<|content_thinking|>`, id 200008), key both sides with the server's
rendering, and compute the power on the dump's own distribution.
