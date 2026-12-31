# Per-block builder, four-lot evaluator, gates, HAND seed 0

Written 2026-12-30, 19:35 (`date`). Paths are relative to this directory. One seed: not the sealed criterion C1.

## HAND seed 0 on the lots, *measured* (`eval/HAND_s0.json`, `eval/HAND_s0.npz`)

| lot | windows | KL to the original | top-1 agreement | cross-entropy | perplexity | original's perplexity |
|---|---:|---:|---:|---:|---:|---:|
| F (primary) | 44 | 0.94391 | 56.849 % | 3.45060 | 31.5194 | 12.5825 |
| V20 | 20 | 0.91848 | 57.655 % | 3.33688 | 28.1312 | 11.8176 |
| C4 | 44 | 1.78158 | 38.999 % | 4.80598 | 122.2389 | 21.0594 |

ARC, 300 questions: letter KL 0.52898, accuracy 23.33 % (original 62.00 %), same letter as the original 20.67 %. Accuracy is near chance (25 %).
HAND's V20 perplexity is better than the prereg's *estimated* range of 32 to 41. All of HAND's own gates pass (`../hand/launcher.log`).
The 5 % bar of C1 is 0.0472 nat of KL on F (*computed*, 0.05 x 0.94391).

## Built

- `recipe_alloc.py`: copy of `recipe_ch.py` with `--alloc table.json` and `--account-only`. Every changed line: `DIFF.md`.
  The sizes of each block (q, k ranks, channels, neurons) are set just before the block is coded. S is fixed at 3 where the script called its search;
  the constants are still computed. The cap 427,198,208 is refused before any GPU work. Closed forms and coders are imported from the worktree, unchanged.
  Three original lines changed (parser return, its call, import path); the rest is added. Without `--alloc` the original path runs.
- `eval_lots.py`: the four lots, float32. Lots F, V20, C4 checked by sha256; validation chunks 64 and after refused by an assertion;
  opening any WikiText-2 test file raises (audit hook). The three refusals were tried on CPU and fired.
- `compare_recon.py`, `gate_account.py`, `make_tables.py`, `lock.sh`, `run_arm.sh`, `run_gate_full.sh`. Hashes: `CODE.sha256`.

## Gates

| gate | observed | wanted | verdict |
|---|---|---|---|
| G-uniform, blocks 0 to 3 (`gate/uniform4.compare.txt`) | 62 of 62 saved tensors bit-identical (46 recon, 4 sink, 8 channels, 4 gauge) | bit-identical | pass |
| uniform table, full account (`gate_account.out`) | 427,198,208, lines equal to HAND's log | same | pass |
| no `--alloc`, account and size lines | equal to HAND's log | same | pass |
| G-account `nu_edge` | 425,648,768 | same from `options.json` | pass |
| G-account `nu_draw1` | 426,149,504 | same | pass |
| G-account `nu_draw2` | 424,693,568 | same | pass |
| table 746,880 bits over the cap | refused | refused | pass |
| three mutants of the account (`gate_account_mutants.out`) | red each time | red | pass |
| G-eval original on V20 (`eval/gates.json`) | 11.817640 | 11.8176 to 1e-3 | pass |
| G-eval HAND on V20 | 28.131171 | 28.131171 (its log) to 1e-3 relative | pass |
| ARC, original's letter log-probabilities against the pilot's | largest gap 3.9e-5 | below 1e-2 | pass |
| extra: `nu_draw1` on blocks 0 to 3, 8 windows (`gate/smoke_nu.log`) | built; coded bits equal the account in each block | same | pass |

The extra run shows that a non-uniform table is really coded (1,128 / 1,464 / 1,128 / 2,280 neurons in blocks 0 to 3). Its perplexity means nothing.

## Commands

    ./run_arm.sh NAME TABLE.json [SEED]     # account, lock, build, then the four lots -> arms/NAME_s0(.log), eval/NAME_s0.(npz|json)
    ./run_gate_full.sh                      # G-uniform on 28 blocks: every tensor, and the two perplexity lines
    python eval_lots.py NAME=RUN_DIR[@LOG]  # reading alone, lock held by the caller; several models in one call are accepted

Table: a list of 28 rows `{"q": 336, "k": 240, "c": 480, "n": 1464}`, or `{"qk": [336, 240], "vo": 480, "mlp": 1464}`. The first command takes the lock and waits its turn.
npz keys: `<lot>_kl`, `_top1`, `_ce`, `_ce0` (original) per window, `arc_kl`, `arc_logp`, `arc_logp0`, `arc_correct` per question.

## Cost

GPU lock held 712 s (*measured*, `run_gates.log`): reading 128 s, uniform gate 352 s, extra build 231 s.
HAND's build took 2,626 s, 291 s of it before S was found (*measured*, `../hand/Z0_hand_s0.log`). An arm with S fixed should take about 2,350 s plus 130 s of reading, 41 min in all (*estimated*).

## Departures and limits

1. S is set where the script called its search, not through `start_block` before the run as DESIGN.md section 2 says. The state is then the original's; the gate confirms it on 4 blocks.
2. DESIGN.md section 8 gives 63.2 % for the original on 300 ARC questions. The pilot's file for those 300 says 62.0 %; 63.2 % belongs to its 1,144 question file. I kept the pilot's 300.
3. The extra non-uniform build was not in the brief. Its table is random, it is not an arm; it read validation window 0.
4. `sandbox.py` loads the whole validation file into memory, as in every earlier run, and uses windows 0 to 19 only. `eval_lots.py` slices nothing after chunk 63.

Not checked: blocks 4 to 27 of the uniform gate; a full 28-block non-uniform build; seed 1; ranks above 480 or fewer than 360 channels; `run_arm.sh` end to end (its parts were run through `run_gates.sh`, and its account step was run on CPU).
