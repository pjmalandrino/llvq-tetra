# HAND arm, part A of PREREG-SUB1: the recipe of the final run at 0.970019 b/w, zero gradient steps, seed 0

Written 2026-12-30 19:21:58 CET. Research at SCUB. Every number is *measured* and copied from the file named beside it, unless marked *computed*.
Protocol: `../PREREG-SUB1.md`, sha256 80382e17..., equal to `../SEAL.txt` when checked before launch.

## Result, seed 0

`perplexity 28.131171 on 20 windows (FP 11.817640)` (`Z0_hand_s0.log`), WikiText-2 validation, windows 0 to 19 of 2,048 tokens (V20).

- Excess: ln(28.131171) - ln(11.817640) = 0.8673 nat (*computed* from `Z0_hand_s0/result.json`).
- The sealed prediction was 1.00 to 1.25 nat, perplexity 32 to 41 (*estimated*). The observed value is outside it, below its low end. No cause is claimed.
- One seed. No spread is known: seed 1 was not run.

Same seed, same recipe, same 20 windows, on the A100 (`N9_channels_s0/job.log`): 21.765551 after the block stage, 19.243014 after the global stage.

## Gates, read before the perplexity (`Z0_hand_s0.gates.txt`)

```
PASS A1 FP perplexity: observed 11.817640 | wanted 11.8176 to 1e-3
PASS A2 spec line: observed spec *=products,gate=whole-neurons,up=whole-neurons,down=whole-neurons,v=value-channels,o=value-channels, model Qwen/Qwen3-0.6B-Base at da87bfb608c14b7cf20ba1ce41287e8de496c0cd; validation split: 128 windows of 2048 | wanted same as final run
PASS A2 S: observed S = 3 | wanted same as final run
PASS A2 MLP: observed each MLP: 1464 neurons of 3072 kept | wanted same as final run
PASS A2 attention: observed each attention: 480 value channels of 1024 kept; ranks q 336, k 240, products in 48-bit words | wanted same as final run
PASS A2 account sum: observed sum                                421542912         4508672            8064          520576          617984       427198208  0.970019 | wanted same as final run
PASS A2 total and rate: observed ['427198208', '0.970019'] | wanted 427198208 0.970019
PASS no step: train clock: observed 0.0 | wanted 0.0
PASS no global stage: lines 'held-out KL a -> b' or 'perplexity before': observed 0 | wanted 0
PASS 28 blocks done: observed 28 | wanted 28
ALL GATES PASS
```

`result.json` agrees: 139 training phases, all with "steps": 0. The 128 calibration windows are the same indices as the final run's.
Its arguments differ from the final run's only in: out, cache, steps0 (0 for 1152), steps (0 for 1728), threads (4 for 12), device (mps for cuda).
The FP perplexity was evaluated in this run, not read from a cache.

## Command

From `/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit`, launched by `run_hand.sh`:

```
nice -n 15 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ops/sub1bit/recipe_ch.py --channels --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device mps --threads 4 --seed 0 --cache /Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/hand/cache --eval-split validation --save-recon --out /Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/hand/Z0_hand_s0 --bpw 0.973 --product-word 48 --metric --ls-down --dose --fp-ppl --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --calib 128 --holdout 4 --steps0 0 --steps 0 --eval-windows 20
```

No script was changed. No global stage.

## Time (`launcher.log`)

- Process wall time: 2631 s. Script's own total: 2626.0 s (`Z0_hand_s0.log`).
- GPU lock held: 2631 s, 18:37:37 to 19:21:28. This is time under the lock, not GPU busy time. The lock is released.

## Saved reconstruction

`/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/hand/Z0_hand_s0/recon`: 28 files block_NN.safetensors, 1,762,107,424 bytes. The stored first position is beside it, in `Z0_hand_s0/sink/` and `sink0.npz`: keep them with it.

## Departures

1. Seed 1 was not run. The operator held it at 18:52. The coordinator created `Z0_hand_s1/HOLD.txt`; the launcher stopped on its own check (exit 4) after seed 0 and its gates. Part A of the prereg is therefore half done.
2. A private cache, `hand/cache`, instead of `~/llvq-sub1bit-runs/cache`: copies of the train and validation token ids only. Their sha256, read on the shared cache before the copy, are the two the job script requires. The test ids are not in it.
3. A first launch at about 18:36 failed before starting anything (run_hand.sh was not executable). It took no lock. It was relaunched with bash.
4. The coder `matquant` is the Mac build (sha256 9cd44618...); the final run used the Linux build (4734984b...).

Digests: `RESULTS.sha256`.
