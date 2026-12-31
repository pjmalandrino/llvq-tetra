# RESULT of experiment W: preparation only

Written 2026-12-31. Only the stage `ref` ran on the card. Its 128 calibration windows include two chunks of the already read lots of `../N/` and `../G/`, none of lot2. **No loss of any network on the real container is known.**

## Files

`second.py` (stages `ref`, `gate`, `run`), `run_w.sh`, `read_second.py`, `read_second_synth.txt`, `dry_cpu.py`, `dry_cpu.txt`, `container.json` (sha256 of 83 container files), `SPEC.md`, `LINES-DRAFT.md`.

## Commands

    ./run_w.sh ref gate                       # before the seal. Writes ref.json, gate.pass
    mv LINES-DRAFT.md LINES.md                # after editing it
    shasum -a 256 LINES.md SPEC.md second.py read_second.py run_w.sh container.json ref.json gate.pass > SEAL.sha256
    D=/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2; T=$D/..; T=$(cd $T && pwd)
    shasum -a 256 $D/V/lot2.json $D/V/confirm.npz $D/S/structure.py $D/S/struct.npz $D/H/derived.py $D/G/gain.py $D/G/fit_lot.json $D/F/fixed.py $D/L/level.py $D/L/jets.py $D/L/quad.py $D/N/lot.json $T/frozen/frozen.py $T/curv/curv.py >> SEAL.sha256
    ./run_w.sh run
    python -B read_second.py > read_second.txt

`second.py` must not change after `ref`: `gate` and `run` refuse another code.

## Card seconds, *estimated*

| stage | seconds | basis |
|---|---:|---|
| ref | done | 114 s (failed) and 203 s (passed), *measured* |
| gate | 80 | V's gate took 61 s with 40 networks; here 25, 55 solo passes, one more model |
| run | 320 | V took 14 s a window for 60 networks; here 45, 5 roads and 55 solo passes of half a network on average, 17 to 18 s, and 40 s of loading |

Caps in the launcher: 600 s for `ref`, 280 s for `gate`. Memory: 3 models of 28 blocks, 4 for a few seconds in `gate`, *estimated* 8 to 10 GB.

## Choices the brief left open

1. **A third stage, `ref`.** The build logged 28 stream errors on its calibration windows. They need all 128 windows, too long for the gate. It prints and saves relative gaps only.
2. **CUT reads the stored first-position key and value**, like the coded groups. The container keeps them whole, so they belong to its structure.
3. **NORESP on a partial set** removes the answer of the original groups too, as the brief's formula says.
4. The .5 b/w damage sizes printed beside W's are those of `../S/struct.npz`, first lot. V stored none.

## Checked on the CPU (`dry_cpu.txt`, `read_second_synth.txt`)

- **Loader on the real container, random tokens**: the 28 block exits are identical to those of the recipe's own model (`load_sink`, then `load_recon`), gap 0, at 1,024 and 2,048 tokens. With the stored value of one block ignored the gap is .14.
- **The gate on the real container, set `full` only, random tokens**: every check passes, identities within 2e-7 nat. Sizes as announced.
- **Toy container in the same file format**: `ref`, `gate`, `run` and the reader end to end; seven planted faults stop them. With the coded weights set to their own CUT, CUT gives REAL within 5e-7 nat in the five sets.
- **Reader**: 19 planted cases, the pairing with V, the threshold edges.

Not checked: the five sets on the real container; the networks on MPS.

`torch.linalg.svd` on this Mac does not converge on 16 of the 56 q and k matrices. The code uses numpy's.

## The stage `ref`, two runs (*measured*, `log/ref.log`)

- **Run 1 failed**: relative gap .25 at block 2. The cause was my definition of the teacher, the plain original. The build's teacher runs through the hooks of `sink.py`: its first position is stored too, so from the exit of block 2 on both streams share it. With the plain original, the first position, whose norm is very large, adds an error the build never saw.
- **Run 2 passed**: gap 0 at the 28 blocks. The same run with the plain original as teacher: 0 at blocks 0 and 1, +.25 at blocks 2 and 3, falling to +.0016 at block 27.
- The loader, the container, CUT and the networks did not change. Only `do_ref` did, with two helpers, `firsts` and `teacher`.
