# RESULT of experiment X: preparation only

Written 2026-12-31. The gate ran once on the card and passed. **No loss, no price and no value of a group on a real window is known.** Nothing is sealed.

## Files

`inplace.py` (stages `gate`, `run`), `run_x.sh`, `read_inplace.py`, `read_inplace_synth.txt`, `dry_cpu.py`, `dry_cpu.txt`, `SPEC.md`, `LINES-DRAFT.md`, `gate.pass`, `log/gate.log`.

## Commands

    cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/X
    mv LINES-DRAFT.md LINES.md                # after editing it
    shasum -a 256 LINES.md SPEC.md inplace.py read_inplace.py run_x.sh gate.pass > SEAL.sha256
    python -B -c "import inplace as i; [print(i.sha(p), p) for p in i.OUTSIDE]" >> SEAL.sha256
    ./run_x.sh run
    python -B read_inplace.py > read_inplace.txt

`inplace.py` must not change after the gate. `python` is `/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python`. If anything imported changed, the gate runs again in 84 s.

## Card seconds

| stage | seconds | basis |
|---|---:|---|
| gate | 84 | *measured* |
| run | about 780 | *estimated*: 42 s a window, *measured* in the gate, about 5 s of identities a window, 30 s of loading |

Memory: 20.8 GB held by MPS after the gate, *measured*. The gradient keeps the whole graph.

## Checked

- **Gate, on MPS, all checks pass** (`log/gate.log`). Identities within 6e-7 nat. Every network finite.
- **GRAD.** Central differences on (12, v+o) and (20, MLP): 3e-5 and 5e-4 relative. With AutoQuant's own conventions, on two of its windows, against `R.npz`: 4e-6 relative over the 84 groups.
- **CPU, tiny model** (`dry_cpu.txt`): the gate, the stage `run` and the reader end to end; two planted faults fail the gate, a wrong `second.npz` stops the run. Groups whose coded weights are the original's have TRUE, GRAD and SOLO 0 within 3e-7 nat. For a small error in a damaged network, GRAD equals TRUE. When all errors are small, GRAD - SOLO gives TRUE with R1 .9992.
- **Reader**: 7 planted cases.

## Choices the brief left open

1. Block 0's attention is coded here, unlike in W. W's numbers are checked with it put back.
2. An added network, OWN, holds TRUE under the container's own first position. Reported, no verdict.
3. An added price, GRAD - SOLO. Reported, no verdict. It was chosen from the algebra, before any value was seen.

## Doubts

- The cross term of an attention's halves is in both halves' TRUE, CUTW and FSW, and in neither SOLO. On q+k and v+o part of what X2 measures is that term.
- With 84 groups, a difference of Spearman under about .05 may stay UNDECIDED. This is a guess, not a computed power.
