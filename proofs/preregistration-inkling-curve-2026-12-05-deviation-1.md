# Deviation 1 to the prereg of the Inkling 2 Mini size ladder, 2026-12-05

Written before the first measurement, after the prereg was timestamped (sha256 `d3d68bf7...e033d7`). The prereg is
not edited. Nothing had been measured: only the header of the native file had been read.

## What the prereg got wrong

It says a native layer of experts weighs 0.653 GB. That is the mean. The header of the native file says: layers 0 to
19 are NVFP4, 0.573 GB a layer (4.5 bits a weight); layers 20 to 23 are FP8, 1.051 GB a layer (8.25 bits). Its
reason for leaving int4 out, "the native experts are 4-bit already", is false for layers 20 to 23.

## What changes

1. Layers 20 to 23 take a third form, int4 g128, 0.541 GB a layer (4.25 bits, *computed*). It is written from the
   native FP8 values by the rule of `llvq-llm/src/embedquant.rs` `quantize_affine`: groups of 128 along the input
   dimension, the group's minimum as bias and its range over 15 as scale, both rounded to f16. No calibration.
2. A step moves one layer up one form: lattice to native for layers 0 to 19; lattice to int4, then int4 to native,
   for layers 20 to 23. That is 28 steps, so the rungs above the served file are `k01` to `k28`.
3. The steps are ordered by decreasing KL bought a GB, not by decreasing KL: the layers no longer cost the same. The
   KL of a form is still read with that layer alone coded, on windows 8 to 11: 24 lattice arms and 4 int4 arms. The
   second step of a layer never comes before its first.
4. The rungs are read in this order: the served file (control C2), the three rungs below it, the rung that faces
   each unsloth file (our largest that is not larger), then every other rung. Every rung read is reported.

Sizes follow the same rule as in the prereg: the served pair on disk, 8.143 GB, plus what each changed layer weighs
in its new form minus its 0.260 GB in the lattice code.

Everything else stands: the text, the windows, the teacher, the measure, the controls, the rival files.
