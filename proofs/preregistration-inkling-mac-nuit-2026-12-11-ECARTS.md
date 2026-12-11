# Deviations from the prereg of the night of 2026-12-11

The prereg (`preregistration-inkling-mac-nuit-2026-12-11.md`, sha256 71fbf9ca, OpenTimestamps) is not edited. What
the night did differently is written here, in the order it happened.

E1. Order of the levers. The prereg builds lever 1 (`gu_dev`) first, then 2 to 6. Lever 6 (`bar_merged`, the glue's
block residual in one pass) was built second and read in the same alternated run as lever 1, because both are kernel
twins with the same identity check and one run reads both. The rule applied to each is the prereg's.

E2. A mutant binary in the first reads. `cargo test --test <name>` relinks the package's binaries, so the build of the
mutants replaced `target/release/inkrun`. The first alternated run (`ab1`) and the first one-lever runs (`id-*`) ran
that binary, with the mutants of both levers inside, and their logits moved. They are kept in the raw directory and not
used. The read that counts is `ab2`, on a binary rebuilt from the reverted source, whose logits equal the all-off run
of the same length. From then on, inkrun is rebuilt after every test build.

E3. The twin test of the MoE call got stronger data. Its synthetic gain scales were dyadic (0.5 to 2.0 in steps of
0.25), under which `acc * g * inv` and `acc * (g * inv)` often round alike. They now have full mantissas. The served
kernels pass the stronger test too.
