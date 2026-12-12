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

E4. Levers the prereg does not list. After the coordinator's census request (GB/s of each big kernel against the
usable bandwidth), the night measured the usable bandwidth (388 GB/s read) and built levers it had not foreseen:
`x_perm` (activation permuted for contiguous reads in the MoE dot), `down_r2` and `down_r4` (two or four output rows
a threadgroup in MoE down), `gu_r2` and `gu_r4` (two or four rows a simdgroup in gate/up), `attn_r2` (two rows a
simdgroup in the BF16 attention products and out). All are class A and go through the prereg's class A rule (twin
test with a mutant, logits of the alternated run equal to the all-off run, median ratio at most 0.99 and at least 70 %
of rounds faster). Rounds are blocks of 4 steps in one process, as in ab2.

E5. A second form of lever 7. `attn_q8` was first read with one row a simdgroup (ratio 0.9389, not kept). Its kernels
were then rewritten with two rows a simdgroup, the same arithmetic for each row: the logits on the KL text are equal to
the first form's bit for bit, so the KL reading carries over. The second form was read in a new alternated run
(abq8r2, ratio 0.9053) and is the one the rule keeps. Both reads are in the journal.

E6. The int8 values of lever 7 come from the shared packer of the CUDA lever (`inkling/attn_q8.rs`, commit
4fb8849a): affine, one f16 scale and bias a group of 64 along the input, where the prereg says one scale a row
group. With it, the Mac and CUDA levers carry the same int8 values (digest d4cb2bf2...).

E7. More levers the prereg does not list, all class A and read under the same rule: `top8_par` (the expert
selection by a parallel count, the weight sum in the served order), `glue_unroll` (the message-gate and router loads
issued four strides ahead, the sums in the same order) and `scores_unroll` (the attention scores' key loads issued
eight at a time ahead of each position's fma chain). Each has a twin test and one mutant.

E8. Final reads with several levers on at once. The prereg reads one lever at a time. ab6 and ab7 read the class A set
and the class A set with `attn_q8` against all off, at a 32-token and a 2,048-token prompt, so the night's sum is
measured, not added up from the single reads.

E9. Levers 2 to 5 of the prereg (`kv_direct`, `rot_f32`, `top8_sel`, `dev_argmax`) were not built. After lever 1 the
coordinator asked for the bandwidth census and the multi-row kernels first; the night went to E4 and E7 and did not
come back to them. Their predictions stay unread.

E10. Defaults. By the decision rule, every kept class A lever becomes the default of its switch on the branch:
`gu_dev`, `gu_r2`, `down_r2`, `attn_r2`, `top8_par`, `glue_unroll`, `scores_unroll`. The rule would also make
`attn_q8` (class B, ratio 0.9053 and KL 0.00094 against the rule's 0.92 and 0.005) a default; on the coordinator's
instruction it stays strictly opt-in, off and behind `LLVQ_NIGHT_ATTN_Q8`, because serving a class B lever is the
operator's decision. The defaults were flipped after the last read; every read of the journal ran with all of them
off but `gu_dev`, so in the raw files `flip_<lever>` turns a lever on.
