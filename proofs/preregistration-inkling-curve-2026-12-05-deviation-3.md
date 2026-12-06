# Deviation 3 to the prereg of the Inkling 2 Mini size ladder, 2026-12-05

Written at 13:36, before any unsloth file was read. The prereg and deviations 1 and 2 are not edited.

unsloth pushed its repository again on 2026-11-23 (head `8078d149`), after our reading of 2026-11-22 at revision
`ae9327c5`. Every UD file has another sha256 and is 1,280 bytes larger, and the message queries are now stored one
a loop layer (`blk.L.loop_msg_query.weight`) where the files of 2026-11-22 stored two merged tensors. The first
read of UD-IQ1_S failed on that: `ggufmap.load_for_param` passed no config to the stacking path. It now passes the
text config, as `ggufmap.verify` always did.

So UD-IQ2_XXS and UD-Q2_K_XL do not keep their rows of 2026-11-22 on the curve. They are downloaded at today's
head and read like the six others, and the eight unsloth points are files of the same revision. The rows of
2026-11-22 stay in the report beside the new ones, as a reading of what the push changed.
