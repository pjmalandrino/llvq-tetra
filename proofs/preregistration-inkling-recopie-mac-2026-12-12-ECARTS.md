# Deviations: preregistration-inkling-recopie-mac-2026-12-12.md

1. Control 3, machine load. From about 10:15 to 10:30, during timed rounds 1 and 2 of the bench, processes outside
   the guard (clang builds and a Brave renderer) pushed the load average to 119.6 (`bench.load`, one line a
   minute). The arms of a round are interleaved, so the ratios stay formed round by round, but the absolute tok/s of
   the bench (plain 23.8 to 27.5) is below the unloaded plain speed (32 to 36 in the dev runs). No round was dropped.
2. The known flaw of the prereg happened. On `edit`, the model writes about 250 tokens of reasoning before the file
   (`mem/mem-copy.json`, decoded), and the files are 1,913 and 1,669 tokens long, so the 512-token cap stops inside
   the first quarter of the file. The `edit` row measures the preamble plus the file's head, not a rewrite. A second
   prereg, `preregistration-inkling-recopie-edit-mac-2026-12-12.md`, measures `edit` to the end of the file. It was
   written after seeing this bench, so it adds a measurement and does not replace this one.
