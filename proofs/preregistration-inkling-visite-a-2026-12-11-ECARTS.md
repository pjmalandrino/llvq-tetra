# Deviations from the prereg of stage A of the visit study (2026-12-11)

The prereg is not edited. Each deviation is dated.

1. 2026-12-11, about 14:00 UTC. The job script's image guard failed on the right image. It piped `inkrun --visit-ab 0`
   into `grep -q` under `set -o pipefail`; `inkrun` exits 1 on that refusal by design, so the pipeline failed although
   the message matched. Two `l4x1` jobs stopped there, before any measurement: `6b1bfe947e960a4a63398812` (37 s) and
   `6b1c007c1d2c2e31c0b774d0` (9 s). The `l40sx1` job `6b1bfe867e960a4a63398796` was cancelled while it waited for a
   card, since it carried the same guard. The guard now ignores the exit code of `inkrun` and reads the message. The
   image (`822149da8102f68553def2e658cc71cfad650f95`, built at the prereg's commit), the arms, the rule and the
   predictions do not change. The job script is therefore one commit after the prereg. The reruns write to
   `-r2` folders.
