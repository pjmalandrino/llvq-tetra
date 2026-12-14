# Fixtures

`ollama-openapi.yaml` is `docs/openapi.yaml` of `ollama/ollama` at commit
`6362e0a30887bdd4f69e07a94e8a513383576204` (branch `main`, 2026-11-06), unmodified.
`ollama-LICENSE` is that repository's MIT license, which covers it. `tests/openapi.rs` reads it
to check that every Ollama route `llvq` serves exists there with the same method and the same
required request fields.

`inkling2-mini-llvq-files-v0.1.6.json` is the root `llvq-files.json` of release 0.1.6 for
`inkling2:mini` (LLVQ_S): the index the library pinned on 2026-12-06 (sha256 1e9314db) with the block
drafter's two files added (`ops/inkling/files_index.py --drafter head`). `tests/pull_files.rs` reads it.
