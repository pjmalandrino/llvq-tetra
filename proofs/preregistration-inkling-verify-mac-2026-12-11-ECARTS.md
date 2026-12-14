# Deviations from `preregistration-inkling-verify-mac-2026-12-11.md`

1. The effort. The prereg says effort 0.9 is "what the server uses when a request names none". That parenthesis is
   wrong: `llvq-runtime/src/inkling.rs` sends `none` when a client names no effort, and 0.9 only when an Ollama
   client asks to think. The method keeps 0.9, as written, because it makes the model write reasoning, which the
   reasoning kind needs. The chat and code generations therefore carry a thinking part before their text; the union
   is also given for the thinking and the text parts apart, as the prereg already asked.
2. The generation run also writes, for every position read, the four hidden states the block drafter reads and the
   normed embedding of the token read (`inkverify gen --taps`), for the acceptance reading of
   `preregistration-inkling-brouillon-mac-2026-12-11.md`. The recorded forward of a prompt is one call
   (`Inkling::forward` with the visits recorded) instead of the served piece reader; every prompt is under one piece
   of 512, so the two read the prompt the same way.
3. Machine state at the start of the verify run: load 4.4 and the GPU at 29 to 37 % busy with desktop applications
   of the operator (ChatGPT/Codex renderer), not idle. The rounds alternate, so a ratio within a round shares the
   load; the absolute times are slower than a quiet machine's.
