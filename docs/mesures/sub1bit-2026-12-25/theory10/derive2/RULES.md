# Rules for the three derivation agents (2026-12-30)

Context: research with SCUB on how a local compression error becomes a global KL loss in Qwen3-0.6B-Base.
Read first: `theory10/derive2/DERIVATION.md` (the main session's algebra), `theory10/frozen/LINES.md`,
`theory10/frozen/RESULTS.md`, `theory10/frozen/frozen.py`. All paths are under `/Users/pjmalandrino/llvq-sub1bit-runs/`.

Hard rules
- CPU only. No GPU, no MPS, no model weights loaded, no text window read. Never the WikiText-2 test split.
  Never the AutoQuant confirmation lot (second halves of validation chunks 64-127). Do not open anything under
  `autoquant/d/` except text files.
- You may READ result arrays already on disk (`theory10/frozen/s1.npz`, `s2.npz`, `s3.npz`, `theory10/curv/*.npz`)
  with numpy. Anything you compute from them is POST HOC and must be labelled so.
- Toys: float64, `torch.set_num_threads(2)`, run with `nice -n 10`, one computation at a time, each under 5 minutes.
  Read `uptime` first; wait if the 1-minute load is above 8. Python: `/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python`.
- Write only inside your own folder (`theory10/derive2/A`, `B` or `C`). Edit no existing file. Do not touch
  `FINDINGS.md`. No git command that writes, no push. Stop no process you did not start.
- Do not fit a constant to the 12 panels. The factor 1.48 is not to be used.
- Documents in English, no em dash, fact first, one idea a sentence. Label every number *toy*, *computed* (from
  arrays on disk, post hoc) or *estimated*. Separate PROVEN, OBSERVED ON TOYS, CONJECTURED.
- Be frank. A negative or empty result is a result: say why, and what follows from it.
- Read the clock with `date` before writing any time.

Deliverable: `RESULT.md` in your folder, verdict first, at most 150 lines, plus the scripts and their outputs.
Your last message: the verdict in five lines, the key numbers, what is proven against what is conjectured, the
measurement you would ask of the real model (specified, NOT run), and the file paths. Time box: about 50 minutes.
