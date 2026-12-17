# The paper

*Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for
2-Bit LLM Weights*, arXiv:2609.02652. It is set in the two-column layout the
three preprints share, `../paper-style/llvq-preprint.sty`
(`extarticle`, 9 pt, letter paper).

## Build

```bash
make          # figures from the CSVs, the table check, then latexmk: main.pdf
make figures  # regenerate figures only
make arxiv    # arxiv/arxiv-unfolding.tar.gz, then compiled alone in arxiv/check
make prose    # Vale with the humanizer word lists, on the detexed source
make clean    # remove build artifacts, generated figures and the bundle
```

The Makefile puts `../paper-style` on `TEXINPUTS`. `make arxiv` copies the
style file into the bundle and compiles the bundle with `TEXINPUTS` emptied,
so a bundle that still needs the repository fails before it is uploaded.
`arxiv-metadata.txt` holds the title, abstract and comments line for the
submission form.

Requires MacTeX (`latexmk`, `pdflatex`, `detex`), Python 3 with matplotlib,
and `vale` for `make prose`.

## The contract

The paper rebuilds from the measurements, like everything else in the repo:

- **No number in a figure is typed by hand.** `scripts/make_figures.py`
  reads `docs/data/*.csv`, the same CSVs behind
  `docs/archive/publication-2026-08-07.md`, and every cell there traces to a
  dated, costed GPU job (`docs/data/jobs.csv`).
- **The layout scale is frozen.** `data/echelle-formats.csv` is
  `docs/data/echelle-formats.csv` as of commit `e2ab4314` (2026-08-21), the
  ten-arm run this paper reports. Later runs for paper 2 rewrote the file in
  `docs/data/` (tile 64, a Tetra48 row); both scripts read the frozen copy.
- **Every claim in the text carries its provenance** either inline
  (`docs/mesures/...` paths in table captions) or through the publication
  dossier. When editing a section, check the claim against the measurement
  file before changing a number.
- Reporting rules that must survive any edit (from the dossier's §7):
  AWQ speed is never compared *across stacks*: since 2026-08-17 the two
  within-stack ratios (×2.413 in vLLM, ×1.12 in ours) may sit side by side
  but never divide; the ×2.03 always carries its double formulation (~×1.4
  vs the corrected engine); speedups are medians of per-round ratios with
  ranges, never a third decimal; memory comparisons are whole-model b/param,
  embedding included.

## Layout

```
main.tex            preamble, title, abstract
sections/*.tex      one file per section
refs.bib            bibliography (provenance header inside: every field
                    checked 2026-08-08, six entries were wrong, two soft
                    spots named rather than hidden)
scripts/make_figures.py
scripts/check_tables.py   the table-versus-CSV check, run by `make`
data/echelle-formats.csv  the frozen layout scale
figures/            generated, not committed
arxiv/              `make arxiv` output, not committed
arxiv-metadata.txt  the arXiv submission sheet
```
