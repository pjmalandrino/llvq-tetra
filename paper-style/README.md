# The layout the three preprints share

`llvq-preprint.sty` is the two-column layout of `paper/` (Unfolding), `paper2/` (Tetra) and `preprint-lewm/` (LeWM).
A paper loads it after `\documentclass[9pt,letterpaper,twocolumn]{extarticle}`, sets its title with `\preprinttitle`,
`\preprintrunning` and `\preprintlabel`, and opens with `\titleblock{<abstract>}`.

Each paper's Makefile puts this directory on `TEXINPUTS`. Each `make arxiv` copies the style file into the bundle and
compiles the bundle alone, with `TEXINPUTS` emptied, so a bundle that needs this directory fails before it is uploaded.

The text is 7.06 in wide and a column 3.39 in. The figure scripts draw at those two widths, in sans type like the
captions. A float that spans both columns lands at the top of the page after the one it is declared on, so it is
declared a page before the text that reads it.

`vale/` holds the prose check: the word lists of the humanizer skill as a Vale style. Each paper's `make prose` detexes
its source into `vale/` and runs it.
