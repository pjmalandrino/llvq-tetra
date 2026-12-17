# The paper rebuilds from the measurements: figures are generated from
# docs/data/*.csv and data/echelle-formats.csv, the hand-typed tables are
# checked against the same CSVs, then latexmk compiles. `make` does all
# three, and `check` is not optional: a table that drifts from its CSV must
# fail the build, not the review.
# The shared layout lives beside the papers; the trailing colon keeps TeX's own paths.
export TEXINPUTS := ../paper-style:
.PHONY: all figures check pdf arxiv clean prose

all: figures check pdf

figures:
	python3 scripts/make_figures.py

check:
	python3 scripts/check_tables.py

pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

# The tarball arXiv wants: main.tex with its \input sections, the compiled
# bibliography, the generated figures and the style file. arXiv runs pdflatex
# itself, not our figure script. The bundle is then compiled alone in an
# empty directory, three passes and no bibtex, and the target fails on an
# unresolved reference.
arxiv: all
	@rm -rf arxiv && mkdir -p arxiv/src/figures arxiv/src/sections arxiv/check
	cp main.tex main.bbl ../paper-style/llvq-preprint.sty arxiv/src/
	cp sections/*.tex arxiv/src/sections/
	cp figures/*.pdf arxiv/src/figures/
	# macOS tar otherwise adds a binary ._x.tex beside every source and the
	# files' extended attributes; ustar and COPYFILE_DISABLE keep both out.
	cd arxiv/src && COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs \
		-czf ../arxiv-unfolding.tar.gz main.tex main.bbl llvq-preprint.sty sections figures
	# The same files as a zip, the form uploaded to arXiv. -X leaves out the
	# extra file attributes. The stand-alone compile below reads the zip.
	cd arxiv/src && zip -q -r -X ../arxiv-unfolding.zip main.tex main.bbl llvq-preprint.sty sections figures
	cd arxiv/check && unzip -q ../arxiv-unfolding.zip && export TEXINPUTS= && \
		for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || exit 1; done && \
		! grep -E "undefined|Citation .* undefined|Rerun to get" main.log
	@echo "wrote arxiv/arxiv-unfolding.zip and .tar.gz, the zip compiled alone in arxiv/check"

clean:
	latexmk -C main.tex
	rm -rf figures arxiv

# Prose check: the word lists of the humanizer skill, run by Vale on the
# detexed source. detex follows the \input sections.
prose:
	detex main.tex > ../paper-style/vale/unfolding.txt && cd ../paper-style/vale && vale --no-wrap unfolding.txt
