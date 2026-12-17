# The preprint rebuilds from the committed raw reports. `frames` needs the
# planning videos under ~/lewm-work and is run by hand; its PNG is committed.
PY ?= $(HOME)/lewm-work/.venv/bin/python
# The shared layout lives beside the papers; the trailing colon keeps TeX's own paths.
export TEXINPUTS := ../paper-style:
.PHONY: all figures frames pdf arxiv clean prose
all: figures pdf
figures:
	$(PY) scripts/make_figures.py
frames:
	$(PY) scripts/make_frames.py
pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
# The tarball arXiv wants: the source, the generated figures, the committed
# frame strip and the compiled bibliography. arXiv runs pdflatex itself, not
# our figure script. The bundle is then compiled alone in an empty directory,
# three passes and no bibtex, and the target fails on an unresolved reference.
arxiv: all
	@rm -rf arxiv && mkdir -p arxiv/src/figures arxiv/src/assets arxiv/check
	cp main.tex main.bbl ../paper-style/llvq-preprint.sty arxiv/src/
	cp figures/*.pdf arxiv/src/figures/
	cp assets/fig_frames.png arxiv/src/assets/
	# macOS tar otherwise adds a binary ._x.tex beside every source and the
	# files' extended attributes; ustar and COPYFILE_DISABLE keep both out.
	cd arxiv/src && COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs \
		-czf ../arxiv-lewm.tar.gz main.tex main.bbl llvq-preprint.sty figures assets
	# The same files as a zip, the form uploaded to arXiv. -X leaves out the
	# extra file attributes. The stand-alone compile below reads the zip.
	cd arxiv/src && zip -q -r -X ../arxiv-lewm.zip main.tex main.bbl llvq-preprint.sty figures assets
	cd arxiv/check && unzip -q ../arxiv-lewm.zip && export TEXINPUTS= && \
		for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || exit 1; done && \
		! grep -E "undefined|Citation .* undefined|Rerun to get" main.log
	@echo "wrote arxiv/arxiv-lewm.zip and .tar.gz, the zip compiled alone in arxiv/check"

clean:
	latexmk -C main.tex
	rm -rf figures arxiv

# Prose check: the word lists of the humanizer skill, run by Vale on the detexed source.
prose:
	detex main.tex > ../paper-style/vale/lewm.txt && cd ../paper-style/vale && vale --no-wrap lewm.txt
