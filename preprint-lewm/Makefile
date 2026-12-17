# The preprint rebuilds from the committed raw reports. `frames` needs the
# planning videos under ~/lewm-work and is run by hand; its PNG is committed.
PY ?= $(HOME)/lewm-work/.venv/bin/python
.PHONY: all figures frames pdf clean prose
all: figures pdf
figures:
	$(PY) scripts/make_figures.py
frames:
	$(PY) scripts/make_frames.py
pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
clean:
	latexmk -C main.tex
	rm -rf figures

# Prose check: the word lists of the humanizer skill, run by Vale on the detexed source.
prose:
	detex main.tex > vale/main.txt && cd vale && vale --no-wrap main.txt
