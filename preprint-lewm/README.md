# Preprint: a JEPA world model at two bits per weight

`main.tex` is the preprint on LeWM (PushT) quantized to about 2 bits per weight,
lattice codes against scalar GPTQ. It reports the four preregistered campaigns
LEWM-G, LEWM-C, LEWM-R and LEWM-P (journals in `docs/mesures/lewm-*.txt`,
preregistrations in `proofs/preregistration-lewm-*.md`).

```bash
make          # figures from docs/mesures/lewm-*-brut/*.json, then the PDF
make frames   # assets/fig_frames.png, needs the planning videos under ~/lewm-work
make arxiv    # arxiv/arxiv-lewm.tar.gz, compiled alone before it is declared written
```

Not posted yet; `arxiv-metadata.txt` is the submission sheet. `make prose` runs Vale with the word lists of the humanizer
skill on the detexed source.
