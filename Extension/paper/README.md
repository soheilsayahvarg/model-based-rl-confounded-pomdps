# Current preprint

[Candidate-Set Sensitivity of Proximal Pessimistic Policy Selection](workshop_draft.tex)
uses the LaTeX `article` class and has an inline bibliography. The source matches
the `main.tex` prepared for revision 2 of the [arXiv preprint](https://arxiv.org/abs/2611.36443).

From this directory, run the two LaTeX passes needed to resolve references.

```sh
pdflatex -interaction=nonstopmode -halt-on-error workshop_draft.tex
pdflatex -interaction=nonstopmode -halt-on-error workshop_draft.tex
```

To use the same Tectonic bundle as the reference build, run:

```sh
tectonic --bundle https://data1.fullyjustified.net/tlextras-2022.0r0.tar --untrusted workshop_draft.tex
```

The output is `workshop_draft.pdf`. The reference build has 14 pages and 9 tables.
See the [reproduction guide](REPRODUCE.md)
for the data and scripts behind the paper, or the [manuscript archive](../../archive/manuscript/)
for the earlier draft.
