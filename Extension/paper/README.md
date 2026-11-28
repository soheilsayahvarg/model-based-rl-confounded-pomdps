# Current preprint

[Candidate-Set Sensitivity of Proximal Pessimistic Policy Selection](workshop_draft.tex)
uses the LaTeX `article` class and has an inline bibliography.

From this directory, run the two LaTeX passes needed to resolve references.

```sh
pdflatex -interaction=nonstopmode -halt-on-error workshop_draft.tex
pdflatex -interaction=nonstopmode -halt-on-error workshop_draft.tex
```

The output is `workshop_draft.pdf`. See the [reproduction guide](REPRODUCE.md)
for the data and scripts behind the paper, or the [manuscript archive](../../archive/manuscript/)
for the earlier draft.
