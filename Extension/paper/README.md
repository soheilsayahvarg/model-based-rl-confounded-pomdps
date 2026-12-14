# Current preprint

[Candidate-Set Sensitivity of Proximal Pessimistic Policy Selection](preprint.pdf)
is the reference PDF prepared for revision 2 of the [arXiv preprint](https://arxiv.org/abs/2611.36443).
It has 13 pages, one figure, nine tables and 17 references.

Keep [workshop_draft.tex](workshop_draft.tex) and [gains.pdf](gains.pdf) in
the same directory. These match `main.tex` and `gains.pdf` in the submission
archive. The bibliography is inline. The included figure lets you build
the paper without running any experiments.

From this directory, run the two LaTeX passes needed to resolve references.

```sh
pdflatex -interaction=nonstopmode -halt-on-error workshop_draft.tex
pdflatex -interaction=nonstopmode -halt-on-error workshop_draft.tex
```

To use the same Tectonic bundle as the reference build, run:

```sh
tectonic --bundle https://data1.fullyjustified.net/tlextras-2022.0r0.tar --untrusted workshop_draft.tex
```

Compare the resulting `workshop_draft.pdf` with [preprint.pdf](preprint.pdf).
Figure 1 is on page 3. Tables 1–5 appear in Appendix B, the stroke-trial
illustration is Table 6 in Appendix C, and Tables 7–9 appear in Appendix D.
See the [reproduction guide](REPRODUCE.md)
for the data and scripts behind the paper, or the [manuscript archive](../../archive/manuscript/)
for the earlier draft.
