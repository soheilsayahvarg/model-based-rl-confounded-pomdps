# Candidate-Set Sensitivity of Proximal Pessimistic Policy Selection

Soheil Sayah Varg, Mahdi Shirinbayan, Mahdi Ostadmohammadi, and Amirhomayoon Sharifizade

[arXiv record](https://arxiv.org/abs/2611.36443) ·
[Revision 2 source](Extension/paper/workshop_draft.tex) ·
[Build the paper](Extension/paper/README.md) ·
[Verify and reproduce the experiments](Extension/paper/REPRODUCE.md)

This study examines how candidate construction affects a heuristic offline
policy selector in confounded partially observable environments. At the
largest sample size, adding a behavior-cloned candidate improves pessimistic
selection in the original synthetic design. Across five new environments,
adding the candidate with calibration held fixed reduces mean regret from
0.2607 to 0.0396. Under reward reversal, candidate addition increases mean
regret in four of the five tested environments for the pessimistic selector.
The paired comparisons also track the effect on plug-in selection. Separate
fixed-policy experiments vary the ridge schedule, horizon, stage penalties,
and logging distribution. A single-decision illustration using public
International Stroke Trial outcomes finds no resolved survival-value
difference.

The study examines a heuristic selector with an incomplete instrument and
an unrestricted bridge class. Its bridge estimator follows the
[framework of Hong, Qi, and Xu (ICML 2024)](https://proceedings.mlr.press/v235/hong24d.html).

## Quick start

From the repository root, run these commands with Python 3.10 or later.

```sh
python -m pip install -r Extension/requirements.txt
python tools/check_artifact.py
```

The checks cover scientific invariants and the reported synthetic results
using committed artifacts. The [reproduction guide](Extension/paper/REPRODUCE.md)
links each table to its data and script and gives the commands for the optional
IST check and fresh experiment runs.

## Repository layout

| Path | Contents |
| --- | --- |
| [`Extension/paper/`](Extension/paper/) | Current LaTeX manuscript, build instructions, and reproduction guide |
| [`Extension/src/`](Extension/src/) | Environments, estimators, and pessimistic optimization |
| [`Extension/poc/`](Extension/poc/) | Experiment drivers and verification scripts |
| [`Extension/experiments/`](Extension/experiments/) | Recorded experiment outputs, including per-fit results |
| [`Extension/data/ist/`](Extension/data/ist/) | Dataset provenance, license, and download instructions |
| [`archive/`](archive/) | Course submissions and the earlier manuscript |
