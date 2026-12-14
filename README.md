# Candidate-Set Sensitivity of Proximal Pessimistic Policy Selection

Soheil Sayah Varg, Mahdi Shirinbayan, Mahdi Ostadmohammadi, and Amirhomayoon Sharifizade

[Read the revised paper](Extension/paper/preprint.pdf) ·
[arXiv record](https://arxiv.org/abs/2611.36443) ·
[Revision 2 source](Extension/paper/workshop_draft.tex) ·
[Build the paper](Extension/paper/README.md) ·
[Verify and reproduce the experiments](Extension/paper/REPRODUCE.md)

What changes when an offline policy selector can choose a behaviour clone?
In our initial simulation, adding one candidate to six fixed policies closes
about 80% of the mean regret gap between pessimistic and plug-in selection
at 128,000 trajectories per fit. The fitted model and existing scores stay fixed.

Across five further environments at the same sample size, adding the clone
reduces mean pessimistic regret from 0.2607 to 0.0396 with calibration held
fixed. When rewards are reversed and the logger stays fixed, adding the clone
raises mean regret from 0.1372 to 0.2692. [Figure 1](Extension/paper/gains.pdf)
shows both selectors in each environment.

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
links the figure and all nine tables to their data and scripts and gives the commands for the optional
IST check and fresh experiment runs.

## Repository layout

| Path | Contents |
| --- | --- |
| [`Extension/paper/`](Extension/paper/) | Reference PDF, LaTeX source, figure, build instructions, and reproduction guide |
| [`Extension/src/`](Extension/src/) | Environments, estimators, and pessimistic optimization |
| [`Extension/poc/`](Extension/poc/) | Experiment drivers and verification scripts |
| [`Extension/experiments/`](Extension/experiments/) | Recorded experiment outputs, including per-fit results |
| [`Extension/data/ist/`](Extension/data/ist/) | Dataset provenance, license, and download instructions |
| [`archive/`](archive/) | Course submissions and the earlier manuscript |
