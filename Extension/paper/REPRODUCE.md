# Reproduce the preprint

The [current manuscript](workshop_draft.tex) is the source prepared for
arXiv revision 2.
Run the commands below from the repository root with Python 3.10 or later.

## Verify committed results

```sh
python -m pip install -r Extension/requirements.txt
python tools/check_artifact.py
```

This runs the scientific invariants, manuscript-number checks, and synthetic
sensitivity validations on the committed outputs. The revision 2 checker
reconstructs the paired scoring contrasts and the means from stored tabular
policy selections, and checks the logging table against the archived summary.
For the recorded numerical
environment, use Python 3.12.14 with NumPy 2.5.3 and SciPy 1.18.1.

```sh
python -m pip install -r Extension/requirements.txt -c Extension/constraints-reference.txt
```

## Match the tables to their artifacts

| Manuscript result | Recorded output | Experiment script |
| --- | --- | --- |
| Table 1, fixed candidates | [Regret](../experiments/results_regret_incomplete.json) | [run_regret_incomplete.py](../poc/run_regret_incomplete.py) |
| Table 2, learned candidate | [Learned-candidate results](../experiments/results_learned_bc.json) | [run_learned_bc.py](../poc/run_learned_bc.py) |
| Table 3, transferred calibration | [Across-environment results](../experiments/results_external_validity.json) | [run_external_validity.py](../poc/run_external_validity.py) |
| Table 4, reward reversal | [Reward-reversal results](../experiments/results_reward_reversal.json) | [run_reward_reversal.py](../poc/run_reward_reversal.py) |
| Table 5, paired scoring contrasts | Per-fit records behind Tables 2–4 | [verify_v2_tables.py](../poc/verify_v2_tables.py) |
| Table 6, IST illustration | [Aggregate IST results](../experiments/results_ist_policy_selection.json) | [run_ist_policy_selection.py](../poc/run_ist_policy_selection.py) |
| Table 7, ridge schedule and horizon | [Three stages](../experiments/results_regret_incomplete.json), [six stages](../experiments/results_regret_horizon_T6.json) | [run_regret_incomplete.py](../poc/run_regret_incomplete.py), [run_regret_horizon.py](../poc/run_regret_horizon.py) |
| Table 8, stage-specific penalties | [Dense transitions](../experiments/results_stage_selective_dense_kappa15.json), [rank-two transitions](../experiments/results_stage_selective_dense_lowrank_kappa15.json) | [run_stage_selective.py](../poc/run_stage_selective.py) |
| Table 9, logging distribution | [Logging sweep](../../archive/coursework/Phase_5/experiments/results_coverage_sweep.json) | [run_coverage_sweep.py](../../archive/coursework/Phase_5/poc/run_coverage_sweep.py) |
| Optimizer-budget check | [Optimizer results](../experiments/results_optimizer_budget.json) | [run_optimizer_budget.py](../poc/run_optimizer_budget.py) |
| Historical oracle diagnostic | [Oracle-candidate results](../experiments/results_bc_candidate_retest.json) | [run_bc_candidate_retest.py](../poc/run_bc_candidate_retest.py) |

## Check the IST results

The [public corrected dataset](../data/ist/README.md) has a separate ODC-By
1.0 license. The downloader retrieves the public CSVs and records provenance.
The repository includes aggregate results.

```sh
python Extension/poc/fetch_ist.py
python tools/check_artifact.py --with-ist
```

## Run fresh experiments

Use a disposable checkout because the drivers overwrite their result JSON
files. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for the fresh runs.
Run the learned-candidate experiment before the transfer, reversal, optimizer,
and IST runs, which read its calibration or results.

```sh
python Extension/poc/run_learned_bc.py
python Extension/poc/run_external_validity.py
python Extension/poc/run_reward_reversal.py
python Extension/poc/run_optimizer_budget.py
python Extension/poc/fetch_ist.py
python Extension/poc/run_ist_policy_selection.py
```

The learned-candidate, transfer, reversal, and IST runs perform 80, 100, 25,
and 40 fits, respectively. The optimizer check uses 20 fits.

To regenerate the fixed-policy diagnostics, use these commands in a
POSIX shell with the same thread settings:

```sh
python Extension/poc/run_regret_incomplete.py
HORIZON=6 SCHEDULES=C python Extension/poc/run_regret_horizon.py
FAMILY=dense SCHED=kappa=1.5 python Extension/poc/run_stage_selective.py
FAMILY=dense_lowrank SCHED=kappa=1.5 python Extension/poc/run_stage_selective.py
python archive/coursework/Phase_5/poc/run_coverage_sweep.py
```

The horizon command regenerates the schedule reported in the article. The
historical oracle driver is linked in the table above.
