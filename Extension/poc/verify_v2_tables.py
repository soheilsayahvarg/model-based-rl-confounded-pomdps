"""Recompute the four v2 tables from the archived experiment records."""

import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

from scipy.stats import t


DEFAULT_TEX = Path(__file__).resolve().parents[1] / "paper" / "workshop_draft.tex"


def load(root, run, phase="Extension"):
    path = root / phase / "experiments" / f"results_{run}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def cells(values):
    return " & ".join(values) + r" \\"


def decimal(value, digits=4):
    if abs(value) < 0.5 * 10**-digits:
        value = 0.0
    return f"${value:.{digits}f}$"


def interval(values):
    halfwidth = t.ppf(.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
    return f"${mean(values):.4f}\\pm {halfwidth:.4f}$"


def candidate_rows(root):
    designs = (
        ("learned_bc", "Original", "seed", (128000,)),
        ("external_validity", "Transfer", "environment_seed", (8000, 128000)),
        ("reward_reversal", "Reward reversal", "environment_seed", (128000,)),
    )
    for run, label, unit, sizes in designs:
        records = load(root, run)["records"]
        for size in sizes:
            fits = [record for record in records if record["N"] == size]
            grouped = groupby(sorted(fits, key=lambda fit: fit[unit]), key=lambda fit: fit[unit])
            pessimistic, plugin = [], []
            for _, group in grouped:
                regrets = [fit["regrets"] for fit in group]
                pessimistic.append(mean(row["full_six"] - row["full_learned"] for row in regrets))
                plugin.append(mean(row["plugin_six"] - row["plugin_learned"] for row in regrets))
            difference = [p - q for p, q in zip(pessimistic, plugin)]
            yield cells([label, f"{size:,}", str(len(difference)),
                         interval(pessimistic), interval(plugin), interval(difference)])


def regret_from_picks(result, picks):
    truth = result["v_true"]
    return mean(max(truth.values()) - truth[pick] for pick in picks)


def schedule_rows(root):
    for horizon, run, kappas in ((3, "regret_incomplete", (.5, 1, 1.5)),
                                 (6, "regret_horizon_T6", (1.5,))):
        result = load(root, run)
        grid = {(row["kappa"], row["N"]): row for row in result["rows"] if row["tau"] == 0}
        for kappa in kappas:
            values = []
            for size in (2000, 128000):
                row = grid[kappa, size]
                for field, picks in (("regret", "picks"), ("plugin_regret", "plug_picks")):
                    value = regret_from_picks(result, row[picks])
                    if not math.isclose(value, row[field], abs_tol=1e-10):
                        raise ValueError(f"{run}: inconsistent mean for {kappa=}, {size=}, {field}")
                    values.append(decimal(value))
            yield cells([str(horizon), decimal(kappa, 1), *values])


def stage_rows(root):
    for family, label in (("dense", "Dense"), ("dense_lowrank", "Rank two")):
        result = load(root, f"stage_selective_{family}_kappa15")
        grid = {(row["N"], row["arm"]): row for row in result["rows"]}
        for size in (2000, 128000):
            values = []
            for arm in ("full", "tail", "proj1", "projall", "plugin"):
                row = grid[size, arm]
                value = regret_from_picks(result, row["picks"])
                if not math.isclose(value, row["regret"], abs_tol=1e-10):
                    raise ValueError(f"{family}: inconsistent mean for {size=}, {arm=}")
                values.append(decimal(value))
            yield cells([label, f"{size:,}", *values])


def logging_rows(root):
    phase = "archive/coursework/Phase_5"
    for row in load(root, "coverage_sweep", phase)["coverage_sweep"]:
        yield cells([decimal(row["b_pref"], 0), decimal(row["coverage"], 3),
                     decimal(row["regret_pess"], 3), decimal(row["regret_plugin"], 3),
                     decimal(row["penalty_ratio"], 3)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory holding the archives")
    parser.add_argument("tex", type=Path, nargs="?", default=DEFAULT_TEX,
                        help="Preprint LaTeX source (defaults to the repository manuscript)")
    parser.add_argument("--write", action="store_true", help="Refresh table rows in the source")
    args = parser.parse_args()
    source = args.tex.read_text(encoding="utf-8")
    for label, rows in (("candidate", candidate_rows), ("schedule", schedule_rows),
                        ("stage", stage_rows), ("logging", logging_rows)):
        start = f"% BEGIN DATA {label}\n"
        end = f"% END DATA {label}"
        pattern = re.compile(re.escape(start) + "(.*?)" + re.escape(end), re.S)
        match = pattern.search(source)
        if match is None:
            raise ValueError(f"{label}: table markers missing")
        generated = "\n".join(rows(args.root)) + "\n"
        if args.write:
            source = source[:match.start(1)] + generated + source[match.end(1):]
        elif match[1] != generated:
            raise ValueError(f"{label}: result rows differ from archived data")
        print(f"{label}: {len(generated.splitlines())} rows checked")
    if args.write:
        args.tex.write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
