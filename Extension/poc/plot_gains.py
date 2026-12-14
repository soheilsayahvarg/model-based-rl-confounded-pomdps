"""Recreate the environment contrasts from per-fit selections and simulator values."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import t


def gains(directory, experiment, selector, n_seeds):
    data = json.loads((directory / f"results_{experiment}.json").read_text(encoding="utf-8"))
    rows = [r for r in data["records"] if r["N"] == 128000]
    grouped = {e: [] for e in range(1, 6)}
    switches = []
    for row in rows:
        old = row["picks"][selector + "_six"]
        new = row["picks"][selector + "_learned"]
        assert new in (old, "learned_bc")
        gain = row["truth"][new] - row["truth"][old]
        delta = row["regrets"][selector + "_six"] - row["regrets"][selector + "_learned"]
        assert abs(gain - delta) < 1e-12
        if new != old:
            switches.append(gain)
        grouped[row["environment_seed"]].append(gain)
    assert all(len(group) == n_seeds for group in grouped.values())
    print(experiment, selector, "switches:", len(switches), "of", len(rows),
          "conditional gain:", mean(switches), "range:", (min(switches), max(switches)))
    return [mean(group) for group in grouped.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Extension/experiments"))
    parser.add_argument("--out", type=Path, default=Path("../gains.pdf"))
    args = parser.parse_args()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.20))
    fig.subplots_adjust(left=.077, right=.985, bottom=.26, top=.76, wspace=.16)
    colours = ("#006665", "#A44016")
    for ax, score, title in zip(axes, ("full", "plugin"), ("Pessimistic", "Plug-in")):
        aligned = gains(args.data, "external_validity", score, 10)
        reversed_ = gains(args.data, "reward_reversal", score, 5)
        deltas = [a-b for a, b in zip(aligned, reversed_)]
        print(title, mean(aligned), mean(reversed_), "paired difference:", mean(deltas),
              "half-width:", t.ppf(.975, 4)*stdev(deltas)/sqrt(5))
        ax.set_title(title, fontsize=10, pad=5)
        ax.set_xlim(-.325, .425)
        ax.set_ylim(5.55, .45)
        ax.set_xticks([-.3, -.2, -.1, 0, .1, .2, .3, .4],
                      ["−.3", "−.2", "−.1", "0", ".1", ".2", ".3", ".4"])
        ax.set_yticks(range(1, 6), [f"E{i}" for i in range(1, 6)] if score == "full" else [""]*5)
        ax.grid(axis="x", color="#E5E8EB", lw=.6)
        ax.axvline(0, color="#5F6770", lw=.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, labelsize=8)
        for i, (a, b) in enumerate(zip(aligned, reversed_), 1):
            shift = .23 if abs(a - b) < .02 else 0
            ax.plot([a,b], [i-shift,i+shift], color="#ACB6C0", lw=1.5, zorder=2)
            ax.plot(b, i+shift, marker="D", color=colours[1], ms=5.1, zorder=3)
            ax.plot(a, i-shift, marker="o", color=colours[0], ms=5,
                    markeredgewidth=.55, markeredgecolor="white", zorder=4)
    handles = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=5)
               for m, c in zip(("o", "D"), colours)]
    fig.legend(handles, ["Original rewards", "Reversed rewards"], loc="upper center", ncol=2,
               handlelength=1, columnspacing=2, handletextpad=.45, borderaxespad=.05, frameon=False)
    fig.text(.53, .028, "Mean change in policy value after adding the clone", ha="center", size=9)
    fig.savefig(args.out, metadata={"CreationDate": None, "Creator": "Matplotlib"})


if __name__ == "__main__":
    main()
