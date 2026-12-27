"""Figure 8: PureMagic efficiency improvement over bus routing.

For each circuit and each weight limit (omega = 1 and omega = inf), the bar shows
the fractional efficiency gain of PureMagic scheduling over a bus-routing layout
(efficiency is inverse spacetime volume).  The improvement is larger at omega = 1,
where single-operator products and the larger PureMagic cultivation area enable
more parallelism.
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from paper_plotting import direction_indicator, figsize, gmean, save, setup
from common import cached_run, circuit_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()
    setup(latex=not args.no_latex)
    circuits = circuit_set(args.full)

    improvements = {1: [], math.inf: []}
    for name in circuits:
        for omega in (1, math.inf):
            bus = cached_run("eff", name=name, omega=omega, mode="bus")
            pm = cached_run("eff", name=name, omega=omega, mode="puremagic")
            improvements[omega].append(bus.volume_median / pm.volume_median - 1)

    x = np.arange(len(circuits))
    w = 0.4
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    ax.bar(x - w / 2, improvements[1], w * 0.9, color="#EE6677", label=r"$\omega=1$")
    ax.bar(x + w / 2, improvements[math.inf], w * 0.9, color="#CCBB44",
           label=r"$\omega=\infty$")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylabel("Efficiency improvement over bus")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in circuits], rotation=45, ha="right")
    ax.legend(frameon=False, loc="best")
    direction_indicator(ax, "up", "better")
    save(fig, "fig8-efficiency-improvement")

    for omega in (1, math.inf):
        vals = improvements[omega]
        label = "1" if omega == 1 else "inf"
        print(f"omega={label}: improvement range {100*min(vals):.0f}% to "
              f"{100*max(vals):.0f}%, gmean {100*(gmean([v+1 for v in vals])-1):.0f}%")


if __name__ == "__main__":
    main()
