"""Figure 15: efficiency loss from T-state injection failures.

Each T-state injection has a 50% chance of needing an extra S-gate correction.
The bar shows the efficiency loss when these corrections are scheduled, for
omega = inf (multi-operator corrections that cannot be parallelized, approaching
a 33% loss) and omega = 1 (single-operator corrections that are largely absorbed
into the schedule).
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from paper_plotting import direction_indicator, figsize, save, setup
from common import cached_run, circuit_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()
    setup(latex=not args.no_latex)
    circuits = circuit_set(args.full)

    loss = {1: [], math.inf: []}
    for name in circuits:
        for omega in (1, math.inf):
            base = cached_run("tf", name=name, omega=omega, mode="puremagic")
            withf = cached_run("tf", name=name, omega=omega, mode="puremagic",
                               model_t_failures=True)
            # Efficiency loss = 1 - eff_with / eff_without = 1 - vol_without/vol_with.
            loss[omega].append(1 - base.volume_median / withf.volume_median)

    x = np.arange(len(circuits))
    w = 0.4
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    ax.bar(x - w / 2, loss[math.inf], w * 0.9, color="#CCBB44", label=r"$\omega=\infty$")
    ax.bar(x + w / 2, loss[1], w * 0.9, color="#EE6677", label=r"$\omega=1$")
    ax.axhline(1 / 3, color="gray", linestyle=":", linewidth=0.8, label="33%")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylabel("Efficiency loss")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in circuits], rotation=45, ha="right")
    ax.legend(frameon=False, loc="best")
    direction_indicator(ax, "down", "better")
    save(fig, "fig15-tstate-failures")


if __name__ == "__main__":
    main()
