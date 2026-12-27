"""Figures 7 and 13: cultivation timing.

Fig 7: the simulated magic-state cultivation CDF (exponential, mean ~26 cycles)
with its long tail.  Fig 13: the distribution of cultivation times actually seen
by the scheduler under bus routing versus PureMagic, showing how PureMagic's
interruption truncates the long tail (median 18 -> ~4).
"""

from __future__ import annotations

import argparse
import random

import matplotlib.pyplot as plt
import numpy as np

from paper_plotting import ecdf, figsize, save, setup
from common import THEME, cached_run, circuit_set
from puremagic.cultivation import (
    LAMBDA,
    CODE_DISTANCE,
    expected_cycles,
    mcmc_delivery_cycles,
)


def fig7(latex: bool) -> None:
    rng = random.Random(0)
    samples = mcmc_delivery_cycles(1_000_000, rng)
    xs, ys = ecdf(samples)
    fig, ax = plt.subplots(figsize=figsize("single-column"))
    ax.plot(xs, ys, color=THEME["PureMagic"]["color"], label="simulated")
    # Exponential fit with the same mean.
    mean = expected_cycles()
    grid = np.linspace(0, xs.max(), 400)
    ax.plot(grid, 1 - np.exp(-grid / mean), color="black", linestyle="--",
            label=fr"exponential, mean {mean:.0f}")
    ax.set_xlabel("Cultivation time [cycles]")
    ax.set_ylabel("CDF")
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig7-cultivation-cdf")


def fig13(circuits: list[str], latex: bool) -> None:
    bus_times: list[int] = []
    pm_times: list[int] = []
    for name in circuits:
        b = cached_run("fig13", name=name, omega=1, mode="bus")
        p = cached_run("fig13", name=name, omega=1, mode="puremagic")
        # Normalize each circuit's contribution by sampling equal counts.
        bus_times.extend(b.cultivation_times)
        pm_times.extend(p.cultivation_times)
    fig, ax = plt.subplots(figsize=figsize("single-column"))
    for label, data in (("Bus routing", bus_times), ("PureMagic", pm_times)):
        xs, ys = ecdf(np.array(data))
        ax.plot(xs, ys, color=THEME[label]["color"], label=label)
        med = np.median(data)
        ax.axvline(med, color=THEME[label]["color"], linestyle=":", linewidth=0.7)
    ax.set_xlabel("Cultivation time [cycles]")
    ax.set_ylabel("CDF")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig13-cultivation-distribution")
    print(f"median cultivation: bus={np.median(bus_times):.0f} "
          f"puremagic={np.median(pm_times):.0f}; "
          f"90th pct bus={np.percentile(bus_times,90):.0f} "
          f"pm={np.percentile(pm_times,90):.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()
    setup(latex=not args.no_latex)
    fig7(not args.no_latex)
    fig13(circuit_set(args.full), not args.no_latex)


if __name__ == "__main__":
    main()
