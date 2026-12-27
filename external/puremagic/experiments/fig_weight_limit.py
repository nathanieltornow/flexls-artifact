"""Figure 12: effect of the weight limit omega on cycles and Clifford count.

Sweeping omega for a single circuit (default Heisenberg_64): as omega grows, the
flushed Clifford count falls but the scheduled cycle count rises.  Cycles are
minimized at omega = 1, where the parallelism gained by restricting Pauli weight
outweighs the cost of the extra Clifford operations.
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from paper_plotting import figsize, respine, save, setup
from common import cached_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", default="QFT_16")
    ap.add_argument("--no-latex", action="store_true")
    args = ap.parse_args()
    setup(latex=not args.no_latex)

    omegas = [1, 2, 3, 4, math.inf]
    cycles, cliffs = [], []
    for omega in omegas:
        r = cached_run("wl", name=args.circuit, omega=omega, mode="puremagic")
        cycles.append(r.cycles_median)
        cliffs.append(r.n_cliffords)

    labels = ["1", "2", "3", "4", r"$\infty$"]
    x = np.arange(len(omegas))
    fig, ax = plt.subplots(figsize=figsize("single-column"))
    ax.plot(x, cycles, color="#EE6677", marker="s", label="cycles")
    ax.set_ylabel("Scheduled cycles", color="#EE6677")
    ax.set_xlabel(r"Weight limit $\omega$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax2 = ax.twinx()
    respine(ax2, ("right",))
    ax2.plot(x, cliffs, color="#4477AA", marker="o", linestyle="--", label="Cliffords")
    ax2.set_ylabel("Clifford operations", color="#4477AA")
    save(fig, "fig12-weight-limit")
    print(f"{args.circuit}: cycles by omega {dict(zip(labels, cycles))}")


if __name__ == "__main__":
    main()
