"""Figure 11: scheduled volume versus FLASQ lower bounds (Heisenberg sweep).

Bus-routing and PureMagic scheduled spacetime volumes are plotted against the
conservative and optimistic FLASQ bounds across the square-Heisenberg circuits.
Bus routing lies above the conservative bound; PureMagic falls largely between
the two FLASQ lines, approaching the fluid-ancilla ideal.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import EngFormatter

from paper_plotting import direction_indicator, figsize, save, setup
from common import THEME, cached_run, flasq_for
from puremagic.circuits import HEISENBERG_SIZES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-latex", action="store_true")
    ap.add_argument("--max-size", type=int, default=36)
    args = ap.parse_args()
    setup(latex=not args.no_latex)

    sizes = [n for n in HEISENBERG_SIZES if n <= args.max_size]
    bus, pm, cons, opt = [], [], [], []
    for n in sizes:
        name = f"Heisenberg_{n}"
        bus.append(cached_run("flasq", name=name, omega=1, mode="bus").volume_median)
        pm.append(cached_run("flasq", name=name, omega=1, mode="puremagic").volume_median)
        c, o = flasq_for(name)
        cons.append(c.volume)
        opt.append(o.volume)

    fig, ax = plt.subplots(figsize=figsize("single-column"))
    ax.plot(sizes, bus, color=THEME["Bus routing"]["color"], marker="o", label="Bus routing")
    ax.plot(sizes, pm, color=THEME["PureMagic"]["color"], marker="s", label="PureMagic")
    ax.plot(sizes, cons, color=THEME["FLASQ conservative"]["color"], linestyle="--",
            label="FLASQ conservative")
    ax.plot(sizes, opt, color=THEME["FLASQ optimistic"]["color"], linestyle=":",
            label="FLASQ optimistic")
    ax.set_xlabel("Logical qubits")
    ax.set_ylabel("Spacetime volume [patch-cycles]")
    ax.yaxis.set_major_formatter(EngFormatter())
    ax.legend(frameon=False, loc="upper left")
    direction_indicator(ax, "down", "better")
    save(fig, "fig11-flasq-comparison")


if __name__ == "__main__":
    main()
