"""Figs. 13, 14, 17: time-step and relative-LER comparison against baselines.

O3LS is compared with SPC (fixed compact/standard layout, static scheduling),
LAPBC (sparse layout, high parallelism) and SPARO (bottleneck-driven layout).
"""

from __future__ import annotations

import os as _os
_os.environ.setdefault("FIG_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures"))

import numpy as np

from harness import SUITE, relative_ler, run_suite

from paper_plotting import setup, figsize, save, COLORS, HATCHES, direction_indicator

setup(latex=True)

THEME = {
    "SPC": {"color": COLORS[3], "hatch": HATCHES[0]},
    "SPC-std": {"color": COLORS[4], "hatch": HATCHES[1]},
    "LAPBC": {"color": COLORS[2], "hatch": HATCHES[2]},
    "SPARO": {"color": COLORS[1], "hatch": HATCHES[3]},
    "O3LS": {"color": COLORS[0], "hatch": ""},
}


def _grouped_bar(ax, names, series, ylabel, log=False):
    keys = list(series.keys())
    x = np.arange(len(names))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(
            x + (i - (len(keys) - 1) / 2) * w * 0.95,
            series[k],
            width=w * 0.9,
            color=THEME[k]["color"],
            hatch=THEME[k]["hatch"],
            label=k,
            edgecolor="white",
            linewidth=0.3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\\_") for n in names], rotation=45, ha="right", fontsize=5)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.legend(frameon=False, ncol=len(keys), fontsize=5, loc="upper right")


def make(results=None, names=None):
    import matplotlib.pyplot as plt

    names = names or SUITE
    results = results or run_suite(names)

    # -- time steps (log scale) --
    series = {k: [results[n][k].time_steps for n in names] for k in THEME}
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    _grouped_bar(ax, names, series, "Time steps", log=True)
    direction_indicator(ax, "down", "better")
    save(fig, "fig13-time-steps")
    plt.close(fig)

    # -- relative LER vs all compilers --
    rel = relative_ler(results, list(THEME))
    series_l = {k: [rel[n][k] for n in names] for k in THEME}
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    _grouped_bar(ax, names, series_l, "Relative LER")
    direction_indicator(ax, "down", "better")
    ax.set_ylim(0, 1.05)
    save(fig, "fig17-relative-ler")
    plt.close(fig)

    # -- avg ancilla path length --
    series_p = {k: [results[n][k].avg_path_length for n in names] for k in THEME}
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    _grouped_bar(ax, names, series_p, "Avg.\\ ancilla path")
    direction_indicator(ax, "down", "better")
    save(fig, "fig14-ancilla-path")
    plt.close(fig)

    return results


if __name__ == "__main__":
    make()
    print("wrote fig13-time-steps, fig17-relative-ler, fig14-ancilla-path")
