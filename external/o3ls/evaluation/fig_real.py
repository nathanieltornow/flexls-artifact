"""Figures from the real-benchmark run (consumes results_real.json).

Reproduces the paper's comparison plots on the actual QASMBench circuits: time
steps, relative logical error rate, and a headline reduction summary.
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys

_os = os
_os.environ.setdefault("FIG_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures"))

import numpy as np

from paper_plotting import setup, figsize, save, COLORS, HATCHES, direction_indicator

setup(latex=True)

THEME = {
    "SPC": {"color": COLORS[3], "hatch": HATCHES[0]},
    "SPC-std": {"color": COLORS[4], "hatch": HATCHES[1]},
    "LAPBC": {"color": COLORS[2], "hatch": HATCHES[2]},
    "SPARO": {"color": COLORS[1], "hatch": HATCHES[3]},
    "O3LS": {"color": COLORS[0], "hatch": ""},
}
ORDER = ["adder_n4", "bell_n4", "hs_n4", "qft_n4", "seca_n11", "dnn_n8",
         "multiplier_n15", "sqrt_n18", "cat_n22", "knn_n25", "swap_test_n25",
         "ising_n26", "wstate_n27", "adder_n28", "knn_n31", "ising_n34", "dnn_n33"]


def _valid(res, name, tag):
    return tag in res.get(name, {}) and "error" not in res[name][tag]


def load(path):
    with open(path) as fh:
        return json.load(fh)


def _grouped_bar(ax, names, series, ylabel, log=False):
    keys = list(series)
    x = np.arange(len(names))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(x + (i - (len(keys) - 1) / 2) * w * 0.95, series[k], width=w * 0.9,
               color=THEME[k]["color"], hatch=THEME[k]["hatch"], label=k,
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\\_") for n in names], rotation=45, ha="right", fontsize=5)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.legend(frameon=False, ncol=len(keys), fontsize=5, loc="upper right")


def make(path="results_real.json"):
    import matplotlib.pyplot as plt

    res = load(path)
    names = [n for n in ORDER if n in res and all(_valid(res, n, t) for t in THEME)]

    def panel(metric_fn, ylabel, fname, log=False, ymax=None):
        series = {k: [metric_fn(res[n][k]) for n in names] for k in THEME}
        fig, ax = plt.subplots(figsize=figsize("double-column"))
        _grouped_bar(ax, names, series, ylabel, log=log)
        direction_indicator(ax, "down", "better")
        if ymax is not None:
            ax.set_ylim(0, ymax)
        save(fig, fname)
        plt.close(fig)

    # footprint and space-time volume reproduce the paper well; time steps and
    # the (partially reproduced) relative LER are shown alongside.
    panel(lambda r: r["board_tiles"], "Chip footprint [tiles]", "real-footprint")
    panel(lambda r: r["space_time_volume"], "Space-time volume [tile$\\cdot$step]",
          "real-volume", log=True)
    panel(lambda r: r["time_steps"], "Time steps", "real-time-steps", log=True)

    series_l = {}
    for k in THEME:
        col = []
        for n in names:
            worst = max(res[n][t]["logical_error_rate"] for t in THEME) or 1.0
            col.append(res[n][k]["logical_error_rate"] / worst)
        series_l[k] = col
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    _grouped_bar(ax, names, series_l, "Relative LER")
    direction_indicator(ax, "down", "better")
    ax.set_ylim(0, 1.05)
    save(fig, "real-relative-ler")
    plt.close(fig)

    _table(res, names)


def _table(res, names):
    def red(a, b):
        return 100 * (1 - a / b) if b else 0.0
    print(f"\n{'='*68}\nReal-benchmark O3LS reductions ({len(names)} circuits)\n{'='*68}")
    metrics = [("board_tiles", "space"), ("space_time_volume", "volume"),
               ("time_steps", "time"), ("avg_path_length", "path"),
               ("logical_error_rate", "LER")]
    print("baseline".ljust(9) + "".join(l.rjust(10) for _, l in metrics))
    for base in ["SPC", "SPC-std", "LAPBC", "SPARO"]:
        cells = []
        for attr, _ in metrics:
            vals = [red(res[n]["O3LS"][attr], res[n][base][attr])
                    for n in names if res[n][base][attr] > 0]
            cells.append(f"{st.mean(vals):7.1f}%" if vals else "   n/a")
        print(base.ljust(9) + "".join(c.rjust(10) for c in cells))


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "results_real.json")
    print("wrote real-time-steps, real-relative-ler")
