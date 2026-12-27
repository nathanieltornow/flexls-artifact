"""Fig. 21: ablation of the O3LS modules.

Starting from a fixed rotation-bound layout with no optimisation, the
Y-synthesis (Module 2), loose scheduling (Module 3) and edge-aware initial
mapping (Module 4) are switched on one at a time, showing each module's
contribution to time-step and logical-error-rate reduction.  A rotation-bound
base layout is used because loose scheduling and edge-aware mapping act on the
patch rotations that squeezed/packed layouts incur; on an already rotation-free
layout there is nothing for them to remove.
"""

from __future__ import annotations

import os as _os
_os.environ.setdefault("FIG_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures"))

import numpy as np

from o3ls import compile_circuit
from o3ls.benchmarks import get

from paper_plotting import setup, figsize, save, COLORS, direction_indicator

setup(latex=True)

CONFIGS = {
    "base": dict(y_cancel=False, loose=False, edge_map=False),
    "+Y-synth": dict(y_cancel=True, loose=False, edge_map=False),
    "+loose": dict(y_cancel=True, loose=True, edge_map=False),
    "+edge-map": dict(y_cancel=True, loose=True, edge_map=True),
}

NAMES = ["adder_n4", "ising_n26", "knn_n25", "multiplier_n15", "swap_test_n25", "wstate_n27"]


def run(names=None):
    names = names or NAMES
    out = {}
    for name in names:
        c = get(name)
        out[name] = {
            tag: compile_circuit(c, layout="search", compiler_name=tag, **cfg)
            for tag, cfg in CONFIGS.items()
        }
    return out


def make(results=None, names=None):
    import matplotlib.pyplot as plt

    names = names or NAMES
    results = results or run(names)
    keys = list(CONFIGS)
    palette = [COLORS[3], COLORS[2], COLORS[1], COLORS[0]]

    fig, (ax_t, ax_l) = plt.subplots(2, 1, figsize=figsize("double-column", scale_h=1.6))
    x = np.arange(len(names))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        off = (i - (len(keys) - 1) / 2) * w * 0.95
        times = [results[n][k].time_steps for n in names]
        # relative LER normalised to the 'base' config per benchmark
        rler = [
            results[n][k].logical_error_rate / (results[n]["base"].logical_error_rate or 1.0)
            for n in names
        ]
        ax_t.bar(x + off, times, width=w * 0.9, color=palette[i], label=k, edgecolor="white", linewidth=0.3)
        ax_l.bar(x + off, rler, width=w * 0.9, color=palette[i], label=k, edgecolor="white", linewidth=0.3)
    ax_t.set_yscale("log")
    ax_t.set_ylabel("Time steps")
    ax_l.set_ylabel("Relative LER")
    for ax in (ax_t, ax_l):
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", "\\_") for n in names], rotation=30, ha="right", fontsize=5)
    ax_t.legend(frameon=False, ncol=len(keys), fontsize=5, loc="upper right")
    direction_indicator(ax_l, "down", "better")
    save(fig, "fig21-ablation")
    plt.close(fig)
    return results


if __name__ == "__main__":
    make()
    print("wrote fig21-ablation")
