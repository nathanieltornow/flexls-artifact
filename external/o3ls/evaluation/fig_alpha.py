"""Fig. 11: sensitivity of the layout design to the density factor alpha_e.

The relative time step is the scheduled time at a given alpha_e divided by the
time at the reference alpha_e = 0.1.  Values of alpha_e in [0.1, 0.3] balance the
trade-off between overly sparse (small alpha_e) and overly compact (large
alpha_e) layouts.
"""

from __future__ import annotations

import os as _os
_os.environ.setdefault("FIG_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures"))


from o3ls.benchmarks import get
from o3ls.layout_search import _build_on_side
from o3ls.mapping import apply_mapping, edge_aware_mapping
from o3ls.pbc import to_pbc
from o3ls.pdag import PDAG
from o3ls.scheduling import schedule
from o3ls.ysynth import synthesize

from paper_plotting import setup, figsize, save, COLORS

setup(latex=True)

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5]
NAMES = ["multiplier_n15", "adder_n28", "ising_n26", "knn_n25", "swap_test_n25"]
MARKERS = ["o", "s", "^", "D", "v"]


def _score_layout(n, alpha):
    """The score-based squeezed layout at a given density factor, no LER override."""
    import math

    side = max(2, int(math.ceil(math.sqrt(1.7 * n))) + 1)
    while _build_on_side(n, side, alpha) is None:
        side += 1
    return _build_on_side(n, side, alpha)


def run(names=None):
    """Time of the score-designed layout vs alpha_e, isolating the design's
    sensitivity from the LER-driven board-size selection."""
    names = names or NAMES
    out = {}
    for name in names:
        c = get(name)
        stream = synthesize(to_pbc(c), cancel=True)
        times = []
        for a in ALPHAS:
            board = _score_layout(c.n, a)
            pdag = PDAG(stream)
            board = apply_mapping(board, edge_aware_mapping(board, pdag))
            times.append(schedule(board, stream, loose=True).time_steps)
        ref = times[ALPHAS.index(0.1)] or 1
        out[name] = [t / ref for t in times]
    return out


def make(results=None, names=None):
    import matplotlib.pyplot as plt

    names = names or NAMES
    results = results or run(names)
    fig, ax = plt.subplots(figsize=figsize("single-column"))
    for i, name in enumerate(names):
        ax.plot(ALPHAS, results[name], marker=MARKERS[i % len(MARKERS)],
                color=COLORS[i % len(COLORS)], label=name.replace("_", "\\_"))
    ax.axvspan(0.1, 0.3, color="gray", alpha=0.12, zorder=0)
    ax.set_xlabel(r"Density factor $\alpha_e$")
    ax.set_ylabel("Relative time step")
    ax.legend(frameon=False, fontsize=5, ncol=2, loc="upper center")
    save(fig, "fig11-alpha-sensitivity")
    plt.close(fig)
    return results


if __name__ == "__main__":
    make()
    print("wrote fig11-alpha-sensitivity")
