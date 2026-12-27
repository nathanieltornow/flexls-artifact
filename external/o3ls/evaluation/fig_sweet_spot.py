"""Fig. 10 / Fig. 1: board-size sweep and the sweet spot.

Sweeps the data-layout extent N x M and records time steps, average ancilla-path
length, and relative logical error rate for a fixed circuit.  Small layouts are
rotation-bound (high time, short paths); large layouts have long routing paths;
the logical error rate is minimised at an intermediate "sweet spot".
"""

from __future__ import annotations

import os as _os
_os.environ.setdefault("FIG_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "figures"))

import math
from typing import Optional

import numpy as np

from o3ls.layout import ANCILLA, Board, Z_NS
from o3ls.mapping import apply_mapping, edge_aware_mapping
from o3ls.pbc import to_pbc
from o3ls.pdag import PDAG
from o3ls.scheduling import schedule
from o3ls.ysynth import synthesize
from o3ls.benchmarks import get

from paper_plotting import setup, figsize, save, COLORS

setup(latex=True)

SIZES = list(range(5, 13))  # N, M from 5 to 12 as in the paper


def _spread(count: int, span: int):
    if count <= 1:
        return [1]
    return [round(1 + i * (span - 1) / (count - 1)) for i in range(count)]


def grid_board(n: int, N: int, M: int, alpha: float = 0.2) -> Optional[Board]:
    """Place ``n`` data patches spread across an ``N x M`` extent (+ancilla border)."""
    k = math.ceil(math.sqrt(n))
    kr = min(k, N)
    kc = math.ceil(n / kr)
    if kc > M:
        return None
    board = Board(N + 1, M + 1, alpha)
    board.place((0, 0), ANCILLA, Z_NS)
    rows = _spread(kr, N)
    cols = _spread(kc, M)
    cells = []
    for r in rows:
        for c in cols:
            if (r, c) != (0, 0) and (r, c) not in cells:
                cells.append((r, c))
    if len(cells) < n:
        return None
    for q, cell in enumerate(cells[:n]):
        board.place(cell, q, Z_NS)
    return board


def sweep(name: str):
    """Return (time, path, ler) arrays of shape (len(SIZES), len(SIZES))."""
    stream = synthesize(to_pbc(get(name)), cancel=True)
    n = get(name).n
    shape = (len(SIZES), len(SIZES))
    T = np.full(shape, np.nan)
    P = np.full(shape, np.nan)
    L = np.full(shape, np.nan)
    for i, N in enumerate(SIZES):
        for j, M in enumerate(SIZES):
            board = grid_board(n, N, M)
            if board is None:
                continue
            pdag = PDAG(stream)
            board = apply_mapping(board, edge_aware_mapping(board, pdag))
            s = schedule(board, stream, loose=True)
            T[i, j] = s.time_steps
            P[i, j] = s.avg_path_length
            L[i, j] = s.logical_error_rate(9)
    return T, P, L


def _heat(ax, data, title, cmap):
    masked = np.ma.masked_invalid(data)
    im = ax.imshow(masked, origin="lower", cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels(SIZES)
    ax.set_yticks(range(len(SIZES)))
    ax.set_yticklabels(SIZES)
    ax.set_xlabel("$M$")
    ax.set_ylabel("$N$")
    ax.set_title(title, fontsize=7)
    return im


def make_figure(circuits=("adder_n28", "ising_n26")):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(circuits), 3, figsize=figsize("double-column", scale_h=1.0 * len(circuits))
    )
    if len(circuits) == 1:
        axes = axes.reshape(1, 3)
    for row, name in enumerate(circuits):
        T, P, L = sweep(name)
        # relative LER: normalise to the worst (largest) cell for this circuit
        RL = L / np.nanmax(L)
        im0 = _heat(axes[row, 0], T, f"({name}) time steps", "Reds")
        im1 = _heat(axes[row, 1], P, f"({name}) ancilla path", "Oranges")
        im2 = _heat(axes[row, 2], RL, f"({name}) relative LER", "RdYlGn_r")
        for ax, im in zip(axes[row], (im0, im1, im2)):
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # mark the sweet spot (min LER cell)
        ij = np.unravel_index(np.nanargmin(L), L.shape)
        axes[row, 2].scatter([ij[1]], [ij[0]], marker="*", s=80,
                             color="black", zorder=5)
    save(fig, "fig10-board-size-sweep")
    plt.close(fig)


def make_sweet_spot_line(name="ising_n26"):
    """Fig. 1-style line: time and path vs square board size, sweet spot marked."""
    import matplotlib.pyplot as plt

    stream = synthesize(to_pbc(get(name)), cancel=True)
    n = get(name).n
    sizes, times, paths, lers = [], [], [], []
    for S in SIZES:
        board = grid_board(n, S, S)
        if board is None:
            continue
        pdag = PDAG(stream)
        board = apply_mapping(board, edge_aware_mapping(board, pdag))
        s = schedule(board, stream, loose=True)
        sizes.append(S)
        times.append(s.time_steps)
        paths.append(s.avg_path_length)
        lers.append(s.logical_error_rate(9))

    fig, ax = plt.subplots(figsize=figsize("single-column"))
    ax2 = ax.twinx()
    from paper_plotting import respine

    l1, = ax.plot(sizes, times, color=COLORS[0], marker="o", label="Time steps")
    l2, = ax2.plot(sizes, paths, color=COLORS[1], marker="s", label="Ancilla path")
    ax.set_xlabel(r"Board size $S$ ($S\times S$)")
    ax.set_ylabel("Time steps")
    ax2.set_ylabel("Avg.\\ ancilla path")
    respine(ax2, ("right",))
    sweet = sizes[int(np.argmin(lers))]
    ax.axvline(sweet, color="gray", linestyle=":", linewidth=0.8)
    ax.annotate("sweet spot", xy=(sweet, max(times) * 0.5), fontsize=6,
                rotation=90, va="center")
    ax.legend(handles=[l1, l2], frameon=False, loc="upper center")
    save(fig, "fig1-sweet-spot")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
    make_sweet_spot_line()
    print("wrote fig10-board-size-sweep, fig1-sweet-spot")
