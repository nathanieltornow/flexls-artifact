"""Schematic rendering of LSQCA floorplans.

Draws the cell-level layout of a SAM design -- data cells, the scan cell / scan
line, the Computational Register, the Magic State Factory, and the ports between
them -- mirroring the schematic in the reference's Fig. 10. Requires matplotlib.

Example::

    import matplotlib.pyplot as plt
    from lsqca.floorplan import PointSAM, LineSAM
    from lsqca.viz import draw_floorplan
    fig, axes = plt.subplots(1, 2)
    draw_floorplan(PointSAM(n=36), axes[0], title="(a) point-SAM")
    draw_floorplan(LineSAM(n=36), axes[1], title="(b) line-SAM")
"""

from __future__ import annotations

import math

from .floorplan import Floorplan, LineSAM, PointSAM, _grid_side

# Tol-palette colours, consistent with the paper figures.
_DATA = "#4477AA"      # data cell (holds a logical qubit)
_SCAN = "#FFFFFF"      # scan cell / scan line (auxiliary, empty)
_CR = "#EE9944"        # computational register cell
_CR_HOT = "#CC6611"    # register cell currently holding a loaded qubit
_MSF = "#BBBBBB"       # magic state factory
_EDGE = "#333333"


def _cell(ax, x, y, color, *, size=1.0, lw=0.6, label=None):
    import matplotlib.patches as mp

    pad = (1.0 - size) / 2
    ax.add_patch(mp.Rectangle((x + pad, y + pad), size, size,
                              facecolor=color, edgecolor=_EDGE, linewidth=lw))
    if label:
        ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=5)


def draw_floorplan(fp: Floorplan, ax, title: str | None = None) -> None:
    """Draw a schematic of ``fp`` (PointSAM or LineSAM) onto ``ax``."""
    if isinstance(fp, PointSAM):
        _draw_point(fp, ax)
    elif isinstance(fp, LineSAM):
        _draw_line(fp, ax)
    else:
        raise TypeError(f"no schematic for {type(fp).__name__}")
    ax.set_aspect("equal")
    ax.axis("off")
    stats = (f"$n={fp.n}$ data, {fp.aux_cells} scan, {fp.cr_cells} CR; "
             f"density {fp.memory_density:.2f}")
    full = f"{title}\n{stats}" if title else stats
    ax.set_title(full, fontsize=6.5, linespacing=1.4)


def _draw_point(fp: PointSAM, ax) -> None:
    n = fp.n
    side = _grid_side(n + fp._scan_positions)
    n_cells = n + fp._scan_positions
    # SAM grid (row 0 at the bottom for natural reading; scan cell is the last).
    for i in range(n_cells):
        r, c = divmod(i, side)
        color = _SCAN if i >= n else _DATA
        _cell(ax, c, side - 1 - r, color)

    # CR: compact 2x3 block to the right, vertically centred, one cell hot.
    cr_x = side + 2.0
    cr_rows, cr_cols = 3, 2
    cr_y0 = side / 2 - cr_rows / 2
    for rr in range(cr_rows):
        for cc in range(cr_cols):
            hot = (rr == cr_rows - 1 and cc == 0)
            _cell(ax, cr_x + cc, cr_y0 + rr, _CR_HOT if hot else _CR)
    ax.text(cr_x + cr_cols / 2, cr_y0 - 0.6, "CR", ha="center", fontsize=6)

    # MSF block above the CR.
    msf_y = cr_y0 + cr_rows + 0.8
    _msf(ax, cr_x, msf_y, cr_cols, 1.4)
    _port(ax, side, side / 2, cr_x, side / 2)                    # SAM <-> CR
    _port(ax, cr_x + cr_cols / 2, msf_y, cr_x + cr_cols / 2, cr_y0 + cr_rows)
    _set_limits(ax, side, extra_w=4.5)


def _draw_line(fp: LineSAM, ax) -> None:
    n = fp.n
    side = _grid_side(n)
    for i in range(n):  # n data cells row-major; partial bottom row absent
        r, c = divmod(i, side)
        _cell(ax, c, side - 1 - r, _DATA)
    # Scan line: a full auxiliary column adjacent to the grid.
    scan_x = side + 0.4
    for r in range(side):
        _cell(ax, scan_x, side - 1 - r, _SCAN)

    # CR: two columns spanning the full height, one register cell hot.
    cr_x = scan_x + 1.6
    port_row = fp._port_row(0)
    for cc in range(2):
        for r in range(side):
            hot = (cc == 0 and r == port_row)
            _cell(ax, cr_x + cc, side - 1 - r, _CR_HOT if hot else _CR)
    ax.text(cr_x + 1.0, -0.7, "CR", ha="center", va="top", fontsize=6)

    msf_y = side + 0.6
    _msf(ax, cr_x, msf_y, 2, 1.4)
    _port(ax, scan_x + 1.0, side - 0.5 - port_row, cr_x, side - 0.5 - port_row)
    _port(ax, cr_x + 1.0, msf_y, cr_x + 1.0, side)
    _set_limits(ax, side, extra_w=5.5)


def _msf(ax, x, y, w, h) -> None:
    import matplotlib.patches as mp

    ax.add_patch(mp.Rectangle((x, y), w, h, facecolor=_MSF, edgecolor=_EDGE,
                              linewidth=0.6))
    ax.text(x + w / 2, y + h / 2, "MSF", ha="center", va="center", fontsize=6)


def _port(ax, x0, y0, x1, y1) -> None:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=_EDGE))


def _set_limits(ax, side: int, extra_w: float) -> None:
    ax.set_xlim(-0.5, side + extra_w + 1.5)
    ax.set_ylim(-1.6, side + 2.6)


# Legend handles for callers that want a shared legend.
def legend_handles():
    import matplotlib.patches as mp

    return [
        mp.Patch(facecolor=_DATA, edgecolor=_EDGE, label="data cell"),
        mp.Patch(facecolor=_SCAN, edgecolor=_EDGE, label="scan cell / line"),
        mp.Patch(facecolor=_CR, edgecolor=_EDGE, label="register cell"),
        mp.Patch(facecolor=_CR_HOT, edgecolor=_EDGE, label="loaded qubit"),
        mp.Patch(facecolor=_MSF, edgecolor=_EDGE, label="magic state factory"),
    ]
