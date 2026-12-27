"""O3LS Module 4: edge-aware initial mapping.

Patch rotations are a dominant cost in squeezed layouts, and a qubit needs a
rotation whenever an operation requires a boundary type its patch does not
currently expose.  The edge-aware strategy estimates each qubit's rotation
demand from the PDAG (how often it switches between exposing ``X`` and ``Z``)
and assigns the highest-demand logical qubits to the patches that already expose
*both* an ``X`` and a ``Z`` boundary to routing -- the corner-like patches --
so their frequent switches need no rotation (paper, Section III-D).

Patches are ranked by how many distinct boundary types they expose (descending),
qubits by rotation demand (descending), and the two ranked lists are zipped; the
two sorts give the ``O(n log n)`` complexity quoted in the paper.
"""

from __future__ import annotations

from typing import Dict

from .layout import Board, Cell
from .pdag import PDAG


def _patch_flexibility(board: Board, cell: Cell) -> int:
    """How many boundary types the patch at ``cell`` can expose to routing.

    A patch exposes a type either directly in its current orientation or after a
    rotation; counting both-axis routing access tells us whether the patch can
    serve ``X`` and ``Z`` operations without ever moving.  Returns 2 (both X and
    Z reachable across orientations), 1, or 0.
    """
    types = 0
    for btype in ("X", "Z"):
        exposed_now = bool(board.edge_routing_cells(cell, btype))
        # after rotation, this type would face the other axis' sides
        other = "Z" if btype == "X" else "X"
        exposed_rot = bool(board.edge_routing_cells(cell, other))
        if exposed_now or exposed_rot:
            types += 1
    return types


def edge_aware_mapping(board: Board, pdag: PDAG) -> Dict[int, Cell]:
    """Return a logical-qubit -> patch-cell assignment.

    The board supplies the available patch cells (carrying the provisional qubit
    ids from layout search); this reassigns logical qubits to those cells by
    demand.
    """
    cells = list(board.qubit_cell.values())
    demand = pdag.rotation_demand()
    logical = sorted(range(pdag.n_qubits), key=lambda q: demand.get(q, 0), reverse=True)
    # rank patches by flexibility, then by current X+Z exposure as a tie-break
    ranked_cells = sorted(
        cells,
        key=lambda c: (
            _patch_flexibility(board, c),
            len(board.all_edge_routing_cells(c)),
        ),
        reverse=True,
    )
    return {logical[i]: ranked_cells[i] for i in range(len(logical))}


def trivial_mapping(board: Board, pdag: PDAG) -> Dict[int, Cell]:
    """Greedy identity mapping (the baseline initial-mapping strategy)."""
    cells = list(board.qubit_cell.values())
    return {q: cells[q] for q in range(pdag.n_qubits)}


def apply_mapping(board: Board, mapping: Dict[int, Cell]) -> Board:
    """Return a copy of ``board`` whose patches hold the mapped logical qubits."""
    new = board.copy()
    # clear data patches, keep ancilla and orientations
    orientations = {cell: new.patches[cell].z_axis for cell in board.qubit_cell.values()}
    for cell in list(board.qubit_cell.values()):
        new.remove(cell)
    for q, cell in mapping.items():
        new.place(cell, q, orientations[cell])
    return new
