"""O3LS Module 1: automatic layout search.

Greedily grows a squeezed data layout.  Starting from a board holding only the
ancilla patch in a corner, data patches are added one at a time: every empty
tile adjacent to the routing region is a candidate position (and each is tried
in both orientations), the candidate maximising the layout score ``S(B)`` is
chosen, and a one-step relocation post-processing pass tries to nudge an
already-placed patch to a higher-scoring position (paper Section III-A, Fig. 8).

The search yields the *shape* of the layout -- where patches sit and how they
are oriented.  Which logical qubit occupies which patch is decided afterwards by
the edge-aware initial mapping (Module 4).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from .layout import ANCILLA, Board, Cell, Z_EW, Z_NS, _neighbors
from .pauli import Rotation


def _candidate_cells(board: Board) -> List[Cell]:
    """Empty tiles adjacent to routing, within one tile of the occupied region.

    Restricting candidates to the frontier around the ancilla and already-placed
    patches keeps the layout growing compactly and bounds the search at
    ``O(perimeter)`` candidates per placement.
    """
    occupied = list(board.patches.keys())
    rmin = min(r for r, _ in occupied) - 1
    rmax = max(r for r, _ in occupied) + 1
    cmin = min(c for _, c in occupied) - 1
    cmax = max(c for _, c in occupied) + 1
    cands = []
    for r in range(rmin, rmax + 1):
        for c in range(cmin, cmax + 1):
            cell = (r, c)
            if not board.in_bounds(cell) or cell in board.patches:
                continue
            if any(board.is_routing(nb) for nb in _neighbors(cell).values()):
                cands.append(cell)
    return cands


def _best_placement(board: Board, qubit: int) -> Optional[Tuple[Cell, str, float]]:
    best = None
    for cell in _candidate_cells(board):
        for z_axis in (Z_NS, Z_EW):
            board.place(cell, qubit, z_axis)
            if board.connectivity() == 1:
                s = board.score()
                if best is None or s > best[2]:
                    best = (cell, z_axis, s)
            board.remove(cell)
    return best


def _one_step_refine(board: Board) -> None:
    """Try relocating one already-placed patch by a single step to raise the score."""
    base = board.score()
    best_move = None
    best_score = base
    for qubit, cell in list(board.qubit_cell.items()):
        original = board.patches[cell]
        targets = [nb for nb in _neighbors(cell).values() if board.is_routing(nb)]
        for tgt in targets:
            for z_axis in (Z_NS, Z_EW):
                board.move_patch(qubit, tgt, z_axis)
                ok = board.connectivity() == 1
                s = board.score() if ok else -1.0
                board.move_patch(qubit, cell, original.z_axis)
                if ok and s > best_score:
                    best_score = s
                    best_move = (qubit, tgt, z_axis)
    if best_move is not None:
        q, tgt, z_axis = best_move
        board.move_patch(q, tgt, z_axis)


def _build_on_side(n: int, side: int, alpha_e: float) -> Optional[Board]:
    board = Board(side, side, alpha_e)
    board.place((0, 0), ANCILLA, Z_NS)
    for q in range(n):
        best = _best_placement(board, q)
        if best is None:
            return None
        cell, z_axis, _ = best
        board.place(cell, q, z_axis)
        _one_step_refine(board)
    if board.connectivity() != 1:
        return None
    return _trim(board)


def design_layout(
    n: int,
    alpha_e: float = 0.2,
    max_side: int = 40,
    stream: Optional[List[Rotation]] = None,
    d: int = 9,
) -> Board:
    """Search a squeezed layout for ``n`` logical qubits (paper Section III-A).

    Data patches are placed one at a time by the score-based greedy procedure:
    every candidate position is scored with ``S(B) = C(B) (Nx + Nz - alpha_e Ne)``
    and the highest-scoring placement is taken, followed by a one-step relocation
    refinement.  The board envelope is the smallest at which all patches can be
    placed while preserving connectivity, grown outward as needed -- the squeezed
    arrangement the score favours.  No constraint is imposed that the result be
    rotation-free: a squeezed layout generally leaves some patches exposing only
    one boundary type, so operations on the other type require patch rotations.
    Reducing that rotation overhead is the job of loose scheduling (Module 3) and
    the edge-aware initial mapping (Module 4).  ``stream``/``d`` are accepted for
    interface compatibility.
    """
    if n == 0:
        b = Board(1, 1, alpha_e)
        b.place((0, 0), ANCILLA)
        return b

    # Grow the board minimally: the smallest envelope on which all patches place
    # with the routing connected is the squeezed layout the paper's iterative
    # placement converges to (Fig. 8).  Packing patches this tightly means some
    # expose only one boundary type, so the layout incurs patch rotations -- the
    # overhead Modules 3 and 4 then work to reduce.
    side = max(2, int(math.ceil(math.sqrt(1.5 * n))))
    while side <= max_side:
        board = _build_on_side(n, side, alpha_e)
        if board is not None:
            return board
        side += 1
    raise RuntimeError(f"could not place {n} qubits within {max_side}x{max_side}")


def feasible_boards(
    n: int,
    alpha_e: float = 0.2,
    n_boards: int = 5,
    max_side: int = 40,
) -> List[Board]:
    """Boards from the minimal feasible side upward, one per feasible side.

    The paper evaluates its layouts across board sizes and picks the
    logical-error sweet spot; emitting the whole ladder lets the caller price
    every size under its own cost model and keep the Pareto-optimal ones.
    """
    if n == 0:
        return [design_layout(0, alpha_e)]
    out: List[Board] = []
    side = max(2, int(math.ceil(math.sqrt(1.5 * n))))
    while side <= max_side and len(out) < n_boards:
        board = _build_on_side(n, side, alpha_e)
        if board is not None:
            out.append(board)
        side += 1
    if not out:
        raise RuntimeError(f"could not place {n} qubits within {max_side}x{max_side}")
    return out


def _trim(board: Board) -> Board:
    """Drop all-empty border rows/columns to report the true squeezed footprint.

    Trailing routing tiles beyond the occupied region inflate the board size
    without contributing to scheduling; removing them gives the space-overhead
    number the paper reports.
    """
    occupied = list(board.patches.keys())
    rmin = min(r for r, _ in occupied)
    rmax = max(r for r, _ in occupied)
    cmin = min(c for _, c in occupied)
    cmax = max(c for _, c in occupied)
    # keep one routing ring around the occupied bounding box where it exists
    rmin = max(0, rmin - 1)
    cmin = max(0, cmin - 1)
    rmax = min(board.rows - 1, rmax + 1)
    cmax = min(board.cols - 1, cmax + 1)
    new = Board(rmax - rmin + 1, cmax - cmin + 1, board.alpha_e)
    for (r, c), p in board.patches.items():
        new.place((r - rmin, c - cmin), p.qubit, p.z_axis)
    return new
