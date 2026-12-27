"""Surface-code patch boards and routing geometry.

A board is a grid of tiles.  Each tile is empty *routing space* or holds a
distance-``d`` surface-code patch: either a *data* patch (one logical qubit) or
the dedicated *ancilla* patch ``A`` where magic states and Pauli ancillas are
consumed.  Every patch has two ``Z``-type boundaries on one axis and two
``X``-type boundaries on the other; the orientation records which axis carries
``Z``.  A patch rotation (the costly three-slice operation of Fig. 3c) swaps the
axes.

To execute a Pauli-product rotation/measurement, a connected region of routing
tiles -- the *bus* -- must touch, for every involved qubit, a boundary tile of
the correct type (``Z`` for a ``Z`` component, ``X`` for an ``X`` component;
``Y`` needs both and is handled by Y-synthesis / the ancilla-patch protocol),
and reach the ancilla patch.  This module supplies the connectivity tests and
the metrics ``C(B)``, ``Nx(B)``, ``Nz(B)``, ``Ne(B)`` that drive the layout
score, plus shortest-bus routing via Dijkstra.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

Cell = Tuple[int, int]  # (row, col)

# Orientation: which axis carries the Z-type boundaries.
Z_NS = "NS"  # north & south edges are Z; east & west are X
Z_EW = "EW"  # east & west edges are Z; north & south are X

ANCILLA = -1  # sentinel qubit id for the ancilla patch


@dataclass
class Patch:
    cell: Cell
    qubit: int  # data-qubit index, or ANCILLA
    z_axis: str = Z_NS

    @property
    def is_ancilla(self) -> bool:
        return self.qubit == ANCILLA

    def rotated(self) -> "Patch":
        return Patch(self.cell, self.qubit, Z_EW if self.z_axis == Z_NS else Z_NS)


def _neighbors(cell: Cell) -> Dict[str, Cell]:
    r, c = cell
    return {"N": (r - 1, c), "S": (r + 1, c), "E": (r, c + 1), "W": (r, c - 1)}


class Board:
    """A patch board with routing-aware connectivity and scoring metrics."""

    def __init__(self, rows: int, cols: int, alpha_e: float = 0.2):
        self.rows = rows
        self.cols = cols
        self.alpha_e = alpha_e
        self.patches: Dict[Cell, Patch] = {}
        self.qubit_cell: Dict[int, Cell] = {}
        self.ancilla_cell: Optional[Cell] = None
        # Live set of empty (routing) tiles, maintained incrementally so routing
        # queries do not rescan the whole board.  Callers must treat it as
        # read-only.
        self._routing: Set[Cell] = {(r, c) for r in range(rows) for c in range(cols)}

    # -- construction --------------------------------------------------------
    def copy(self) -> "Board":
        b = Board(self.rows, self.cols, self.alpha_e)
        for cell, p in self.patches.items():
            b.patches[cell] = Patch(p.cell, p.qubit, p.z_axis)
        b.qubit_cell = dict(self.qubit_cell)
        b.ancilla_cell = self.ancilla_cell
        b._routing = set(self._routing)
        return b

    def in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def place(self, cell: Cell, qubit: int, z_axis: str = Z_NS) -> None:
        if not self.in_bounds(cell):
            raise ValueError(f"cell {cell} out of bounds")
        if cell in self.patches:
            raise ValueError(f"cell {cell} already occupied")
        self.patches[cell] = Patch(cell, qubit, z_axis)
        self._routing.discard(cell)
        if qubit == ANCILLA:
            self.ancilla_cell = cell
        else:
            self.qubit_cell[qubit] = cell

    def remove(self, cell: Cell) -> None:
        p = self.patches.pop(cell)
        self._routing.add(cell)
        if p.qubit == ANCILLA:
            self.ancilla_cell = None
        else:
            self.qubit_cell.pop(p.qubit, None)

    def move_patch(self, qubit: int, new_cell: Cell, z_axis: Optional[str] = None) -> None:
        old = self.qubit_cell[qubit]
        p = self.patches[old]
        self.remove(old)
        self.place(new_cell, qubit, z_axis if z_axis is not None else p.z_axis)

    @property
    def n_qubits(self) -> int:
        return len(self.qubit_cell)

    # -- routing geometry ----------------------------------------------------
    def is_routing(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and cell not in self.patches

    def routing_cells(self) -> Set[Cell]:
        """The empty (routing) tiles.  Returned set is live -- do not mutate it."""
        return self._routing

    def boundary_sides(self, z_axis: str, btype: str) -> Tuple[str, ...]:
        """Which sides expose a boundary of type ``btype`` ('X' or 'Z')."""
        if btype == "Z":
            return ("N", "S") if z_axis == Z_NS else ("E", "W")
        return ("E", "W") if z_axis == Z_NS else ("N", "S")

    def edge_routing_cells(self, cell: Cell, btype: str) -> List[Cell]:
        """Routing tiles adjacent to the ``btype`` boundary of the patch at ``cell``."""
        p = self.patches[cell]
        sides = self.boundary_sides(p.z_axis, btype)
        nb = _neighbors(cell)
        return [nb[s] for s in sides if self.is_routing(nb[s])]

    def all_edge_routing_cells(self, cell: Cell) -> List[Cell]:
        return self.edge_routing_cells(cell, "X") + self.edge_routing_cells(cell, "Z")

    def exposes(self, qubit: int, btype: str) -> bool:
        return len(self.edge_routing_cells(self.qubit_cell[qubit], btype)) > 0

    # -- routing-graph connectivity -----------------------------------------
    def _routing_components(self) -> Dict[Cell, int]:
        """Label connected components of the routing graph (4-connectivity)."""
        comp: Dict[Cell, int] = {}
        cid = 0
        cells = self.routing_cells()
        for start in cells:
            if start in comp:
                continue
            stack = [start]
            comp[start] = cid
            while stack:
                cur = stack.pop()
                for nb in _neighbors(cur).values():
                    if nb in cells and nb not in comp:
                        comp[nb] = cid
                        stack.append(nb)
            cid += 1
        return comp

    # -- scoring metrics (Module 1) -----------------------------------------
    def connectivity(self) -> int:
        """``C(B)``: 1 iff every data patch reaches the ancilla's routing
        component on at least one boundary, and the ancilla exposes both an X and
        a Z boundary to routing."""
        if self.ancilla_cell is None or not self.qubit_cell:
            return 0
        comp = self._routing_components()
        anc_cells = self.all_edge_routing_cells(self.ancilla_cell)
        if not anc_cells:
            return 0
        # ancilla must expose both X and Z edges to routing
        if not self.edge_routing_cells(self.ancilla_cell, "X"):
            return 0
        if not self.edge_routing_cells(self.ancilla_cell, "Z"):
            return 0
        anc_comps = {comp[c] for c in anc_cells}
        for qubit, cell in self.qubit_cell.items():
            edges = self.all_edge_routing_cells(cell)
            if not edges:
                return 0
            if not any(comp[e] in anc_comps for e in edges):
                return 0
        return 1

    def _connected_to_ancilla(self, cell: Cell, btype: str, comp, anc_comps) -> bool:
        return any(comp[e] in anc_comps for e in self.edge_routing_cells(cell, btype))

    def nx(self) -> int:
        comp = self._routing_components()
        if self.ancilla_cell is None:
            return 0
        anc_comps = {comp[c] for c in self.all_edge_routing_cells(self.ancilla_cell)}
        return sum(
            1 for cell in self.qubit_cell.values()
            if self._connected_to_ancilla(cell, "X", comp, anc_comps)
        )

    def nz(self) -> int:
        comp = self._routing_components()
        if self.ancilla_cell is None:
            return 0
        anc_comps = {comp[c] for c in self.all_edge_routing_cells(self.ancilla_cell)}
        return sum(
            1 for cell in self.qubit_cell.values()
            if self._connected_to_ancilla(cell, "Z", comp, anc_comps)
        )

    def ne(self) -> int:
        """Number of data-patch-to-routing edges (density penalty)."""
        return sum(len(self.all_edge_routing_cells(cell)) for cell in self.qubit_cell.values())

    def score(self) -> float:
        """Layout score ``S(B) = C(B) * (Nx + Nz - alpha_e * Ne)`` (Eq. 1)."""
        c = self.connectivity()
        if c == 0:
            return 0.0
        return c * (self.nx() + self.nz() - self.alpha_e * self.ne())

    # -- Dijkstra bus routing (Module 3) ------------------------------------
    def shortest_bus(
        self,
        terminal_groups: List[List[Cell]],
        forbidden: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        """Approximate minimum-size routing region (bus) touching every group.

        Each entry of ``terminal_groups`` is a set of acceptable routing tiles
        (the boundary tiles of one involved patch, or the ancilla's boundary
        tiles); the bus must touch at least one tile from every group.  Built by
        connecting each group to a growing tree with multi-source Dijkstra (a
        Steiner-tree heuristic, paper Step 5).  ``forbidden`` tiles -- buses
        already claimed this time layer -- are excluded.  Returns the routing
        tiles used, or ``None`` if some group is unreachable.
        """
        routing = self.routing_cells()
        if forbidden:
            routing = routing - forbidden
        groups = [[c for c in g if c in routing] for g in terminal_groups]
        if any(not g for g in groups):
            return None
        # seed the tree with the smallest group to limit over-counting
        groups.sort(key=len)
        tree: Set[Cell] = set(groups[0])
        for g in groups[1:]:
            if tree.intersection(g):
                continue
            path = self._multi_source_to_tree(g, tree, routing)
            if path is None:
                return None
            tree.update(path)
        return sorted(tree)

    def _multi_source_to_tree(
        self, sources: List[Cell], tree: Set[Cell], routing: Set[Cell]
    ) -> Optional[List[Cell]]:
        """Shortest path from any source cell to the current tree (Dijkstra)."""
        dist: Dict[Cell, int] = {}
        prev: Dict[Cell, Cell] = {}
        pq: List[Tuple[int, Cell]] = []
        for s in sources:
            if s in tree:
                return [s]
            dist[s] = 0
            heapq.heappush(pq, (0, s))
        while pq:
            d, cur = heapq.heappop(pq)
            if cur in tree:
                path = [cur]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return path
            if d > dist.get(cur, 1 << 30):
                continue
            for nb in _neighbors(cur).values():
                if nb not in routing:
                    continue
                nd = d + 1
                if nd < dist.get(nb, 1 << 30):
                    dist[nb] = nd
                    prev[nb] = cur
                    heapq.heappush(pq, (nd, nb))
        return None

    # -- diagnostics ---------------------------------------------------------
    def render(self) -> str:
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                p = self.patches.get((r, c))
                if p is None:
                    row.append(" . ")
                elif p.is_ancilla:
                    row.append(" A ")
                else:
                    row.append(f"{p.qubit:2d}{'|' if p.z_axis == Z_NS else '-'}")
            lines.append("".join(row))
        return "\n".join(lines)


# -- fixed reference layouts (Fig. 4) ---------------------------------------

def sparse_layout(n: int, alpha_e: float = 0.2) -> Board:
    """Every data patch isolated by routing on all four sides (Fig. 4b)."""
    cols_data = max(1, int(n ** 0.5 + 0.999))
    rows_data = (n + cols_data - 1) // cols_data
    rows = 2 * rows_data + 1
    cols = 2 * cols_data + 1
    b = Board(rows, cols, alpha_e)
    b.place((0, 0), ANCILLA, Z_NS)
    q = 0
    for rd in range(rows_data):
        for cd in range(cols_data):
            if q >= n:
                break
            b.place((2 * rd + 1, 2 * cd + 1), q, Z_NS)
            q += 1
    return b


def standard_layout(n: int, alpha_e: float = 0.2) -> Board:
    """Data patches packed in rows, a routing row between adjacent rows (Fig. 4c)."""
    cols_data = max(2, int(n ** 0.5 + 0.999))
    rows_data = (n + cols_data - 1) // cols_data
    rows = 2 * rows_data + 1
    cols = cols_data + 1
    b = Board(rows, cols, alpha_e)
    b.place((0, cols - 1), ANCILLA, Z_NS)
    q = 0
    for rd in range(rows_data):
        for cd in range(cols_data):
            if q >= n:
                break
            b.place((2 * rd + 1, cd), q, Z_NS)
            q += 1
    return b


def scaled_layout(n: int, side: int, alpha_e: float = 0.2) -> Optional[Board]:
    """A data layout that interpolates compact -> sparse with ``side``.

    ``n`` data patches are spread evenly across a ``side x side`` extent (plus an
    ancilla border).  At the minimal ``side`` the patches are packed (compact:
    shared X boundaries, rotation-bound); as ``side`` grows they separate
    (sparse: both boundaries exposed, rotation-free but long routing paths).
    Used to sweep board size and expose the time/path/error trade-off of Fig. 10.
    Returns ``None`` if ``n`` patches do not fit.
    """
    import math as _math

    k = _math.ceil(_math.sqrt(n))
    if side < k:
        return None
    board = Board(side + 1, side + 1, alpha_e)
    board.place((0, 0), ANCILLA, Z_NS)

    def _spread(count: int, span: int) -> List[int]:
        if count == 1:
            return [1]
        return [round(1 + i * (span - 1) / (count - 1)) for i in range(count)]

    rows = _spread(k, side)
    cols = _spread(k, side)
    cells: List[Cell] = []
    for r in rows:
        for c in cols:
            if (r, c) != (0, 0) and (r, c) not in cells:
                cells.append((r, c))
    if len(cells) < n:
        return None
    for q, cell in enumerate(cells[:n]):
        board.place(cell, q, Z_NS)
    return board


def compact_layout(n: int, alpha_e: float = 0.2) -> Board:
    """Densely packed data block, Litinski's compact block (Fig. 4a).

    Data patches fill two-row bands; each band is preceded by a routing row, so
    both rows of every band touch routing on exactly one boundary (the top row
    to the band's routing row, the bottom row to the next band's).  This is the
    minimal-footprint valid arrangement: adjacent data patches share their X
    boundaries, leaving only Z boundaries exposed, which is why compact layouts
    are rotation-bound.
    """
    cols_data = max(2, int((n / 2) ** 0.5 + 0.999) * 2)
    bands = (n + 2 * cols_data - 1) // (2 * cols_data)
    rows = 3 * bands + 1  # [routing, data, data] per band + trailing routing row
    cols = cols_data + 1  # +1 routing/bus column
    b = Board(rows, cols, alpha_e)
    b.place((0, cols - 1), ANCILLA, Z_NS)
    q = 0
    for band in range(bands):
        for dr in range(2):
            r = band * 3 + 1 + dr
            for cd in range(cols_data):
                if q >= n:
                    break
                b.place((r, cd), q, Z_NS)
                q += 1
    return b
