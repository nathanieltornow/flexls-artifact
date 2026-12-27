"""Surface-code patch layouts on a 2D grid.

Logical qubits are stored in double-qubit data patches (two logical qubits per
patch).  Routing happens by lattice surgery through ancilla patches; magic
states are produced by cultivator patches.  Two layouts are modeled:

* ``bus``: data patches embedded in a mesh of dedicated bus (routing-only)
  ancilla, surrounded by a peripheral ring of magic cultivators.  The number of
  cultivators scales with the perimeter, ~O(sqrt(N)).
* ``puremagic``: the same data mesh, but every non-data ancilla is dual-purpose
  (routes when needed, cultivates otherwise) and there is no magic ring.  The
  number of cultivators scales with the ancilla area, ~O(N), and the total patch
  count is smaller.

Each grid cell is one code-patch tile.  A double-qubit data patch spans a
2x1 rectangle (two horizontally adjacent cells); ancilla and magic patches
are single cells.  A routing path is a connected set of routing cells
(ancilla or magic).  A data patch is a terminal reached by a routing cell
orthogonally adjacent to either of its halves; paths do not pass through
data patches.  Both logical qubits of a data patch share the physical patch,
so a patch can serve only one Pauli product per cycle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

Cell = tuple[int, int]  # (row, col)


class PatchType(Enum):
    DATA = "data"
    ANCILLA = "ancilla"  # bus (routing only) or dual-purpose, per mode
    MAGIC = "magic"      # dedicated peripheral cultivator (bus layout only)


@dataclass
class Footprint:
    """The logical-qubit space footprint of a layout.

    ``total_patches`` is the tile count ``N`` that enters the spacetime volume
    ``V = N * L`` (a 2x1 data patch contributes two tiles; ``data_patches``
    counts its tiles likewise, so the breakdown sums to the total).
    ``physical_qubits(d)`` converts to physical qubits assuming roughly
    ``2 d**2`` physical qubits per tile at distance ``d``.
    """

    mode: str
    n_qubits: int
    total_patches: int
    data_patches: int
    ancilla_patches: int
    magic_patches: int
    cultivators: int
    rows: int
    cols: int

    def physical_qubits(self, code_distance: int = 17) -> int:
        return self.total_patches * 2 * code_distance ** 2

    def __str__(self) -> str:
        return (
            f"{self.mode} layout for {self.n_qubits} qubits: "
            f"{self.total_patches} patches "
            f"({self.data_patches} data, {self.ancilla_patches} ancilla, "
            f"{self.magic_patches} magic; {self.cultivators} cultivators) "
            f"on a {self.rows}x{self.cols} grid"
        )


@dataclass
class Layout:
    mode: str  # "bus" or "puremagic"
    n_qubits: int
    rows: int
    cols: int
    cell_type: dict[Cell, PatchType]
    qubit_cell: list[Cell]            # data cell holding each logical qubit
    cultivators: frozenset[Cell]      # cells that can produce magic states
    routing_cells: frozenset[Cell]    # cells a path may traverse
    data_cells: frozenset[Cell]
    access: dict[Cell, tuple[Cell, ...]]  # data cell -> adjacent routing cells

    @property
    def n_patches(self) -> int:
        """Total tile count N, used in the spacetime volume V = N * L."""
        return len(self.cell_type)

    @property
    def n_cultivators(self) -> int:
        return len(self.cultivators)

    @property
    def n_data_patches(self) -> int:
        """Number of double-qubit data patches (each spans two cells)."""
        return len(set(self.qubit_cell))

    @property
    def n_data_cells(self) -> int:
        return len(self.data_cells)

    @property
    def n_ancilla(self) -> int:
        return sum(1 for t in self.cell_type.values() if t == PatchType.ANCILLA)

    @property
    def n_magic(self) -> int:
        return sum(1 for t in self.cell_type.values() if t == PatchType.MAGIC)

    def footprint(self) -> "Footprint":
        """Logical-qubit space footprint of this layout."""
        return Footprint(
            mode=self.mode,
            n_qubits=self.n_qubits,
            total_patches=self.n_patches,
            data_patches=self.n_data_cells,
            ancilla_patches=self.n_ancilla,
            magic_patches=self.n_magic,
            cultivators=self.n_cultivators,
            rows=self.rows,
            cols=self.cols,
        )

    def neighbors(self, cell: Cell) -> list[Cell]:
        r, c = cell
        out = []
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (r + dr, c + dc)
            if nb in self.cell_type:
                out.append(nb)
        return out

    def routing_neighbors(self, cell: Cell) -> list[Cell]:
        return [nb for nb in self.neighbors(cell) if nb in self.routing_cells]

    def data_cell_of(self, qubit: int) -> Cell:
        return self.qubit_cell[qubit]


def _grid_dims(n_data: int) -> tuple[int, int]:
    """Rows/cols of double-patches for ``n_data`` data patches (near-square)."""
    dr = max(1, int(math.isqrt(n_data)))
    dc = math.ceil(n_data / dr)
    return dr, dc


def make_layout(n_qubits: int, mode: str) -> Layout:
    """Build a ``bus`` or ``puremagic`` layout sized for ``n_qubits`` qubits.

    Data patches are 2x1 rectangles on a ``(2*dr+1) x (3*dc+1)`` interior mesh:
    every patch has a routing row above and below and a routing column between
    horizontal neighbours.  The ``bus`` mode surrounds the mesh with a
    peripheral ring of magic cultivators, corners omitted (a corner tile
    touches the mesh only diagonally, so it could neither route nor deliver).
    """
    if mode not in ("bus", "puremagic"):
        raise ValueError(f"unknown layout mode {mode!r}")
    n_data = math.ceil(n_qubits / 2)
    dr, dc = _grid_dims(n_data)

    mesh_h = 2 * dr + 1
    mesh_w = 3 * dc + 1
    border = 1 if mode == "bus" else 0  # bus adds a peripheral magic ring

    rows = mesh_h + 2 * border
    cols = mesh_w + 2 * border

    # Place data patches in row-major order; each spans two cells.
    lefts: list[Cell] = []
    halves: set[Cell] = set()
    for i in range(dr):
        for j in range(dc):
            if len(lefts) < n_data:
                left = (2 * i + 1 + border, 3 * j + 1 + border)
                lefts.append(left)
                halves.add(left)
                halves.add((left[0], left[1] + 1))

    cell_type: dict[Cell, PatchType] = {}
    data_cells: list[Cell] = []
    for r in range(rows):
        for c in range(cols):
            cell = (r, c)
            on_border = (
                r < border or r >= rows - border or c < border or c >= cols - border
            )
            if border and r in (0, rows - 1) and c in (0, cols - 1):
                continue  # ring corners touch the mesh only diagonally: omitted
            if cell in halves:
                cell_type[cell] = PatchType.DATA
                data_cells.append(cell)
            elif on_border:
                cell_type[cell] = PatchType.MAGIC
            else:
                cell_type[cell] = PatchType.ANCILLA

    # Cultivators: dedicated magic ring (bus) or all ancilla (puremagic).
    if mode == "bus":
        cultivators = frozenset(
            cell for cell, t in cell_type.items() if t == PatchType.MAGIC
        )
    else:
        cultivators = frozenset(
            cell for cell, t in cell_type.items() if t == PatchType.ANCILLA
        )

    routing_cells = frozenset(
        cell for cell, t in cell_type.items() if t != PatchType.DATA
    )
    data_frozen = frozenset(data_cells)

    # Map each logical qubit to its data patch's left half (two qubits per patch).
    qubit_cell: list[Cell] = []
    for q in range(n_qubits):
        qubit_cell.append(lefts[q // 2])

    layout = Layout(
        mode=mode,
        n_qubits=n_qubits,
        rows=rows,
        cols=cols,
        cell_type=cell_type,
        qubit_cell=qubit_cell,
        cultivators=cultivators,
        routing_cells=routing_cells,
        data_cells=data_frozen,
        access={},
    )

    # Access: the routing neighbours of both halves, keyed by either half so a
    # lookup works from any data cell (left first, deterministic order).
    access: dict[Cell, tuple[Cell, ...]] = {}
    for left in lefts:
        right = (left[0], left[1] + 1)
        nbs = tuple(dict.fromkeys(
            layout.routing_neighbors(left) + layout.routing_neighbors(right)
        ))
        access[left] = nbs
        access[right] = nbs
    layout.access = access
    return layout


def circuit_footprint(n_qubits: int, mode: str = "puremagic") -> Footprint:
    """Space footprint a circuit of ``n_qubits`` logical qubits needs in ``mode``."""
    return make_layout(n_qubits, mode).footprint()
