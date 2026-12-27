"""SAM floorplans and their memory-density / access-latency models.

Two space-efficient SAM designs from the reference, plus the conventional
baseline and a hybrid. Access cost has two parts:

* a **seek** -- moving the (empty) scan cell / shifting a row into the scan line
  to reach a target. This is cheap, ~1 beat per step, and benefits from access
  locality: revisiting the same neighbourhood costs almost nothing. In-memory
  operations pay only a seek.
* a **port move** -- physically sliding a *data* cell all the way to the CR port
  (for ``LD``) or out to a storage cell (for ``ST``). This is expensive,
  several beats per step. Only ``LD``/``ST`` pay it.

Designs:

* **Point-SAM** -- a single scan cell slid like a sliding puzzle. Seeks are
  Chebyshev-cheap; a port move costs ``W + H + 6*min(W,H) + 5*|W-H|`` beats
  (4 / 3 instead of 6 / 5 once a load has freed a second empty cell), ~7-8
  sqrt(n) worst case. Highest density.
* **Line-SAM** -- a full scan-line column spans the grid height. A target row is
  shifted into the line (horizontal seek, free along a row); a load then
  transports vertically to the CR port, ~0.5 sqrt(n) worst case. Lower latency,
  slightly lower density.
* **Conventional** -- the optimistic 1/2-filling baseline: 50% density, but
  unit-time random access, so every access costs nothing.

Densities exclude Magic State Factories, matching the reference. The dynamic
state (variable -> cell map, empty cells, scan focus) is tracked so the
simulator can charge realistic, locality-dependent latencies.

Reference: Kobori et al., LSQCA, HPCA 2025, Sec. IV-C / V (arXiv:2412.20486).
"""

from __future__ import annotations

import math
from copy import deepcopy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


def _grid_side(n_positions: int) -> int:
    """Side of the smallest near-square grid holding ``n_positions`` cells."""
    return max(1, math.isqrt(max(1, n_positions) - 1) + 1)


@dataclass
class Floorplan(ABC):
    """Abstract SAM design holding ``n`` data cells across ``n_banks`` banks."""

    n: int
    n_banks: int = 1
    cr_cols: int = 2

    _pos: dict[str, tuple[int, int, int]] = field(default_factory=dict, init=False)
    _empties: list[set[tuple[int, int]]] = field(default_factory=list, init=False)

    _scan_positions: int = 1  # empty slots the geometry reserves per bank

    def __post_init__(self) -> None:
        if self.n_banks < 1:
            raise ValueError("n_banks must be >= 1")

    # --- static geometry -------------------------------------------------
    @property
    @abstractmethod
    def aux_cells(self) -> int:
        """Auxiliary (non-data) cells: scan cells/lines summed over banks."""

    @property
    @abstractmethod
    def cr_cells(self) -> int:
        """Cells devoted to the Computational Register."""

    @property
    def total_cells(self) -> int:
        return self.n + self.aux_cells + self.cr_cells

    @property
    def memory_density(self) -> float:
        return self.n / self.total_cells

    def bank_capacity(self, bank: int) -> int:
        base, extra = divmod(self.n, self.n_banks)
        return base + (1 if bank < extra else 0)

    def _bank_side(self, bank: int) -> int:
        return _grid_side(self.bank_capacity(bank) + self._scan_positions)

    # --- dynamic state ---------------------------------------------------
    def reset(self, variables: list[str]) -> None:
        if len(variables) > self.n:
            raise ValueError(f"{len(variables)} variables exceed capacity n={self.n}")
        self._pos = {}
        self._empties = []
        sides = [self._bank_side(b) for b in range(self.n_banks)]
        # Trim each bank's grid (row-major) to exactly capacity + scan slots, so
        # the partial bottom row is dropped: a point-SAM bank holds one scan cell,
        # not a whole spare row (paper Sec. IV-C footnote). A load then frees a
        # second empty, which _fast() detects to switch to the cheaper moves.
        all_cells = []
        for b in range(self.n_banks):
            n_cells = self.bank_capacity(b) + self._scan_positions
            grid = [(r, c) for r in range(sides[b]) for c in range(sides[b])]
            all_cells.append(grid[:n_cells])
        used: list[set[tuple[int, int]]] = [set() for _ in range(self.n_banks)]
        for i, var in enumerate(variables):
            b = i % self.n_banks
            cell = all_cells[b][len(used[b])]
            used[b].add(cell)
            self._pos[var] = (b, cell[0], cell[1])
        for b in range(self.n_banks):
            self._empties.append(set(all_cells[b]) - used[b])
        self._init_seek_state()

    def bank_of(self, var: str) -> int:
        return self._pos[var][0]

    # --- access costs ----------------------------------------------------
    # The seek state models where the auxiliary structure currently sits: a
    # single roaming scan cell for point-SAM, the per-row shift offsets for
    # line-SAM. ``_seek`` charges the cost to reach a target and advances that
    # state; ``_set_seek`` advances it without charge (after a port move places
    # a cell); ``_after_port`` is the state left once a cell has been delivered
    # to / taken from the CR port.
    @abstractmethod
    def _init_seek_state(self) -> None:
        """Initialise per-bank seek state to the rest position."""

    @abstractmethod
    def _seek(self, bank: int, r: int, c: int) -> int:
        """Beats to bring the scan cell/line to cell (r,c); advances state."""

    @abstractmethod
    def _set_seek(self, bank: int, r: int, c: int) -> None:
        """Advance seek state to (r,c) without charging (cost paid elsewhere)."""

    @abstractmethod
    def _after_port(self, bank: int) -> None:
        """Seek state after a port move (cell delivered to / fetched from CR)."""

    @abstractmethod
    def _port_move_cost(self, bank: int, r: int, c: int, fast: bool) -> int:
        """Beats to slide a data cell between (r,c) and the CR port."""

    @abstractmethod
    def _port_distance(self, bank: int, r: int, c: int) -> int:
        """Distance of (r,c) from the CR port (for locality-aware placement)."""

    def _fast(self, bank: int) -> bool:
        return len(self._empties[bank]) >= 2

    def inmem_latency(self, var: str) -> int:
        b, r, c = self._pos[var]
        return self._seek(b, r, c)

    def load_latency(self, var: str) -> int:
        b, r, c = self._pos[var]
        cost = self._seek(b, r, c) + self._port_move_cost(b, r, c, self._fast(b))
        self._empties[b].add((r, c))
        del self._pos[var]
        self._after_port(b)
        return cost

    def store_latency(self, var: str, bank: int, locality_aware: bool = True) -> int:
        empties = self._empties[bank]
        if not empties:
            raise RuntimeError(f"bank {bank} full; cannot store {var}")
        if locality_aware:
            # Put the qubit in the empty cell nearest the port: recently used
            # data migrates close to CR, exploiting temporal locality.
            cell = min(empties, key=lambda rc: self._port_distance(bank, *rc))
        else:
            cell = max(empties, key=lambda rc: self._port_distance(bank, *rc))
        cost = self._port_move_cost(bank, cell[0], cell[1], self._fast(bank))
        empties.discard(cell)
        self._pos[var] = (bank, cell[0], cell[1])
        self._set_seek(bank, cell[0], cell[1])
        return cost

    def cnot_memory_work(
        self, first: str, second: str, locality_aware: bool = True
    ) -> dict[int, int]:
        """Execute the optimized CNOT movement and return work per SAM bank.

        The operand with the shorter current load is moved into CR. The other
        remains in SAM for the in-memory operation, then the loaded operand is
        immediately stored using the locality-aware policy from Sec. VI-A.
        """
        choices = []
        for loaded, resident in ((first, second), (second, first)):
            candidate = deepcopy(self)
            loaded_bank = candidate.bank_of(loaded)
            load = candidate.load_latency(loaded)
            resident_bank = candidate.bank_of(resident)
            seek = candidate.inmem_latency(resident)
            store = candidate.store_latency(
                loaded, loaded_bank, locality_aware=locality_aware
            )
            work: dict[int, int] = {}
            work[loaded_bank] = load + store
            work[resident_bank] = work.get(resident_bank, 0) + seek
            choices.append((load, sum(work.values()), candidate, work))

        _, _, chosen, work = min(choices, key=lambda choice: choice[:2])
        self.__dict__.update(chosen.__dict__)
        return work


@dataclass
class PointSAM(Floorplan):
    """Single scan cell per bank; sliding-puzzle access. Maximum density.

    Seek state is the roaming scan cell's position; reaching a target costs the
    Chebyshev distance from there (one diagonal-capable move per beat).
    """

    diag_beats: int = 6
    straight_beats: int = 5
    diag_beats_fast: int = 4  # with a second empty cell available
    straight_beats_fast: int = 3
    seek_beats: int = 1
    cr_fixed: int = 6  # most compact CR (2 columns x 3 rows)

    _scan_positions: int = 1
    _focus: list[tuple[int, int]] = field(default_factory=list, init=False)

    @property
    def aux_cells(self) -> int:
        return self.n_banks

    @property
    def cr_cells(self) -> int:
        return self.cr_fixed

    def _port_distance(self, bank: int, r: int, c: int) -> int:
        return r + c  # corner port at (0,0)

    def _init_seek_state(self) -> None:
        self._focus = [(0, 0) for _ in range(self.n_banks)]

    def _seek(self, bank: int, r: int, c: int) -> int:
        fr, fc = self._focus[bank]
        self._focus[bank] = (r, c)
        return self.seek_beats * max(abs(r - fr), abs(c - fc))

    def _set_seek(self, bank: int, r: int, c: int) -> None:
        self._focus[bank] = (r, c)

    def _after_port(self, bank: int) -> None:
        self._focus[bank] = (0, 0)  # scan cell rests at the port

    def _port_move_cost(self, bank: int, r: int, c: int, fast: bool) -> int:
        w, h = c, r  # distance to the corner port at (0,0)
        diag = self.diag_beats_fast if fast else self.diag_beats
        straight = self.straight_beats_fast if fast else self.straight_beats
        return (w + h) + diag * min(w, h) + straight * abs(w - h)


@dataclass
class LineSAM(Floorplan):
    """Full scan line per bank; vertical-distance access. Lower latency.

    The scan line is a column of auxiliary cells adjacent to every row, so any
    row can be served without vertical travel. Seek state is therefore *per row*:
    the column currently shifted onto the scan line for each row. Reaching cell
    (r,c) costs the incremental shift of that row, ``|c - aligned[r]|`` -- so a
    row already shifted near ``c`` (revisited, or accessed sequentially along the
    line) is cheap, capturing the spatial locality the design is built for.
    """

    move_beats: int = 1
    cr_fixed: int | None = None

    _scan_positions: int = 0  # scan line is separate columns, not in the grid
    _row_aligned: list[dict[int, int]] = field(default_factory=list, init=False)

    @property
    def aux_cells(self) -> int:
        return sum(self._bank_side(b) for b in range(self.n_banks))

    @property
    def cr_cells(self) -> int:
        if self.cr_fixed is not None:
            return self.cr_fixed
        return self.cr_cols * max(self._bank_side(b) for b in range(self.n_banks))

    def _port_row(self, bank: int) -> int:
        return self._bank_side(bank) // 2

    def _port_distance(self, bank: int, r: int, c: int) -> int:
        return abs(r - self._port_row(bank))

    def _init_seek_state(self) -> None:
        # Each row starts at home: column 0 aligned to the scan line.
        self._row_aligned = [dict() for _ in range(self.n_banks)]

    def _seek(self, bank: int, r: int, c: int) -> int:
        aligned = self._row_aligned[bank].get(r, 0)
        self._row_aligned[bank][r] = c
        return self.move_beats * abs(c - aligned)

    def _set_seek(self, bank: int, r: int, c: int) -> None:
        self._row_aligned[bank][r] = c

    def _after_port(self, bank: int) -> None:
        # The scan line spans all rows; rows keep their current shift.
        pass

    def _port_move_cost(self, bank: int, r: int, c: int, fast: bool) -> int:
        # Transport along the scan line to the CR port row.
        return self.move_beats * abs(r - self._port_row(bank))


@dataclass
class Conventional(Floorplan):
    """Optimistic 1/2-filling baseline: 50% density, unit-time random access."""

    density: float = 0.5
    _scan_positions: int = 0

    @property
    def aux_cells(self) -> int:
        return round(self.n * (1.0 - self.density) / self.density)

    @property
    def cr_cells(self) -> int:
        return 0

    def bank_of(self, var: str) -> int:
        return -1

    def load_latency(self, var: str) -> int:
        return 0

    def store_latency(self, var: str, bank: int, locality_aware: bool = True) -> int:
        return 0

    def _port_distance(self, bank: int, r: int, c: int) -> int:
        return 0

    def _init_seek_state(self) -> None:
        pass

    def _seek(self, bank: int, r: int, c: int) -> int:
        return 0

    def _set_seek(self, bank: int, r: int, c: int) -> None:
        pass

    def _after_port(self, bank: int) -> None:
        pass

    def _port_move_cost(self, bank: int, r: int, c: int, fast: bool) -> int:
        return 0


@dataclass
class HybridFloorplan(Floorplan):
    """A conventional region attached to a SAM (Sec. V-D).

    A fraction ``f`` of the data cells (the hot ones, supplied first) live in a
    conventional floorplan with unit-time access; the rest live in ``sam``.
    ``f=0`` reduces to pure SAM and ``f=1`` to the conventional baseline.
    """

    f: float = 0.0
    sam: Floorplan | None = None
    conv_density: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sam is None:
            raise ValueError("HybridFloorplan requires a base `sam`")
        if not 0.0 <= self.f <= 1.0:
            raise ValueError("f must be in [0, 1]")
        self._conv_vars: set[str] = set()
        self._sam: Floorplan | None = None

    @property
    def n_conv(self) -> int:
        return round(self.n * self.f)

    @property
    def n_sam(self) -> int:
        return self.n - self.n_conv

    @property
    def _sam_view(self) -> Floorplan:
        assert self.sam is not None
        return type(self.sam)(n=max(1, self.n_sam), n_banks=self.sam.n_banks)

    @property
    def aux_cells(self) -> int:
        conv_aux = round(self.n_conv * (1.0 - self.conv_density) / self.conv_density)
        sam_aux = self._sam_view.aux_cells if self.n_sam > 0 else 0
        return conv_aux + sam_aux

    @property
    def cr_cells(self) -> int:
        # At f=1 the SAM is empty, so the floorplan is the pure conventional
        # baseline -- no scan cells/lines or CR.
        return self._sam_view.cr_cells if self.n_sam > 0 else 0

    def reset(self, variables: list[str]) -> None:
        self._conv_vars = set(variables[: self.n_conv])
        self._sam = self._sam_view
        self._sam.reset(variables[self.n_conv :])

    def bank_of(self, var: str) -> int:
        if var in self._conv_vars:
            return -1
        assert self._sam is not None
        return self._sam.bank_of(var)

    def load_latency(self, var: str) -> int:
        if var in self._conv_vars:
            return 0
        assert self._sam is not None
        return self._sam.load_latency(var)

    def store_latency(self, var: str, bank: int, locality_aware: bool = True) -> int:
        if var in self._conv_vars:
            return 0
        assert self._sam is not None
        return self._sam.store_latency(var, bank, locality_aware)

    def inmem_latency(self, var: str) -> int:
        if var in self._conv_vars:
            return 0
        assert self._sam is not None
        return self._sam.inmem_latency(var)

    # Access is delegated to the sub-floorplans above, so the per-bank seek
    # hooks are never invoked on the hybrid wrapper itself.
    def _init_seek_state(self) -> None:  # pragma: no cover
        pass

    def _seek(self, bank, r, c):  # pragma: no cover
        raise NotImplementedError

    def _set_seek(self, bank, r, c):  # pragma: no cover
        raise NotImplementedError

    def _after_port(self, bank):  # pragma: no cover
        raise NotImplementedError

    def _port_move_cost(self, bank, r, c, fast):  # pragma: no cover
        raise NotImplementedError

    def _port_distance(self, bank, r, c):  # pragma: no cover
        raise NotImplementedError
