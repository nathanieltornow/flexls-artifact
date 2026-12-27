"""Logical-cycle simulation of Pauli-based computation under lattice surgery.

The simulator executes a transpiled operation sequence on a layout, one logical
cycle at a time.  Each cycle it advances cultivation on every cultivator, gathers
the operations that are ready (front-of-line on all their data patches), and
packs as many as fit onto the free patches.  Magic state availability is
stochastic: a cultivator delivers a magic state only after its sampled cultivation
time elapses, and any cultivator used for routing has its in-progress cultivation
dropped and restarted.  This interruption truncates the long tail of the
cultivation-time distribution, the central PureMagic effect.

Two further sources of nondeterminism are modeled: cultivation completion times
(sampled per attempt) and T-state injection failures (each Pauli product has a
50% chance of needing an extra S-gate correction, inserted into the schedule).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .cultivation import LAMBDA, CODE_DISTANCE, sample_cultivation_cycles
from .layout import Cell, Layout, PatchType, make_layout
from .scheduler import DependencyTracker, RouteRequest, pack_cycle
from .transpile import CliffordOp, PauliProduct, TranspileResult


@dataclass
class SimOp:
    """An operation as seen by the simulator."""

    data_cells: tuple[Cell, ...]
    needs_magic: bool
    single: bool
    hold_cycles: int


@dataclass
class SimConfig:
    lam: float = LAMBDA
    code_distance: int = CODE_DISTANCE
    model_t_failures: bool = True
    magic_always_ready: bool = False  # set cultivation time to 1 (DASCOT comparison)
    # If set, every cultivation takes exactly this many cycles (rounded, >= 1) with
    # no exponential variance, instead of sampling from the cultivation model.
    fixed_cultivation_cycles: float | None = None
    seed: int = 0


@dataclass
class SimResult:
    layout_mode: str
    n_patches: int
    cycles: int
    n_operations: int
    n_products: int
    volume: int
    efficiency: float
    cultivation_times: list[int]  # cultivation time of each delivered magic state
    products_per_cycle: list[int]
    t_failures: int
    # Tile-cycles holding live logical information: data patches every cycle,
    # plus routing/ancilla cells while an operation occupies them (including
    # the consumed magic cell in its consumption cycle). Cells that are merely
    # cultivating are excluded — their spacetime belongs to magic-state
    # production, whose error is end-to-end per state, not per block. Idle
    # routing cells hold no logical qubit and are excluded as well.
    occupied_blocks: int = 0


def _build_ops(
    layout: Layout, transpiled: TranspileResult, cfg: SimConfig, rng: random.Random
) -> list[SimOp]:
    """Map transpiled operations to SimOps, inserting T-failure corrections."""
    ops: list[SimOp] = []
    n_failures = 0
    for op in transpiled.operations:
        if isinstance(op, PauliProduct):
            cells = tuple({layout.data_cell_of(q) for q in op.support})
            ops.append(SimOp(cells, needs_magic=True, single=(op.weight == 1),
                             hold_cycles=1))
            if cfg.model_t_failures and rng.random() < 0.5:
                # Injection failed: schedule an S-gate correction on the same
                # patches.  A one-patch correction is a single-qubit Clifford —
                # a joint P(x)Y measurement holding the data patch and one
                # adjacent ancilla for three consecutive logical cycles.  A
                # multi-patch correction is a joint Pauli measurement at the
                # usual one-cycle cost.
                ops.append(SimOp(cells, needs_magic=False, single=(len(cells) == 1),
                                 hold_cycles=3 if len(cells) == 1 else 1))
                n_failures += 1
        elif isinstance(op, CliffordOp):
            cells = tuple({layout.data_cell_of(q) for q in op.qubits})
            if not cells:
                continue  # purely single-qubit realization: free frame update
            ops.append(SimOp(cells, needs_magic=False, single=(len(cells) == 1),
                             hold_cycles=op.cycles))
    _build_ops.last_failures = n_failures  # type: ignore[attr-defined]
    return ops


class _Cultivation:
    """Per-cultivator cultivation state with sampling and interruption."""

    def __init__(self, layout: Layout, cfg: SimConfig, rng: random.Random):
        self.cfg = cfg
        self.rng = rng
        self.remaining: dict[Cell, int] = {}
        self.ready: dict[Cell, bool] = {}
        self.sampled: dict[Cell, int] = {}
        # Cultivation time of every magic state actually delivered (became
        # ready).  Cultivators interrupted before delivery are culled and never
        # appear here, which truncates the distribution for PureMagic.
        self.delivered: list[int] = []
        for c in layout.cultivators:
            self._restart(c)

    def _sample(self) -> int:
        if self.cfg.fixed_cultivation_cycles is not None:
            return max(1, round(self.cfg.fixed_cultivation_cycles))
        if self.cfg.magic_always_ready:
            return 1
        return sample_cultivation_cycles(self.rng, self.cfg.lam, self.cfg.code_distance)

    def _restart(self, c: Cell) -> None:
        t = self._sample()
        self.sampled[c] = t
        self.remaining[c] = t
        self.ready[c] = False

    def advance(self, frozen: set[Cell]) -> None:
        for c, rem in self.remaining.items():
            if self.ready[c] or c in frozen:
                continue
            rem -= 1
            self.remaining[c] = rem
            if rem <= 0:
                self.ready[c] = True
                self.delivered.append(self.sampled[c])

    def ready_cells(self, free: set[Cell]) -> set[Cell]:
        return {c for c in self.sampled if self.ready[c] and c in free}

    def interrupt(self, c: Cell) -> int | None:
        """Drop a cultivator's progress; return its sampled time if it was ready."""
        delivered = self.sampled[c] if self.ready[c] else None
        self._restart(c)
        return delivered


def simulate(
    transpiled: TranspileResult,
    mode: str,
    config: SimConfig | None = None,
    layout: Layout | None = None,
) -> SimResult:
    """Run the cycle-by-cycle simulation and return aggregate metrics."""
    cfg = config or SimConfig()
    rng = random.Random(cfg.seed)
    if layout is None:
        layout = make_layout(transpiled.n_qubits, mode)

    ops = _build_ops(layout, transpiled, cfg, rng)
    t_failures = getattr(_build_ops, "last_failures", 0)
    dep = DependencyTracker([op.data_cells for op in ops])
    cult = _Cultivation(layout, cfg, rng)

    # Active multi-cycle reservations: op_id -> (cells, last_cycle_occupied).
    reservations: dict[int, tuple[frozenset[Cell], int]] = {}
    in_progress: set[int] = set()
    all_routing = set(layout.routing_cells)
    # Dual-purpose ancilla cultivators (PureMagic) lose cultivation when routed
    # through; dedicated peripheral magic patches (bus) are disrupted only when
    # their magic state is consumed.
    ancilla_cultivators = {
        c for c in cult.sampled if layout.cell_type[c] == PatchType.ANCILLA
    }

    products_per_cycle: list[int] = []
    cycle = 0
    occupied_blocks = 0
    n_data = len(layout.data_cells)

    while not dep.all_done:
        cycle += 1
        held: set[Cell] = set()
        for cells, _ in reservations.values():
            held |= cells

        # Advance cultivation on cultivators not currently occupied.
        cult.advance(frozen=held)

        free = all_routing - held
        ready_magic = cult.ready_cells(free)

        # Ready operations not already running.
        ready_ids = [op_id for op_id in dep.ready() if op_id not in in_progress]
        requests = [
            RouteRequest(
                op_id,
                ops[op_id].data_cells,
                ops[op_id].single,
                needs_magic=ops[op_id].needs_magic,
                hold_cycles=ops[op_id].hold_cycles,
            )
            for op_id in ready_ids
        ]

        results = pack_cycle(layout, requests, free, ready_magic)

        used_cultivators: set[Cell] = set()
        occupied = set(held)
        n_products = 0
        for res in results:
            used_cultivators |= res.cells & ancilla_cultivators
            occupied |= res.cells
            if res.magic is not None:
                n_products += 1
                used_cultivators.add(res.magic)
                occupied.add(res.magic)
            if res.hold_cycles <= 1:
                dep.complete(res.op_id)
            else:
                in_progress.add(res.op_id)
                reservations[res.op_id] = (res.cells, cycle + res.hold_cycles - 1)

        occupied_blocks += n_data + len(occupied)
        products_per_cycle.append(n_products)

        # Interrupt cultivation on every used cultivator (consumed or routed-through).
        for c in used_cultivators:
            cult.interrupt(c)

        # Retire reservations whose last occupied cycle is now complete.
        for op_id in list(reservations):
            cells, last = reservations[op_id]
            if last <= cycle:
                del reservations[op_id]
                in_progress.discard(op_id)
                dep.complete(op_id)

    n_patches = layout.n_patches
    volume = n_patches * cycle
    return SimResult(
        layout_mode=mode,
        n_patches=n_patches,
        cycles=cycle,
        n_operations=len(ops),
        n_products=transpiled.n_t_gates,
        volume=volume,
        efficiency=1.0 / volume if volume else 0.0,
        cultivation_times=cult.delivered,
        products_per_cycle=products_per_cycle,
        t_failures=t_failures,
        occupied_blocks=occupied_blocks,
    )
