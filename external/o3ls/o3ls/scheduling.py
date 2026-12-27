"""O3LS Module 3: loose scheduling.

Executes a Y-free Pauli instruction stream on a board, producing a
:class:`~o3ls.cost.Schedule`.  The scheduler walks the PDAG frontier and, in each
round, either

* runs a parallel batch of *executable* operations -- ones whose every qubit
  already exposes the required boundary type and whose routing buses (shortest
  Steiner trees found by Dijkstra, paper Step 5) are mutually disjoint -- as one
  measurement layer (cost 1), or
* when no operation is executable, performs the patch rotations needed to expose
  blocking boundaries as one rotation layer (cost 3).

``loose=True`` rotates a patch only when an imminent operation needs a boundary
type it does not expose (the paper's loose strategy).  ``loose=False`` models the
static scheduling of prior compilers: every operation is preceded by a rotation
of all its patches, whether or not it is necessary.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .cost import COST_MEASURE, COST_MOVE, COST_ROTATION, Layer, Schedule
from .layout import Board, Cell, Z_EW, Z_NS, _neighbors
from .pauli import PI_4, PI_8, Rotation
from .pdag import PDAG


def _needed_type(op: Rotation, q: int) -> str:
    """Boundary type qubit ``q`` must expose for ``op`` ('X', 'Z', or 'Y')."""
    return op.pauli.label_at(q)


def _exposes_after(board: Board, cell: Cell, btype: str, z_axis: str) -> bool:
    sides = board.boundary_sides(z_axis, btype)
    nb = _neighbors(cell)
    return any(board.is_routing(nb[s]) for s in sides)


def _can_expose(board: Board, cell: Cell, btype: str) -> bool:
    """True if some orientation of the patch exposes ``btype`` to routing."""
    return _exposes_after(board, cell, btype, Z_NS) or _exposes_after(board, cell, btype, Z_EW)


def _executable(board: Board, op: Rotation) -> bool:
    for q in op.pauli.support:
        bt = _needed_type(op, q)
        cell = board.qubit_cell[q]
        if bt == "Y":
            if not (board.edge_routing_cells(cell, "X") and board.edge_routing_cells(cell, "Z")):
                return False
        elif not board.edge_routing_cells(cell, bt):
            return False
    return True


def _forced_move_cost(board: Board, op: Rotation) -> int:
    """Lower bound on the one-step patch moves needed before ``op`` could
    route, from the board's geometry alone.

    The empty tiles split into connected pockets. Each support patch can meet
    the bus only in pockets adjacent to its needed boundary type in *some*
    orientation (rotations are priced separately). A single connected bus must
    reach every patch, so if the patches' pockets cannot be covered by one
    pocket, each additional pocket in a greedy minimum cover needs at least
    one patch move to bridge it; a patch whose needed type touches no routing
    tile in either orientation needs at least one move to free an edge.
    Returns at least 1 -- this is only called once routing has deadlocked.
    """
    comp: Dict[Cell, int] = {}
    n_comp = 0
    for start in board.routing_cells():
        if start in comp:
            continue
        comp[start] = n_comp
        stack = [start]
        while stack:
            for nb in _neighbors(stack.pop()).values():
                if board.is_routing(nb) and nb not in comp:
                    comp[nb] = n_comp
                    stack.append(nb)
        n_comp += 1

    unexposable = 0
    pocket_sets: List[Set[int]] = []
    for q in op.pauli.support:
        bt = _needed_type(op, q)
        cell = board.qubit_cell[q]
        nb = _neighbors(cell)
        pockets: Set[int] = set()
        exposable = True
        for t in ("X", "Z") if bt == "Y" else (bt,):
            cells = {
                nb[s]
                for z in (Z_NS, Z_EW)
                for s in board.boundary_sides(z, t)
                if board.is_routing(nb[s])
            }
            if not cells:
                exposable = False
                break
            pockets |= {comp[c] for c in cells}
        if not exposable:
            unexposable += 1
        else:
            pocket_sets.append(pockets)

    # Greedy minimum pocket cover; deterministic tie-break by pocket id.
    picks = 0
    remaining = pocket_sets
    while remaining:
        counts: Dict[int, int] = {}
        for ps in remaining:
            for p in ps:
                counts[p] = counts.get(p, 0) + 1
        best = min(counts, key=lambda p: (-counts[p], p))
        picks += 1
        remaining = [ps for ps in remaining if best not in ps]
    return max(1, (picks - 1) + unexposable)


def _orientation_exposing(board: Board, cell: Cell, btype: str) -> Optional[str]:
    if _exposes_after(board, cell, btype, board.patches[cell].z_axis):
        return board.patches[cell].z_axis
    for z in (Z_NS, Z_EW):
        if _exposes_after(board, cell, btype, z):
            return z
    return None


class _Scheduler:
    def __init__(self, board: Board, stream: List[Rotation], loose: bool):
        self.board = board.copy()
        self.pdag = PDAG(stream)
        self.loose = loose
        self.total_patches = self.board.n_qubits
        self.schedule = Schedule(
            n_total_patches=self.total_patches,
            board_tiles=self.board.rows * self.board.cols,
        )
        # Incremental frontier (Kahn's algorithm): track each node's remaining
        # predecessor count and the set of executable (in-degree zero) nodes, so
        # the frontier is maintained in O(1) amortised rather than rescanned.
        self._indeg = {nd.idx: len(nd.preds) for nd in self.pdag.nodes}
        self._ready: Set[int] = {i for i, d in self._indeg.items() if d == 0}
        self._n_remaining = len(self.pdag)

    def _remove(self, i: int) -> None:
        self._ready.discard(i)
        self._n_remaining -= 1
        for s in self.pdag.nodes[i].succs:
            self._indeg[s] -= 1
            if self._indeg[s] == 0:
                self._ready.add(s)

    def _frontier(self) -> List[int]:
        return list(self._ready)

    # -- routing ------------------------------------------------------------
    def _route(self, op: Rotation, used: Set[Cell]) -> Optional[Tuple[List[Cell], Set[Cell]]]:
        groups: List[List[Cell]] = []
        for q in op.pauli.support:
            bt = _needed_type(op, q)
            cell = self.board.qubit_cell[q]
            btypes = ("X", "Z") if bt == "Y" else (bt,)
            for t in btypes:
                free = [c for c in self.board.edge_routing_cells(cell, t) if c not in used]
                if not free:
                    return None  # required edge tile congested this layer
                groups.append(free)
        # Rotations follow the gate-teleportation protocol: the bus must also
        # reach the ancilla patch, where the magic state (pi/8) or |Y> state
        # (pi/4) is joined (paper Section IV-A). Concurrent rotations therefore
        # contend for the ancilla port's free edges. Plain measurements are
        # destructive Pauli measurements on the data patches alone.
        if op.angle in (PI_8, PI_4):
            anc = self.board.ancilla_cell
            if anc is None:
                return None
            port = [c for c in self.board.all_edge_routing_cells(anc) if c not in used]
            if not port:
                return None
            groups.append(port)
        bus = self.board.shortest_bus(groups, forbidden=used)
        if bus is None:
            return None
        occupied = set(bus) | {self.board.qubit_cell[q] for q in op.pauli.support}
        if occupied & used:
            return None
        return bus, occupied

    # -- one measurement layer ---------------------------------------------
    def _try_measure_layer(self) -> bool:
        frontier = self._frontier()
        batch: List[Tuple[int, List[Cell]]] = []
        used: Set[Cell] = set()
        active_patches: Set[Cell] = set()
        total_path = 0
        n_meas_patches = 0
        # deterministic order: heavier operators first improves bus sharing
        frontier.sort(key=lambda i: (-self.pdag.nodes[i].rot.pauli.weight, i))
        for i in frontier:
            op = self.pdag.nodes[i].rot
            if op.pauli.is_identity():
                self._remove(i)
                continue
            if not _executable(self.board, op):
                continue
            routed = self._route(op, used)
            if routed is None:
                continue
            bus, occupied = routed
            batch.append((i, bus))
            used |= occupied
            active_patches |= {self.board.qubit_cell[q] for q in op.pauli.support}
            total_path += len(bus)
            n_meas_patches += op.pauli.weight
        if not batch:
            return False
        n_idle = max(0, self.total_patches - len(active_patches))
        self.schedule.layers.append(
            Layer("measure", COST_MEASURE, n_meas_patches, total_path, 0, n_idle)
        )
        for i, _ in batch:
            self._remove(i)
        return True

    # -- one rotation layer -------------------------------------------------
    def _rotation_layer(self) -> bool:
        frontier = self._frontier()
        to_rotate: Dict[Cell, str] = {}
        for i in frontier:
            op = self.pdag.nodes[i].rot
            if op.pauli.is_identity():
                continue
            for q in op.pauli.support:
                bt = _needed_type(op, q)
                cell = self.board.qubit_cell[q]
                if cell in to_rotate:
                    continue
                if bt == "Y":
                    continue  # handled by Y-synthesis upstream; skip here
                if self.board.edge_routing_cells(cell, bt):
                    continue  # already exposes the needed boundary; no rotation
                z = _orientation_exposing(self.board, cell, bt)
                if z is not None and z != self.board.patches[cell].z_axis:
                    to_rotate[cell] = z
        if not to_rotate:
            return False
        for cell, z in to_rotate.items():
            p = self.board.patches[cell]
            self.board.move_patch(p.qubit, cell, z)
        n_idle = max(0, self.total_patches - len(to_rotate))
        # Static scheduling does not retain a beneficial orientation: it aligns a
        # patch for the current measurement and reverts afterwards, so each
        # required rotation is paid as a round trip.  Loose scheduling keeps the
        # orientation, paying once.  This is the redundant-rotation overhead of
        # Fig. 4 (right) / Observation 2.
        rounds = COST_ROTATION if self.loose else 2 * COST_ROTATION
        rotors = len(to_rotate) if self.loose else 2 * len(to_rotate)
        self.schedule.layers.append(
            Layer("rotate", rounds, 0, 0, rotors, n_idle)
        )
        return True

    # -- driver -------------------------------------------------------------
    def run(self) -> Schedule:
        guard = 0
        limit = 50 * (len(self.pdag) + 1)
        while self._n_remaining > 0:
            guard += 1
            if guard > limit:
                raise RuntimeError("scheduler failed to make progress")
            if self._try_measure_layer():
                continue
            if self._rotation_layer():
                continue
            if self._move_layer():
                continue
            # No single move unsticks anything; force the heaviest frontier op
            # through on its own priced layer so it is still counted (never
            # silently dropped).
            if not self._force_layer():
                break
        return self.schedule

    # Single-move relocations tried per deadlock before falling back to the
    # priced estimate; bounds the search on large boards where a route check
    # for a heavy product is itself expensive.
    MOVE_CANDIDATES = 64

    def _move_layer(self) -> bool:
        """Relocate one patch by one step so a stuck frontier operation can
        route (the paper's patch-operation mechanism, Fig. 4 / Observation 2).
        Only patches near the blockage are tried: the operation's own support
        and the patches crowding its access cells or the ancilla port — a
        move elsewhere cannot open its bus. The move is committed only if it
        keeps the routing region connected and actually unsticks an
        operation; heaviest operations first, deterministic order, at most
        ``MOVE_CANDIDATES`` route checks. Costs one move layer."""
        frontier = self._frontier()
        frontier.sort(key=lambda i: (-self.pdag.nodes[i].rot.pauli.weight, i))
        none: Set[Cell] = set()
        checks = 0
        for i in frontier:
            op = self.pdag.nodes[i].rot
            if op.pauli.is_identity():
                continue
            # Patches whose relocation can affect this operation's bus.
            hot: Set[int] = set(op.pauli.support)
            cells = [self.board.qubit_cell[q] for q in op.pauli.support]
            if self.board.ancilla_cell is not None:
                cells.append(self.board.ancilla_cell)
            for cell in cells:
                for nb in _neighbors(cell).values():
                    if nb in self.board.patches:
                        q = self.board.patches[nb].qubit
                        if q >= 0:
                            hot.add(q)
            for qubit in sorted(q for q in hot if q in self.board.qubit_cell):
                old_cell = self.board.qubit_cell[qubit]
                z_axis = self.board.patches[old_cell].z_axis
                for target in sorted(self.board.all_edge_routing_cells(old_cell)):
                    if checks >= self.MOVE_CANDIDATES:
                        return False
                    checks += 1
                    self.board.move_patch(qubit, target, z_axis)
                    ok = (
                        self.board.connectivity() == 1
                        and _executable(self.board, op)
                        and self._route(op, none) is not None
                    )
                    if ok:
                        self.schedule.layers.append(
                            Layer("move", COST_MOVE, 0, 0, 0, self.total_patches)
                        )
                        return True
                    self.board.move_patch(qubit, old_cell, z_axis)
        return False

    def _force_layer(self) -> bool:
        frontier = self._frontier()
        if not frontier:
            return False
        i = max(frontier, key=lambda j: self.pdag.nodes[j].rot.pauli.weight)
        op = self.pdag.nodes[i].rot
        if op.pauli.is_identity():
            self._remove(i)
            return True
        # The operation deadlocked: its bus does not exist on the current
        # board, so the patch moves that would make it routable are priced
        # (one move layer) before the measurement itself. The moves are
        # priced, not simulated -- the board is left unchanged, which keeps
        # this a lower bound on the reorganisation the paper's patch
        # operations would perform.
        moves = _forced_move_cost(self.board, op)
        self.schedule.layers.append(
            Layer("move", moves * COST_MOVE, 0, 0, 0, self.total_patches)
        )
        anc = self.board.ancilla_cell
        path = 0
        if anc is not None:
            for q in op.pauli.support:
                cell = self.board.qubit_cell[q]
                path += abs(cell[0] - anc[0]) + abs(cell[1] - anc[1])
        active = len(op.pauli.support)
        self.schedule.layers.append(
            Layer("measure", COST_MEASURE, op.pauli.weight, path, 0,
                  max(0, self.total_patches - active))
        )
        self._remove(i)
        return True


def schedule(board: Board, stream: List[Rotation], loose: bool = True) -> Schedule:
    """Schedule ``stream`` on ``board`` and return the cost breakdown."""
    return _Scheduler(board, stream, loose).run()
