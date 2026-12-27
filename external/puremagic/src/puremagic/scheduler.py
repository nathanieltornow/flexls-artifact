"""Routing and per-cycle packing for the Lattice Surgery Scheduling Problem.

A Pauli product is executed by a tree on the patch grid whose leaves are the data
patches of the product's support together with one ready magic patch (every
emitted product is a pi/8 rotation and therefore consumes a magic state).  The
Steiner-tree problem is NP-hard, so multi-operator products use the shortest-path
heuristic (Kou, Markowsky & Berman, Acta Informatica 1981), which yields a tree
within ``2 - 2/|R|`` of optimal for ``|R|`` terminals.  Single-operator products
(weight one, the common case for lightweight PBC) use A* to the nearest ready
magic patch.

When several products are ready in a cycle the scheduler packs them greedily,
smallest estimated tree first, on the patches still free, marking patches as used
as it goes.  The PureMagic and bus layouts share this code: the only difference
is which patches are available for routing and which can deliver magic states,
both supplied by the caller as cell sets.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .layout import Cell, Layout


@dataclass
class RouteRequest:
    """An operation to be routed in the current cycle.

    ``needs_magic`` is true for Pauli products (pi/8 rotations), which must
    connect a ready magic patch; false for flushed Clifford operations, which
    only connect their own data patches.  ``hold_cycles`` is the number of
    logical cycles the occupied patches are reserved (1 for a Pauli product, 2
    for a two-qubit Clifford, 3 for a single-qubit Clifford).
    """

    op_id: int
    data_cells: tuple[Cell, ...]  # data patches the operation must connect
    single: bool                  # weight-one product (single data cell)
    needs_magic: bool = True
    hold_cycles: int = 1


@dataclass
class RouteResult:
    op_id: int
    cells: frozenset[Cell]  # routing cells occupied by the tree (excludes data)
    magic: Cell | None      # magic cell consumed (None for Clifford operations)
    hold_cycles: int = 1


def _manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _access_cells(layout: Layout, data_cell: Cell, free: set[Cell]) -> list[Cell]:
    return [c for c in layout.access[data_cell] if c in free]


def a_star_to_magic(
    layout: Layout,
    starts: list[Cell],
    free: set[Cell],
    ready_magic: set[Cell],
) -> tuple[frozenset[Cell], Cell] | None:
    """Shortest path from any start cell to any ready magic cell through free cells.

    Uses A* with the Manhattan-distance heuristic to the nearest ready magic
    patch.  Returns the set of routing cells on the path and the magic cell, or
    ``None`` if no ready magic patch is reachable.
    """
    if not starts or not ready_magic:
        return None
    magic_list = list(ready_magic)

    def h(cell: Cell) -> int:
        return min(_manhattan(cell, m) for m in magic_list)

    # Multi-source A*.
    dist: dict[Cell, int] = {}
    prev: dict[Cell, Cell | None] = {}
    pq: list[tuple[int, int, Cell]] = []
    for s in starts:
        if s in free:
            dist[s] = 0
            prev[s] = None
            heapq.heappush(pq, (h(s), 0, s))
    while pq:
        _, g, cell = heapq.heappop(pq)
        if g > dist.get(cell, 1 << 30):
            continue
        if cell in ready_magic:
            path = []
            cur: Cell | None = cell
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            return frozenset(path), cell
        for nb in layout.routing_neighbors(cell):
            if nb not in free:
                continue
            ng = g + 1
            if ng < dist.get(nb, 1 << 30):
                dist[nb] = ng
                prev[nb] = cell
                heapq.heappush(pq, (ng + h(nb), ng, nb))
    return None


def _dijkstra_from(
    layout: Layout, sources: set[Cell], free: set[Cell], targets: set[Cell]
) -> tuple[Cell, list[Cell]] | None:
    """Shortest path from any source to any target through free cells."""
    dist: dict[Cell, int] = {}
    prev: dict[Cell, Cell | None] = {}
    pq: list[tuple[int, Cell]] = []
    for s in sources:
        dist[s] = 0
        prev[s] = None
        heapq.heappush(pq, (0, s))
    while pq:
        d, cell = heapq.heappop(pq)
        if d > dist.get(cell, 1 << 30):
            continue
        if cell in targets:
            path = []
            cur: Cell | None = cell
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            return cell, path
        for nb in layout.routing_neighbors(cell):
            if nb not in free:
                continue
            nd = d + 1
            if nd < dist.get(nb, 1 << 30):
                dist[nb] = nd
                prev[nb] = cell
                heapq.heappush(pq, (nd, nb))
    return None


def steiner_tree(
    layout: Layout,
    data_cells: tuple[Cell, ...],
    free: set[Cell],
    ready_magic: set[Cell],
) -> tuple[frozenset[Cell], Cell] | None:
    """Connect every data patch and one ready magic patch with a routing tree.

    Shortest-path heuristic: seed the tree at one terminal, then repeatedly add
    the shortest path from the current tree to the nearest unconnected terminal
    (an access cell of an unconnected data patch, or a ready magic patch).
    """
    if not ready_magic:
        return None
    # Map each data patch to its currently-free access cells.
    access = {dc: set(_access_cells(layout, dc, free)) for dc in data_cells}
    if any(not cells for cells in access.values()):
        return None  # some data patch has no free connection point

    unconnected = set(data_cells)
    magic_needed = True
    tree: set[Cell] = set()

    # Seed with one access cell of the first data patch.
    seed_dc = data_cells[0]
    seed = next(iter(access[seed_dc]))
    tree.add(seed)
    unconnected.discard(seed_dc)
    magic_cell: Cell | None = None

    while unconnected or magic_needed:
        targets: set[Cell] = set()
        target_owner: dict[Cell, Cell] = {}
        for dc in unconnected:
            for c in access[dc]:
                if c not in tree:
                    targets.add(c)
                    target_owner[c] = dc
        if magic_needed:
            for m in ready_magic:
                if m in free:
                    targets.add(m)
        if not targets:
            return None
        found = _dijkstra_from(layout, set(tree), free, targets)
        if found is None:
            return None
        reached, path = found
        tree.update(path)
        if magic_needed and reached in ready_magic and reached not in target_owner:
            magic_cell = reached
            magic_needed = False
        elif reached in target_owner:
            unconnected.discard(target_owner[reached])
        else:  # a cell that is both magic and an access cell
            if reached in ready_magic and magic_needed:
                magic_cell = reached
                magic_needed = False
            if reached in target_owner:
                unconnected.discard(target_owner[reached])

    assert magic_cell is not None
    return frozenset(tree), magic_cell


def estimate_cost(
    layout: Layout, data_cells: tuple[Cell, ...], ready_magic: set[Cell]
) -> int:
    """Cheap tree-size estimate for packing order (smaller scheduled first)."""
    rows = [c[0] for c in data_cells]
    cols = [c[1] for c in data_cells]
    spread = (max(rows) - min(rows)) + (max(cols) - min(cols))
    cr = sum(rows) / len(rows)
    cc = sum(cols) / len(cols)
    if ready_magic:
        nearest = min(abs(cr - m[0]) + abs(cc - m[1]) for m in ready_magic)
    else:
        nearest = 1 << 20
    return int(spread + nearest)


def connect_data_cells(
    layout: Layout, data_cells: tuple[Cell, ...], free: set[Cell]
) -> frozenset[Cell] | None:
    """Connect a Clifford operation's data patches (and one ancilla) without magic.

    A single-qubit Clifford grabs one free adjacent ancilla; a multi-qubit
    Clifford connects the access cells of its data patches via shortest paths.
    """
    if len(data_cells) == 1:
        cells = _access_cells(layout, data_cells[0], free)
        if not cells:
            return None
        return frozenset({cells[0]})
    access = {dc: set(_access_cells(layout, dc, free)) for dc in data_cells}
    if any(not cells for cells in access.values()):
        return None
    unconnected = set(data_cells[1:])
    tree: set[Cell] = {next(iter(access[data_cells[0]]))}
    while unconnected:
        targets = {c for dc in unconnected for c in access[dc] if c not in tree}
        if not targets:
            return None
        found = _dijkstra_from(layout, set(tree), free, targets)
        if found is None:
            return None
        reached, path = found
        tree.update(path)
        for dc in list(unconnected):
            if reached in access[dc]:
                unconnected.discard(dc)
    return frozenset(tree)


def route_one(
    layout: Layout,
    req: RouteRequest,
    free: set[Cell],
    ready_magic: set[Cell],
) -> tuple[frozenset[Cell], Cell | None] | None:
    """Route a single operation, dispatching by type."""
    if not req.needs_magic:
        cells = connect_data_cells(layout, req.data_cells, free)
        if cells is None:
            return None
        return cells, None
    if req.single or len(req.data_cells) == 1:
        starts = _access_cells(layout, req.data_cells[0], free)
        return a_star_to_magic(layout, starts, free, ready_magic)
    return steiner_tree(layout, req.data_cells, free, ready_magic)


def pack_cycle(
    layout: Layout,
    requests: list[RouteRequest],
    free: set[Cell],
    ready_magic: set[Cell],
) -> list[RouteResult]:
    """Greedily schedule ready products smallest-tree-first on the free patches.

    ``free`` and ``ready_magic`` are consumed as products are placed; the caller
    sees the remaining sets via the returned occupied cells.
    """
    order = sorted(
        requests,
        key=lambda r: estimate_cost(layout, r.data_cells, ready_magic),
    )
    results: list[RouteResult] = []
    free = set(free)
    ready_magic = set(ready_magic)
    for req in order:
        routed = route_one(layout, req, free, ready_magic)
        if routed is None:
            continue
        cells, magic = routed
        results.append(RouteResult(req.op_id, cells, magic, req.hold_cycles))
        free -= cells
        ready_magic -= cells
        if magic is not None:
            ready_magic.discard(magic)
    return results


# ---------------------------------------------------------------------------
# Dependency tracking: a product is ready when it is at the head of every data
# patch it touches.
# ---------------------------------------------------------------------------

class DependencyTracker:
    """Front-of-line readiness over a sequence of operations sharing data patches.

    Each operation occupies a set of data cells.  Operations on a given data cell
    must execute in sequence order; an operation is ready once it is first in line
    on every data cell it touches.  Independent operations (disjoint data cells)
    become ready together and may run in parallel.
    """

    def __init__(self, op_cells: list[tuple[Cell, ...]]):
        self.op_cells = op_cells
        self.queues: dict[Cell, list[int]] = {}
        for op_id, cells in enumerate(op_cells):
            for cell in cells:
                self.queues.setdefault(cell, []).append(op_id)
        self.head: dict[Cell, int] = {cell: 0 for cell in self.queues}
        self.done = [False] * len(op_cells)
        self._ready: set[int] = set()
        self._refresh()

    def _is_ready(self, op_id: int) -> bool:
        if self.done[op_id]:
            return False
        for cell in self.op_cells[op_id]:
            q = self.queues[cell]
            if q[self.head[cell]] != op_id:
                return False
        return True

    def _refresh(self) -> None:
        candidates: set[int] = set()
        for cell, h in self.head.items():
            q = self.queues[cell]
            if h < len(q):
                candidates.add(q[h])
        self._ready = {op for op in candidates if self._is_ready(op)}

    def ready(self) -> set[int]:
        return set(self._ready)

    def complete(self, op_id: int) -> None:
        if self.done[op_id]:
            return
        self.done[op_id] = True
        for cell in self.op_cells[op_id]:
            q = self.queues[cell]
            while self.head[cell] < len(q) and self.done[q[self.head[cell]]]:
                self.head[cell] += 1
        self._refresh()

    @property
    def all_done(self) -> bool:
        return all(self.done)
