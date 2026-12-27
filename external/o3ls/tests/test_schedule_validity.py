"""Independent replay validation of compiled schedules.

The scheduler emits only aggregate :class:`~o3ls.cost.Layer` records, so the
decisions behind them (which PDAG nodes ran in which layer, on which routing
tiles, after which patch rotations) are captured here with a tracing subclass
of the scheduler that records every committed layer as an event.  Validation
never reuses the scheduler's decision helpers: dependencies are re-derived
from the raw instruction stream, boundary geometry from an independently
tracked board model, and layer costs from the Fig. 3 constants written out
literally.

Checked invariants, per compiled circuit and compiler configuration:

* every stream instruction executes exactly once, never before all of its
  dependency predecessors (last-toucher-per-qubit rule) completed in a
  strictly earlier layer;
* buses in one measurement layer are mutually disjoint, consist of empty
  routing tiles only, touch a correct-boundary-type tile of every support
  patch (given the orientation history replayed from the initial mapping) and
  the ancilla port for pi/4 and pi/8 rotations, and contain one connected
  component touching all of those terminals;
* rotation layers only flip orientations in place, move layers move exactly
  one patch one step onto a routing tile;
* every Layer's time/measure/path/rotation/idle counters match the replayed
  event, and the aggregate ``time_steps`` equals the replay total and is at
  least the dependency critical path and the T-count/parallelism floor.

Deadlock-forced layers price a lower-bound estimate without touching the
board, so their geometry has nothing to validate; the replay checks their
dependency order and cost accounting and counts them in the returned stats.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import pytest

from o3ls.compiler import _resolve_layout
from o3ls.benchmarks import families, get
from o3ls.layout import ANCILLA, Board
from o3ls.mapping import apply_mapping, edge_aware_mapping, trivial_mapping
from o3ls.pauli import MEASURE, PI_4, PI_8, Rotation
from o3ls.pbc import to_pbc
from o3ls.pdag import PDAG
from o3ls.scheduling import _Scheduler
from o3ls.ysynth import synthesize

Cell = Tuple[int, int]

# Compiler configurations exercised by o3ls.compiler's named entry points.
CONFIGS = {
    "O3LS": dict(layout="search", y_cancel=True, loose=True, edge_map=True),
    "SPC": dict(layout="compact", y_cancel=False, loose=False, edge_map=False),
    "LAPBC": dict(layout="sparse", y_cancel=False, loose=True, edge_map=False),
    "SPARO": dict(layout="sparo", y_cancel=False, loose=True, edge_map=False),
}

BENCH = ["adder_n4", "ising_n26", "qft_n4", "knn_n25", "swap_test_n25", "wstate_n27"]


# -- tracing scheduler --------------------------------------------------------


class TracingScheduler(_Scheduler):
    """Records each committed layer as an event; decisions are unchanged.

    Event kinds: ``measure`` (executed node ids plus each routed bus),
    ``rotate``/``move`` (board snapshots before and after), ``force`` (the two
    priced layers of a deadlocked operation) and ``free`` (zero-cost removal
    of identity instructions).
    """

    def __init__(self, board: Board, stream: List[Rotation], loose: bool):
        super().__init__(board, stream, loose)
        self.events: List[dict] = []
        self._ctx: Optional[dict] = None

    def _snap(self) -> Dict[Cell, Tuple[int, str]]:
        return {cell: (p.qubit, p.z_axis) for cell, p in self.board.patches.items()}

    def _remove(self, i: int) -> None:
        if self._ctx is not None:
            self._ctx["removed"].append(i)
        else:
            self.events.append({"kind": "free", "removed": [i]})
        super()._remove(i)

    def _route(self, op, used):
        res = super()._route(op, used)
        if self._ctx is not None and self._ctx["kind"] == "measure" and res is not None:
            self._ctx["routes"].append((op, res[0], res[1]))
        return res

    def _try_measure_layer(self) -> bool:
        before = self._snap()
        self._ctx = {"kind": "measure", "removed": [], "routes": []}
        ok = super()._try_measure_layer()
        ctx, self._ctx = self._ctx, None
        if ok:
            ctx["board_before"] = before
            ctx["board_after"] = self._snap()
            ctx["layer"] = self.schedule.layers[-1]
            self.events.append(ctx)
        elif ctx["removed"]:  # identity instructions removed without a layer
            self.events.append({"kind": "free", "removed": ctx["removed"]})
        return ok

    def _rotation_layer(self) -> bool:
        before = self._snap()
        ok = super()._rotation_layer()
        if ok:
            self.events.append(
                {
                    "kind": "rotate",
                    "board_before": before,
                    "board_after": self._snap(),
                    "layer": self.schedule.layers[-1],
                }
            )
        return ok

    def _move_layer(self) -> bool:
        before = self._snap()
        ok = super()._move_layer()
        if ok:
            self.events.append(
                {
                    "kind": "move",
                    "board_before": before,
                    "board_after": self._snap(),
                    "layer": self.schedule.layers[-1],
                }
            )
        return ok

    def _force_layer(self) -> bool:
        before = self._snap()
        n0 = len(self.schedule.layers)
        self._ctx = {"kind": "force", "removed": [], "routes": []}
        ok = super()._force_layer()
        ctx, self._ctx = self._ctx, None
        if not ok:
            return ok
        new_layers = self.schedule.layers[n0:]
        if not new_layers:  # identity instruction removed for free
            self.events.append({"kind": "free", "removed": ctx["removed"]})
        else:
            ctx["board_before"] = before
            ctx["board_after"] = self._snap()
            ctx["layers"] = new_layers
            self.events.append(ctx)
        return ok


# -- independent geometry and dependency primitives ---------------------------

_OFFS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def _boundary_sides(z_axis: str, btype: str) -> Tuple[str, str]:
    """Sides carrying ``btype`` boundaries: NS-oriented patches expose Z on
    north/south and X on east/west; EW-oriented the reverse."""
    if btype == "Z":
        return ("N", "S") if z_axis == "NS" else ("E", "W")
    if btype == "X":
        return ("E", "W") if z_axis == "NS" else ("N", "S")
    raise ValueError(btype)


def _needed_types(rot: Rotation, q: int) -> Tuple[str, ...]:
    xb, zb = rot.pauli.x[q], rot.pauli.z[q]
    if xb and zb:
        return ("X", "Z")  # Y needs both boundaries
    return ("X",) if xb else ("Z",)


class BoardModel:
    """Board state tracked from the initial mapping plus replayed events."""

    def __init__(self, board: Board):
        self.rows, self.cols = board.rows, board.cols
        self.occ: Dict[Cell, Tuple[int, str]] = {
            cell: (p.qubit, p.z_axis) for cell, p in board.patches.items()
        }
        self.pos: Dict[int, Cell] = dict(board.qubit_cell)
        self.anc: Optional[Cell] = board.ancilla_cell
        self.n_data = len(self.pos)

    def is_routing(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols and cell not in self.occ

    def boundary_cells(self, cell: Cell, btype: str) -> Set[Cell]:
        z_axis = self.occ[cell][1]
        r, c = cell
        out = set()
        for s in _boundary_sides(z_axis, btype):
            dr, dc = _OFFS[s]
            nb = (r + dr, c + dc)
            if self.is_routing(nb):
                out.add(nb)
        return out

    def all_boundary_cells(self, cell: Cell) -> Set[Cell]:
        return self.boundary_cells(cell, "X") | self.boundary_cells(cell, "Z")


def derived_preds(stream: List[Rotation]) -> List[Set[int]]:
    """Dependency predecessors, re-derived by the last-toucher-per-qubit rule."""
    last: Dict[int, int] = {}
    preds: List[Set[int]] = [set() for _ in stream]
    for i, rot in enumerate(stream):
        for q in rot.pauli.support:
            if q in last:
                preds[i].add(last[q])
            last[q] = i
    return preds


def critical_path(stream: List[Rotation], preds: List[Set[int]]) -> int:
    """Longest dependency chain, weighting each non-identity instruction 1."""
    dist = [0] * len(stream)
    for i in range(len(stream)):  # stream order is a topological order
        w = 0 if stream[i].pauli.is_identity() else 1
        dist[i] = w + max((dist[p] for p in preds[i]), default=0)
    return max(dist, default=0)


def _components(cells: Set[Cell]) -> List[Set[Cell]]:
    out: List[Set[Cell]] = []
    seen: Set[Cell] = set()
    for start in cells:
        if start in seen:
            continue
        comp = {start}
        seen.add(start)
        stack = [start]
        while stack:
            r, c = stack.pop()
            for dr, dc in _OFFS.values():
                nb = (r + dr, c + dc)
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    comp.add(nb)
                    stack.append(nb)
        out.append(comp)
    return out


# -- the validator ------------------------------------------------------------


def compile_traced(circuit, *, layout, y_cancel, loose, edge_map, alpha_e=0.2, d=9):
    """Run the compile_circuit pipeline with a tracing scheduler."""
    stream = synthesize(to_pbc(circuit), cancel=y_cancel)
    board = _resolve_layout(layout, circuit.n, alpha_e, stream, d)
    pdag = PDAG(stream)
    mapping = (edge_aware_mapping if edge_map else trivial_mapping)(board, pdag)
    board = apply_mapping(board, mapping)
    sched = TracingScheduler(board, stream, loose)
    sched.run()
    return stream, board, sched


def validate(stream: List[Rotation], board: Board, sched: TracingScheduler, tag: str) -> dict:
    """Replay ``sched.events`` against independent models; raise on violation."""
    loose = sched.loose
    schedule = sched.schedule
    model = BoardModel(board)
    n_data = model.n_data
    preds = derived_preds(stream)

    # The PDAG must agree with the documented dependency rule.
    for nd in sched.pdag.nodes:
        assert nd.preds == preds[nd.idx], (
            f"{tag}: PDAG preds of node {nd.idx} = {sorted(nd.preds)} differ from "
            f"last-toucher rule {sorted(preds[nd.idx])}"
        )

    executed_at: Dict[int, int] = {}  # node -> event index
    replay_layers: List[object] = []
    replayed_time = 0
    stats = {
        "measure_layers": 0,
        "rotate_layers": 0,
        "move_layers": 0,
        "forced": 0,
        "max_batch": 0,
        "split_buses": 0,
    }

    def check_deps(nodes: List[int], t: int) -> None:
        batch = set(nodes)
        for i in nodes:
            assert i not in executed_at, f"{tag}: node {i} executed twice (event {t})"
            for p in preds[i]:
                assert p not in batch, (
                    f"{tag}: event {t}: nodes {p} -> {i} are dependent but scheduled "
                    "in the same layer"
                )
                assert p in executed_at and executed_at[p] < t, (
                    f"{tag}: event {t}: node {i} ran before predecessor {p} completed"
                )
        for i in nodes:
            executed_at[i] = t

    for t, ev in enumerate(sched.events):
        kind = ev["kind"]

        if kind == "free":
            for i in ev["removed"]:
                assert stream[i].pauli.is_identity(), (
                    f"{tag}: event {t}: non-identity node {i} removed without a layer"
                )
            check_deps(ev["removed"], t)
            continue

        assert ev["board_before"] == model.occ, (
            f"{tag}: event {t} ({kind}): tracked board diverged from scheduler board"
        )

        if kind == "measure":
            layer = ev["layer"]
            replay_layers.append(layer)
            stats["measure_layers"] += 1
            assert ev["board_after"] == ev["board_before"], (
                f"{tag}: event {t}: measurement layer mutated the board"
            )
            batch = [i for i in ev["removed"] if not stream[i].pauli.is_identity()]
            check_deps(ev["removed"], t)
            routes = ev["routes"]
            assert len(routes) == len(batch), f"{tag}: event {t}: route/batch mismatch"
            stats["max_batch"] = max(stats["max_batch"], len(batch))

            used: Set[Cell] = set()
            active: Set[Cell] = set()
            total_path = 0
            total_weight = 0
            for i, (op, bus, occupied) in zip(batch, routes):
                assert sched.pdag.nodes[i].rot is op, (
                    f"{tag}: event {t}: batch order does not match route order"
                )
                support = op.pauli.support
                supp_cells = {model.pos[q] for q in support}
                bus_set = set(bus)
                assert occupied == bus_set | supp_cells, (
                    f"{tag}: event {t}, node {i}: occupied set is not bus + support"
                )
                # b) buses live on empty routing tiles and never overlap
                for cell in bus_set:
                    assert model.is_routing(cell), (
                        f"{tag}: event {t}, node {i}: bus tile {cell} is not a "
                        "routing tile (occupied by a patch or out of bounds)"
                    )
                assert not (occupied & used), (
                    f"{tag}: event {t}, node {i}: bus/patches overlap a concurrent "
                    f"operation on tiles {sorted(occupied & used)}"
                )
                used |= occupied
                # c) the bus touches a correct-type boundary of every patch
                groups: List[Set[Cell]] = []
                for q in support:
                    for bt in _needed_types(op, q):
                        cells = model.boundary_cells(model.pos[q], bt)
                        touched = bus_set & cells
                        assert touched, (
                            f"{tag}: event {t}, node {i}: qubit {q} needs a {bt} "
                            f"boundary at {model.pos[q]} (orientation "
                            f"{model.occ[model.pos[q]][1]}) but the bus touches none"
                        )
                        groups.append(touched)
                if op.angle in (PI_8, PI_4):
                    assert model.anc is not None, f"{tag}: event {t}: no ancilla"
                    port = bus_set & model.all_boundary_cells(model.anc)
                    assert port, (
                        f"{tag}: event {t}, node {i}: {op.angle} rotation bus does "
                        "not reach the ancilla port"
                    )
                    groups.append(port)
                # a single connected sub-bus must reach every terminal group
                comps = _components(bus_set)
                assert any(all(g & comp for g in groups) for comp in comps), (
                    f"{tag}: event {t}, node {i}: no connected subset of the bus "
                    f"touches all {len(groups)} terminal groups (bus splits into "
                    f"{len(comps)} components)"
                )
                if len(comps) > 1:
                    stats["split_buses"] += 1
                active |= supp_cells
                total_path += len(bus)
                total_weight += len(support)

            # e) layer counters
            assert layer.kind == "measure" and layer.time_cost == 1, (
                f"{tag}: event {t}: measure layer cost {layer.time_cost} != 1"
            )
            assert layer.n_measured_patches == total_weight, (
                f"{tag}: event {t}: n_measured_patches {layer.n_measured_patches} "
                f"!= replayed {total_weight}"
            )
            assert layer.path_len == total_path, (
                f"{tag}: event {t}: path_len {layer.path_len} != replayed {total_path}"
            )
            assert layer.n_rotating_patches == 0
            assert layer.n_idle_patches == max(0, n_data - len(active)), (
                f"{tag}: event {t}: idle {layer.n_idle_patches} != "
                f"{n_data - len(active)}"
            )
            replayed_time += 1

        elif kind == "rotate":
            layer = ev["layer"]
            replay_layers.append(layer)
            stats["rotate_layers"] += 1
            before, after = ev["board_before"], ev["board_after"]
            assert set(before) == set(after), (
                f"{tag}: event {t}: rotation layer moved patches"
            )
            changed = [c for c in before if before[c] != after[c]]
            assert changed, f"{tag}: event {t}: empty rotation layer"
            for cell in changed:
                (q0, z0), (q1, z1) = before[cell], after[cell]
                assert q0 == q1 and z0 != z1, (
                    f"{tag}: event {t}: rotation layer changed patch identity at {cell}"
                )
                assert q0 != ANCILLA, f"{tag}: event {t}: ancilla rotated"
                model.occ[cell] = (q1, z1)
            mult = 1 if loose else 2
            assert layer.kind == "rotate" and layer.time_cost == 3 * mult, (
                f"{tag}: event {t}: rotate layer cost {layer.time_cost} != {3 * mult}"
            )
            assert layer.n_rotating_patches == mult * len(changed), (
                f"{tag}: event {t}: n_rotating {layer.n_rotating_patches} != "
                f"{mult * len(changed)}"
            )
            assert layer.n_idle_patches == max(0, n_data - len(changed))
            assert layer.n_measured_patches == 0 and layer.path_len == 0
            replayed_time += 3 * mult

        elif kind == "move":
            layer = ev["layer"]
            replay_layers.append(layer)
            stats["move_layers"] += 1
            before, after = ev["board_before"], ev["board_after"]
            gone = [c for c in before if c not in after]
            new = [c for c in after if c not in before]
            assert len(gone) == 1 and len(new) == 1, (
                f"{tag}: event {t}: move layer relocated {len(gone)} patches"
            )
            (q0, z0), (q1, z1) = before[gone[0]], after[new[0]]
            assert q0 == q1 and z0 == z1 and q0 != ANCILLA, (
                f"{tag}: event {t}: move layer changed patch identity/orientation"
            )
            assert abs(gone[0][0] - new[0][0]) + abs(gone[0][1] - new[0][1]) == 1, (
                f"{tag}: event {t}: move {gone[0]} -> {new[0]} is not one step"
            )
            assert model.is_routing(new[0]), (
                f"{tag}: event {t}: move target {new[0]} was not a routing tile"
            )
            unchanged = {c: v for c, v in before.items() if c != gone[0]}
            assert unchanged == {c: v for c, v in after.items() if c != new[0]}, (
                f"{tag}: event {t}: move layer touched more than one patch"
            )
            del model.occ[gone[0]]
            model.occ[new[0]] = (q1, z1)
            model.pos[q1] = new[0]
            assert layer.kind == "move" and layer.time_cost == 1
            assert layer.n_idle_patches == n_data
            assert layer.n_measured_patches == 0 and layer.path_len == 0
            assert layer.n_rotating_patches == 0
            replayed_time += 1

        elif kind == "force":
            stats["forced"] += 1
            stats["max_batch"] = max(stats["max_batch"], 1)
            assert ev["board_after"] == ev["board_before"], (
                f"{tag}: event {t}: forced layer mutated the board"
            )
            check_deps(ev["removed"], t)
            (i,) = ev["removed"]
            op = stream[i]
            move_l, meas_l = ev["layers"]
            replay_layers.extend(ev["layers"])
            assert move_l.kind == "move" and move_l.time_cost >= 1, (
                f"{tag}: event {t}: forced move layer priced {move_l.time_cost} < 1"
            )
            assert move_l.n_idle_patches == n_data
            assert meas_l.kind == "measure" and meas_l.time_cost == 1
            assert meas_l.n_measured_patches == len(op.pauli.support)
            est = 0
            if model.anc is not None:
                for q in op.pauli.support:
                    cell = model.pos[q]
                    est += abs(cell[0] - model.anc[0]) + abs(cell[1] - model.anc[1])
            assert meas_l.path_len == est, (
                f"{tag}: event {t}: forced path estimate {meas_l.path_len} != {est}"
            )
            assert meas_l.n_idle_patches == max(0, n_data - len(op.pauli.support))
            stats["measure_layers"] += 1
            replayed_time += move_l.time_cost + 1

        else:  # pragma: no cover - defensive
            raise AssertionError(f"{tag}: unknown event kind {kind!r}")

    # a) completeness
    assert len(executed_at) == len(stream), (
        f"{tag}: {len(stream) - len(executed_at)} instructions never executed: "
        f"{sorted(set(range(len(stream))) - set(executed_at))[:10]}"
    )

    # every schedule layer is accounted for by exactly one event, in order
    assert len(replay_layers) == len(schedule.layers) and all(
        a is b for a, b in zip(replay_layers, schedule.layers)
    ), f"{tag}: schedule contains layers not produced by any traced event"

    # d) reported time and its floors
    assert schedule.time_steps == replayed_time, (
        f"{tag}: time_steps {schedule.time_steps} != replayed {replayed_time}"
    )
    crit = critical_path(stream, preds)
    assert schedule.time_steps >= crit, (
        f"{tag}: time_steps {schedule.time_steps} below dependency floor {crit}"
    )
    t_count = sum(1 for r in stream if r.angle == PI_8 and not r.pauli.is_identity())
    if t_count and stats["max_batch"]:
        floor = math.ceil(t_count / stats["max_batch"])
        assert schedule.time_steps >= floor, (
            f"{tag}: time_steps {schedule.time_steps} below T-count floor {floor}"
        )

    # e) aggregate counters recomputed from the per-layer records
    assert schedule.n_rotations == sum(l.n_rotating_patches for l in schedule.layers)
    assert schedule.path_length == sum(l.path_len for l in schedule.layers)
    assert schedule.n_measure_layers == stats["measure_layers"]
    return stats


def compile_and_validate(circuit, config_name: str) -> dict:
    stream, board, sched = compile_traced(circuit, **CONFIGS[config_name])
    return validate(stream, board, sched, f"{circuit.name}/{config_name}")


# -- tests --------------------------------------------------------------------


# (circuit, config) pairs whose compiled schedule contains a measurement bus
# that no single connected component can serve. ``Board.shortest_bus`` seeds
# its Steiner tree from every cell of the smallest terminal group and later
# groups may attach to different seeds, so the returned bus can split;
# evaluation/audit_bus_connectivity.py counts these over a whole suite. The
# marker is strict, so a fix in the bus constructor surfaces here as an
# unexpected pass rather than staying hidden.
SPLIT_BUS_CASES = {
    ("adder_n4", "LAPBC"),
    ("qft_n4", "LAPBC"),
    ("swap_test_n25", "LAPBC"),
    ("swap_test_n25", "SPARO"),
    ("wstate_n27", "O3LS"),
}


@pytest.mark.parametrize("config", sorted(CONFIGS))
@pytest.mark.parametrize("name", BENCH)
def test_parametric_benchmarks_validate(name, config, request):
    if (name, config) in SPLIT_BUS_CASES:
        request.applymarker(pytest.mark.xfail(
            strict=True, raises=AssertionError,
            reason="split measurement bus from Board.shortest_bus seeding"))
    compile_and_validate(get(name), config)


@pytest.mark.parametrize("family", families())
def test_every_family_validates_under_o3ls(family):
    compile_and_validate(get(f"{family}_n6"), "O3LS")


@pytest.mark.parametrize("name", ["adder_n4", "ising_n26"])
def test_compilation_is_deterministic(name):
    """The API takes no seed; two fresh compiles must produce identical traces."""

    def fingerprint(sched: TracingScheduler):
        out = []
        for ev in sched.events:
            if ev["kind"] == "free":
                out.append(("free", tuple(ev["removed"])))
            else:
                out.append(
                    (
                        ev["kind"],
                        tuple(ev.get("removed", ())),
                        tuple(tuple(bus) for _, bus, _ in ev.get("routes", ())),
                        tuple(sorted(ev["board_after"].items())),
                    )
                )
        return out

    runs = []
    for _ in range(2):
        stream, board, sched = compile_traced(get(name), **CONFIGS["O3LS"])
        validate(stream, board, sched, f"{name}/O3LS")
        runs.append(fingerprint(sched))
    assert runs[0] == runs[1], f"{name}: identical compiles produced different schedules"


# Real QASMBench circuits (downloaded and cached by o3ls.benchmarks.real,
# lowered to Clifford+T with GridSynth).  Small instances only; validation is
# skipped when the optional 'real' dependencies or the network are unavailable.
REAL_NAMES = [
    "adder_n4",
    "bell_n4",
    "qft_n4",
    "hs_n4",
    "dnn_n8",
    "seca_n11",
    "multiplier_n15",
    "cat_n22",
    "ising_n26",
    "wstate_n27",
]

MAX_REAL_T_COUNT = 5000


@pytest.mark.parametrize("name", REAL_NAMES)
def test_real_circuits_validate(name):
    pytest.importorskip("qiskit")
    pytest.importorskip("pygridsynth")
    from o3ls.benchmarks.real import get_real

    try:
        circuit = get_real(name)
    except OSError as exc:  # download failure (no network, HTTP error)
        pytest.skip(f"could not fetch {name}: {exc}")
    if circuit.t_count > MAX_REAL_T_COUNT:
        pytest.skip(f"{name}: T-count {circuit.t_count} > {MAX_REAL_T_COUNT}")
    compile_and_validate(circuit, "O3LS")
    compile_and_validate(circuit, "SPC")
