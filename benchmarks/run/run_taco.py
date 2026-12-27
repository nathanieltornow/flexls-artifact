"""Compile a bench suite with the TACO baseline and record its schedule geometry.

TACO (Wang et al., arXiv:2412.15434) is a transpiler--architecture co-design:
an FTQC-aware transpiler eliminates most explicit Clifford gates (S folded
into T-dagger + virtual Z, H conjugated away through hardware-native
Rx(pi/4) rotations), and a static compute/memory-block architecture is
tailored to the locality of the result. The transpiler is the released
``nwqec`` package; the architecture is analytic, so this runner records what
the pricing needs and the frontier is priced next to the other static
designs (see ``taco_front`` in the plotting pipeline):

  - the reduced circuit's gate histogram (magic count = T + Rx(pi/4) gates),
  - three per-distance QEC-cycle makespans under the paper's per-gate
    latencies (Pauli 0, CNOT and H 3d+4, S-class 1.5d+3, T-class 2.5d+4;
    measurement d): the architecture-independent critical path (the paper's
    own lower-bound methodology), the as-published block schedule (free
    transfers, S served in memory -- kept because it reproduces TACO's
    published Table-II cycle count), and the routed schedule that prices the
    architecture's data movement (``routed_schedule``, used by the pricing),
  - transpile wall time.

The companion matched CSV (``--matched-out``) schedules the same reduced circuits
with explicit, initially-empty cultivation producers attached to each compute
block. It prices both transfer legs, per-T reaction dependencies, and the
distance-dependent cultivation periods used by RushHour. The legacy CSV stays
unchanged as the published-result calibration.

Legacy per-distance values are vectorized across the distance ladder. Matched
schedules are evaluated separately per distance, producer count, and supported
reaction time because each changes resource availability.

    uv run --group bench python -m benchmarks.run.run_taco \
        --suite benchmarks/suite/paper.toml --out benchmarks/data/taco_legacy.csv \\
        --matched-out benchmarks/data/taco.csv
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import re
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import nwqec

DS = list(range(3, 22, 2))

# Per-gate latency in QEC cycles as affine (a, b) -> a*d + b. Pauli gates and
# barriers are frame updates. The S class covers S/Sdg and sqrt(X)/sqrt(X)dg
# (equal to S up to the H conjugation the architecture makes native); the T
# class covers T/Tdg and the hardware-native Rx(+-pi/4).
COST: dict[str, tuple[float, float]] = {
    "x": (0, 0), "y": (0, 0), "z": (0, 0), "barrier": (0, 0),
    "cx": (3, 4), "h": (3, 4),
    "s": (1.5, 3), "sdg": (1.5, 3), "sx": (1.5, 3), "sxdg": (1.5, 3),
    "t": (2.5, 4), "tdg": (2.5, 4), "rx": (2.5, 4),
    "measure": (1, 0), "reset": (1, 0),
}
MAGIC = {"t", "tdg", "rx"}
REACTION_CYCLES = 10.0

GATE_RE = re.compile(r"^\s*(\w+)(?:\([^)]*\))?\s+(.+?);")
QUBIT_RE = re.compile(r"\[(\d+)\]")


def parse_gates(qasm: str) -> list[tuple[str, list[int]]]:
    """Costed gates of a reduced-circuit QASM, in program order."""
    gates = []
    for line in qasm.splitlines():
        m = GATE_RE.match(line)
        if not m:
            continue
        name, args = m.group(1), m.group(2)
        if name in ("OPENQASM", "include", "qreg", "creg", "gate"):
            continue
        a, b = COST[name]
        if a == 0 and b == 0:
            continue
        gates.append((name, [int(q) for q in QUBIT_RE.findall(args)]))
    return gates


def dependency_layers(gates: list[tuple[str, list[int]]],
                      num_qubits: int) -> np.ndarray:
    """Issue order by dependency layer (program order within a layer),
    mirroring the paper's layer-by-layer first-come-first-served simulator;
    issuing in raw program order instead would head-of-line-block the
    compute sites behind each qubit's serial rotation run."""
    layer_of = np.zeros(num_qubits, dtype=np.int64)
    layers = np.empty(len(gates), dtype=np.int64)
    for i, (_, qs) in enumerate(gates):
        lay = max(layer_of[q] for q in qs)
        layers[i] = lay
        for q in qs:
            layer_of[q] = lay + 1
    return np.argsort(layers, kind="stable")


def constrained_schedule(qasm: str, num_qubits: int, k: int) -> np.ndarray:
    """As-published list schedule of the reduced circuit onto the TACO
    architecture, per code distance: the three-row memory block serializes
    CNOTs through the shared ancilla row (a CNOT between columns i and j
    occupies the segment [i, j]; H occupies the operand's adjacent ancilla
    tile), and T-class gates occupy one of k compute sites for the full
    gadget latency. S-class gates are served in memory at no basis cost and
    memory-compute transfers are free -- the only reading that reproduces
    TACO's published Table-II cycle count (within a few percent on the
    artifact's own 20-qubit QFT at d=19, four blocks). Kept as the
    validation column; the pricing uses ``routed_schedule`` and its
    measured occupancy.
    """
    gates = parse_gates(qasm)
    order = dependency_layers(gates, num_qubits)

    d = np.array(DS, dtype=float)
    nd = len(DS)
    half = (num_qubits + 1) // 2
    ready = np.zeros((num_qubits, nd))
    col_free = np.zeros((half, nd))
    site_free = np.zeros((k, nd))
    lanes = np.arange(nd)
    for i in order:
        name, qs = gates[i]
        a, b = COST[name]
        dur = a * d + b
        cols = [q if q < half else q - half for q in qs]
        if name in MAGIC:
            start = np.maximum(ready[qs[0]], site_free.min(axis=0))
            finish = start + dur
            site_free[site_free.argmin(axis=0), lanes] = finish
            ready[qs[0]] = finish
        elif len(qs) == 2:
            lo, hi = min(cols), max(cols)
            start = np.maximum(np.maximum(ready[qs[0]], ready[qs[1]]),
                               col_free[lo:hi + 1].max(axis=0))
            finish = start + dur
            col_free[lo:hi + 1] = finish
            ready[qs[0]] = finish
            ready[qs[1]] = finish
        else:
            start = np.maximum(ready[qs[0]], col_free[cols[0]])
            finish = start + dur
            col_free[cols[0]] = finish
            ready[qs[0]] = finish
    return np.maximum(ready.max(axis=0),
                      np.maximum(col_free.max(axis=0), site_free.max(axis=0)))


S_CLASS = {"s", "sdg", "sx", "sxdg"}


def cultivation_occupancy() -> dict[int, int]:
    """Scheduling rounds per cultivated state, shared with RushHour."""
    path = Path(__file__).resolve().parents[2] / "src/data/cultivation_table.tsv"
    table = {}
    with path.open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("d\t"):
                continue
            d, _volume, _error, rounds = line.rstrip("\n").split("\t")
            table[int(d)] = int(round(float(rounds)))
    return table


def _earliest_interval(calendars: list[list[tuple[float, float]]],
                       columns: range, earliest: float,
                       duration: float) -> float:
    """Earliest common free interval across selected bus columns."""
    start = earliest
    while True:
        end = start + duration
        blockers = []
        for c in columns:
            calendar = calendars[c]
            i = bisect.bisect_right(calendar, (start, math.inf)) - 1
            if i >= 0 and calendar[i][1] > start:
                blockers.append(calendar[i][1])
                continue
            i += 1
            if i < len(calendar) and calendar[i][0] < end:
                blockers.append(calendar[i][1])
        if not blockers:
            return start
        start = max(blockers)


def _reserve(calendars: list[list[tuple[float, float]]], columns: range,
             start: float, duration: float) -> None:
    for c in columns:
        bisect.insort(calendars[c], (start, start + duration))


def _matched_problem(qasm: str, num_qubits: int):
    gates = parse_gates(qasm)
    order = dependency_layers(gates, num_qubits)
    injections = S_CLASS | MAGIC
    runs: dict[int, list[int]] = {}
    open_run: dict[int, int] = {}
    for i, (name, qs) in enumerate(gates):
        if name in injections:
            q = qs[0]
            first = open_run.get(q)
            if first is None:
                open_run[q] = i
                runs[i] = [i]
            else:
                runs[first].append(i)
        else:
            for q in qs:
                open_run.pop(q, None)

    orient_z = np.ones(num_qubits, dtype=bool)
    rot_c = np.zeros(len(gates), dtype=bool)
    rot_t = np.zeros(len(gates), dtype=bool)
    for i, (name, qs) in enumerate(gates):
        if name == "cx":
            if not orient_z[qs[0]]:
                rot_c[i] = True
                orient_z[qs[0]] = True
            if orient_z[qs[1]]:
                rot_t[i] = True
                orient_z[qs[1]] = False
        elif name == "h":
            orient_z[qs[0]] = ~orient_z[qs[0]]
    return gates, order, runs, rot_c, rot_t


def matched_schedule(qasm: str, num_qubits: int, d: int, k: int,
                     producers_per_block: int, occupancy_rounds: int,
                     *, reaction_cycles: float = REACTION_CYCLES,
                     preloaded: bool = False, pooled: bool = False,
                     problem=None) -> tuple[float, float]:
    """Schedule TACO with explicit cultivation supply and reaction delays.

    Each compute block owns initially-empty, single-state cultivation sites.
    A producer restarts when its state is consumed. Both transfer legs reserve
    the memory bus. The returned occupancy excludes resident data patches and
    cultivation tiles, which the pricing layer accounts for separately.
    """
    if k < 1 or producers_per_block < 0:
        raise ValueError("invalid compute or producer count")
    gates, order, runs, rot_c, rot_t = (
        problem if problem is not None else _matched_problem(qasm, num_qubits))
    has_magic = any(name in MAGIC for name, _ in gates)
    if has_magic and d < 5:
        raise ValueError("cultivation is undefined below distance 5")
    if has_magic and producers_per_block == 0:
        raise ValueError("magic gates require a producer")

    half = (num_qubits + 1) // 2
    ports = np.round(np.linspace(0, half - 1, num=k)).astype(int)
    ready = np.zeros(num_qubits)
    bus: list[list[tuple[float, float]]] = [[] for _ in range(half)]
    site_free = np.zeros(k)
    period = float(d * occupancy_rounds)
    initial_ready = 0.0 if preloaded else period
    producer_ready = [[initial_ready] * producers_per_block for _ in range(k)]
    pooled_ready = [initial_ready] * (k * producers_per_block)
    consumed = np.zeros(len(gates), dtype=bool)
    busy = 0.0

    for i in order:
        if consumed[i]:
            continue
        name, qs = gates[i]
        q0 = qs[0]
        c0 = q0 if q0 < half else q0 - half
        if name in S_CLASS | MAGIC:
            candidates = []
            for site in range(k):
                lo, hi = sorted((c0, int(ports[site])))
                columns = range(lo, hi + 1)
                supply = (pooled_ready if pooled else producer_ready[site]).copy()
                first_magic = next(
                    (j for j in runs[i] if gates[j][0] in MAGIC), None)
                pre_magic = sum(
                    COST[gates[j][0]][0] * d + COST[gates[j][0]][1]
                    for j in runs[i]
                    if first_magic is not None and j < first_magic)
                supply_start = (
                    min(supply) - d - pre_magic if first_magic is not None
                    else 0.0)
                entry = _earliest_interval(
                    bus, columns,
                    max(float(ready[q0]), site_free[site], supply_start), d)
                current = entry + d
                for j in runs[i]:
                    gate, _ = gates[j]
                    a, b = COST[gate]
                    if gate in MAGIC:
                        producer = min(range(len(supply)), key=supply.__getitem__)
                        current = max(current, supply[producer])
                        supply[producer] = current + period
                    current += a * d + b
                    if gate in MAGIC:
                        current += reaction_cycles
                ret = _earliest_interval(bus, columns, current, d)
                candidates.append((ret + d, entry, ret, lo, hi, site, supply))
            finish, entry, ret, lo, hi, site, supply = min(candidates)
            columns = range(lo, hi + 1)
            _reserve(bus, columns, entry, d)
            _reserve(bus, columns, ret, d)
            site_free[site] = finish
            if pooled:
                pooled_ready = supply
            else:
                producer_ready[site] = supply
            ready[q0] = finish
            for j in runs[i]:
                consumed[j] = True
            busy += 2.0 * len(columns) * d + 3.0 * (ret - (entry + d))
        elif len(qs) == 2:
            c1 = qs[1] if qs[1] < half else qs[1] - half
            for rotate, q, c in ((rot_c[i], qs[0], c0),
                                 (rot_t[i], qs[1], c1)):
                if rotate:
                    start = _earliest_interval(
                        bus, range(c, c + 1), float(ready[q]), 3.0 * d)
                    _reserve(bus, range(c, c + 1), start, 3.0 * d)
                    ready[q] = start + 3.0 * d
                    busy += 3.0 * d
            a, b = COST[name]
            lo, hi = sorted((c0, c1))
            columns = range(lo, hi + 1)
            duration = a * d + b
            start = _earliest_interval(
                bus, columns, max(float(ready[qs[0]]), float(ready[qs[1]])),
                duration)
            _reserve(bus, columns, start, duration)
            finish = start + duration
            ready[qs[0]] = finish
            ready[qs[1]] = finish
            busy += len(columns) * duration
        else:
            a, b = COST[name]
            duration = a * d + b
            columns = range(c0, c0 + 1)
            start = _earliest_interval(bus, columns, float(ready[q0]), duration)
            _reserve(bus, columns, start, duration)
            ready[q0] = start + duration
            busy += duration

    bus_end = max((end for calendar in bus for _, end in calendar), default=0.0)
    return max(float(ready.max()), float(site_free.max()), bus_end), busy


def routed_schedule(qasm: str, num_qubits: int, k: int) -> np.ndarray:
    """List schedule of the reduced circuit onto the TACO architecture with
    its data movement priced, per code distance.

    Geometry (arXiv:2412.15434 Sec. IV-D): the three-row memory block --
    logical qubits on the outer rows, one shared ancilla row (the bus)
    between them, so qubits i and i+ceil(n/2) share bus column i -- with k
    four-tile compute blocks attached at columns spread evenly along the bus
    (the paper distributes its compute/distillation super-blocks around the
    memory perimeter). Compute blocks expose both bases, so Rz(pi/4) and
    Rx(pi/4) are equally native there.

    Semantics, following the paper's own simulator (Sec. V-B: layer-by-layer
    first-come-first-served; state injections -- T-class *and* S-class --
    route to compute blocks):

      - A maximal sequence of consecutive injection gates on one qubit is a
        *run*: the qubit transfers to a compute block once, stays resident
        through the run (the Sec. IV-D locality), and returns at the end.
        Runs contain only single-qubit gates, so they execute contiguously;
        each is placed on the compute site that lets it start earliest and
        occupies that site for its full duration. Each transfer leg is one
        lattice-surgery step (d cycles, a patch expansion through the shared
        ancilla paths); the entry leg occupies the bus segment between the
        qubit's column and the block's attachment column for its step, the
        exit leg is priced in time (its one-step segment re-reservation is
        below the free-at resolution of the bus model).
      - Memory patches expose a single basis toward the bus; a CNOT needs
        the control's Z edge and the target's X edge there, and a mismatched
        operand first pays a patch rotation -- expand, rotate, shrink at one
        lattice-surgery step each (3d), the paper's own Litinski costing --
        on its bus tile. Exposure is tracked exactly per patch: rotations
        and H flip it, injections and transfers preserve it. The CNOT then
        occupies the bus segment between the operand columns for its full
        3d+4 latency.
      - H is served in memory (3d+4) on the qubit's bus tile; measurement
        and reset likewise occupy the tile for their duration.

    Besides the makespan, the schedule's occupied tile-cycles are
    accumulated: each of the n qubit patches is live for the full makespan
    (wherever it resides), and every bus segment, rotation tile, and
    four-tile compute block is charged for exactly the cycles it is in
    service. Idle bus tiles and idle compute blocks hold no logical state
    and are free, matching the exposure convention of the compiled
    systems. Returns (makespan, busy) per code distance, where busy counts
    the tile-cycles beyond the n resident patches.
    """
    gates = parse_gates(qasm)
    order = dependency_layers(gates, num_qubits)
    injections = S_CLASS | MAGIC

    # Runs of consecutive injection gates per qubit, keyed by first member;
    # any memory gate on the qubit closes its run. Per-qubit gate order is
    # what defines a run, and the stable layer sort preserves it, so the
    # first member in program order is also the first issued.
    runs: dict[int, list[int]] = {}
    open_run: dict[int, int] = {}
    for i, (name, qs) in enumerate(gates):
        if name in injections:
            q = qs[0]
            j = open_run.get(q)
            if j is None:
                open_run[q] = i
                runs[i] = [i]
            else:
                runs[j].append(i)
        else:
            for q in qs:
                open_run.pop(q, None)

    # Exposed-basis tracking is timing-independent, so rotation charges are
    # decided in one program-order pass: True = Z edge on the bus (the
    # compact layout's rest state), flipped by H and by each rotation.
    orient_z = np.ones(num_qubits, dtype=bool)
    rot_c = np.zeros(len(gates), dtype=bool)
    rot_t = np.zeros(len(gates), dtype=bool)
    for i, (name, qs) in enumerate(gates):
        if name == "cx":
            if not orient_z[qs[0]]:
                rot_c[i] = True
                orient_z[qs[0]] = True
            if orient_z[qs[1]]:
                rot_t[i] = True
                orient_z[qs[1]] = False
        elif name == "h":
            orient_z[qs[0]] = ~orient_z[qs[0]]

    d = np.array(DS, dtype=float)
    nd = len(DS)
    half = (num_qubits + 1) // 2
    port = np.round(np.linspace(0, half - 1, num=k)).astype(int)
    ready = np.zeros((num_qubits, nd))
    col_free = np.zeros((half, nd))
    site_free = np.zeros((k, nd))
    lanes = np.arange(nd)
    busy = np.zeros(nd)
    consumed = np.zeros(len(gates), dtype=bool)
    for i in order:
        if consumed[i]:
            continue
        name, qs = gates[i]
        q0 = qs[0]
        c0 = q0 if q0 < half else q0 - half
        if name in injections:
            dur = 2.0 * d  # entry and exit transfer legs
            for j in runs[i]:
                a, b = COST[gates[j][0]]
                dur = dur + a * d + b
                consumed[j] = True
            starts = np.empty((k, nd))
            for s in range(k):
                lo, hi = min(c0, port[s]), max(c0, port[s])
                starts[s] = np.maximum(
                    np.maximum(ready[q0], col_free[lo:hi + 1].max(axis=0)),
                    site_free[s])
            choice = starts.argmin(axis=0)
            start = starts[choice, lanes]
            finish = start + dur
            for s in np.unique(choice):
                m = choice == s
                lo, hi = min(c0, port[s]), max(c0, port[s])
                col_free[lo:hi + 1, m] = np.maximum(col_free[lo:hi + 1, m],
                                                    start[m] + d[m])
                site_free[s, m] = finish[m]
                # entry transfer leg over the bus, then the four-tile
                # compute block in service for the run
                busy[m] += (hi - lo + 1) * d[m] + 4.0 * dur[m]
            ready[q0] = finish
        elif len(qs) == 2:
            c1 = qs[1] if qs[1] < half else qs[1] - half
            for rot, q, c in ((rot_c[i], qs[0], c0), (rot_t[i], qs[1], c1)):
                if rot:
                    start = np.maximum(ready[q], col_free[c])
                    col_free[c] = start + 3.0 * d
                    ready[q] = start + 3.0 * d
                    busy += 3.0 * d
            a, b = COST[name]
            lo, hi = min(c0, c1), max(c0, c1)
            start = np.maximum(np.maximum(ready[qs[0]], ready[qs[1]]),
                               col_free[lo:hi + 1].max(axis=0))
            finish = start + a * d + b
            col_free[lo:hi + 1] = finish
            ready[qs[0]] = finish
            ready[qs[1]] = finish
            busy += (hi - lo + 1) * (a * d + b)
        else:
            a, b = COST[name]
            start = np.maximum(ready[q0], col_free[c0])
            finish = start + a * d + b
            col_free[c0] = finish
            ready[q0] = finish
            busy += a * d + b
    makespan = np.maximum(ready.max(axis=0),
                          np.maximum(col_free.max(axis=0),
                                     site_free.max(axis=0)))
    return makespan, busy


def critical_paths(qasm: str, num_qubits: int,
                   cost: dict[str, tuple[float, float]]) -> tuple[np.ndarray, dict[str, int]]:
    """Exact weighted longest path per code distance, plus the gate histogram.

    One pass over the gate list; each qubit carries a vector of ready times,
    one entry per distance in DS.
    """
    d = np.array(DS, dtype=float)
    ready = np.zeros((num_qubits, len(DS)))
    counts: dict[str, int] = {}
    for line in qasm.splitlines():
        m = GATE_RE.match(line)
        if not m:
            continue
        name, args = m.group(1), m.group(2)
        if name in ("OPENQASM", "include", "qreg", "creg", "gate"):
            continue
        if name not in cost:
            raise ValueError(f"unpriced gate in reduced circuit: {name}")
        counts[name] = counts.get(name, 0) + 1
        qs = [int(q) for q in QUBIT_RE.findall(args)]
        a, b = cost[name]
        start = ready[qs[0]] if len(qs) == 1 else np.maximum(ready[qs[0]], ready[qs[1]])
        finish = start + a * d + b
        for q in qs:
            ready[q] = finish
    return ready.max(axis=0), counts


def _compile_spec(task):
    s, root, occupancy = task
    t0 = time.perf_counter()
    circ = nwqec.load_qasm(str(Path(root) / s["path"]))
    reduced = nwqec.to_clifford_reduction(circ)
    qasm = reduced.to_qasm_str()
    wall = time.perf_counter() - t0
    n = reduced.num_qubits()
    crit, counts = critical_paths(qasm, n, COST)
    n_magic = sum(counts.get(g, 0) for g in MAGIC)
    n_s_class = sum(counts.get(g, 0) for g in S_CLASS)
    depth_cost = {g: ((0.0, 1.0) if g in MAGIC else (0.0, 0.0))
                  for g in COST}
    meas_depth, _ = critical_paths(qasm, n, depth_cost)

    legacy_rows = []
    # Compute-block counts stay at the published template's scale
    # (1.5n + 4k with small k); larger multi-block machines are not a
    # configuration the TACO paper describes.
    for k in (1, 2, 4):
        sched = constrained_schedule(qasm, n, k)
        routed, busy = routed_schedule(qasm, n, k)
        assert (sched >= crit - 1e-6).all(), s["name"]
        assert (routed >= crit - 1e-6).all(), s["name"]
        for i, d in enumerate(DS):
            legacy_rows.append({
                "circuit": s["name"], "n": n, "d": d, "k": k,
                "sched_cycles": round(float(sched[i]), 1),
                "routed_cycles": round(float(routed[i]), 1),
                "routed_busy_cycles": round(float(busy[i]), 1),
                "crit_cycles": round(float(crit[i]), 1),
                "n_magic": n_magic, "n_cnot": counts.get("cx", 0),
                "n_h": counts.get("h", 0), "n_s_class": n_s_class,
                "meas_depth": int(meas_depth[0]), "wall_s": round(wall, 3),
            })

    matched_rows = []
    problem = _matched_problem(qasm, n)
    producer_counts = (0,) if n_magic == 0 else None
    for d in DS:
        if d < 5 and n_magic:
            continue
        for k in (1, 2, 4):
            counts_for_d = producer_counts
            if counts_for_d is None:
                period = d * occupancy[d]
                magic_duration = COST["t"][0] * d + COST["t"][1]
                counts_for_d = range(
                    1, math.ceil(period / magic_duration) + 1)
            for producers in counts_for_d:
                profiles = {
                    reaction: matched_schedule(
                        qasm, n, d, k, producers, occupancy[d],
                        reaction_cycles=reaction, problem=problem)
                    for reaction in (1.0, 10.0, 100.0)
                }
                fair, fair_busy = profiles[10.0]
                matched_rows.append({
                    "circuit": s["name"], "n": n, "d": d, "k": k,
                    "producers_per_block": producers,
                    "factory_tiles": k * producers,
                    "fair_cycles": round(fair, 1),
                    "fair_busy_cycles": round(fair_busy, 1),
                    "fair_cycles_tr1": round(profiles[1.0][0], 1),
                    "fair_busy_cycles_tr1": round(profiles[1.0][1], 1),
                    "fair_cycles_tr100": round(profiles[100.0][0], 1),
                    "fair_busy_cycles_tr100": round(profiles[100.0][1], 1),
                    "n_magic": n_magic, "n_cnot": counts.get("cx", 0),
                    "n_h": counts.get("h", 0), "n_s_class": n_s_class,
                    "wall_s": round(wall, 3),
                })
    i9 = DS.index(9)
    status = (f"  {s['name']}: crit(d=9)={crit[i9]:.0f}, "
              f"magic={n_magic}, {wall:.2f}s transpile")
    return legacy_rows, matched_rows, status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--matched-out", default=None,
                    help="supply-aware CSV (default: <out stem>_matched.csv)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="circuits to process concurrently")
    args = ap.parse_args()

    manifest = tomllib.loads(Path(args.suite).read_text())
    root = Path(os.environ.get("CIRCUIT_ROOT", manifest["circuit_root"]))
    specs = manifest["circuit"]
    print(f"taco sweep: {len(specs)} circuits", file=sys.stderr)

    matched_out = (Path(args.matched_out) if args.matched_out else
                   Path(args.out).with_name(Path(args.out).stem + "_matched.csv"))
    fields = ["circuit", "n", "d", "k", "sched_cycles", "routed_cycles",
               "routed_busy_cycles", "crit_cycles", "n_magic", "n_cnot",
               "n_h", "n_s_class", "meas_depth", "wall_s"]
    matched_fields = ["circuit", "n", "d", "k", "producers_per_block",
                      "factory_tiles", "fair_cycles", "fair_busy_cycles",
                      "fair_cycles_tr1", "fair_busy_cycles_tr1",
                      "fair_cycles_tr100", "fair_busy_cycles_tr100",
                      "n_magic", "n_cnot", "n_h", "n_s_class", "wall_s"]
    occupancy = cultivation_occupancy()
    tasks = [(s, str(root), occupancy) for s in specs]
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    executor = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    results = executor.map(_compile_spec, tasks) if executor else map(_compile_spec, tasks)
    with open(args.out, "w", newline="") as fh, \
            matched_out.open("w", newline="") as mfh:
        w = csv.DictWriter(fh, fieldnames=fields)
        mw = csv.DictWriter(mfh, fieldnames=matched_fields)
        w.writeheader()
        mw.writeheader()
        for legacy_rows, matched_rows, status in results:
            w.writerows(legacy_rows)
            mw.writerows(matched_rows)
            fh.flush()
            mfh.flush()
            print(status, file=sys.stderr)
    if executor:
        executor.shutdown()


if __name__ == "__main__":
    main()
