"""Helpers for running TopoLS and inspecting 3D occupancy of its embeddings."""

from __future__ import annotations

import argparse
import json
import math
import pickle  # noqa: S403
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.baselines._artifact import read_pickle, write_pickle

ARTIFACT_SUFFIX = ".topols.pkl"

# A TopoLS box accounts for magic-state *consumption* (each T node is embedded and
# routed to the layout boundary) but assumes magic states are *produced* by external
# factories outside the box (README: "all magic states are treated as T gates";
# layer_mcts.py routes type-5 nodes "out to the boundary"). rushhour instead produces
# magic internally, so its footprint and makespan already carry production cost. To
# compare like with like we re-attach a factory region to the TopoLS box sized to its
# T-throughput, and charge the same per-T magic error downstream.
#
# Defaults model a 15-to-1 distillation block (Litinski, arXiv:1808.02892): a compact
# block occupies ~11 tiles and yields one |T> roughly every ~6 logical timesteps
# (1 logical timestep = d code cycles). Both are tunable knobs.
FACTORY_TILES = 11
FACTORY_PERIOD_STEPS = 6

Point3D = tuple[int, int, int]
Path3D = tuple[Point3D, ...]


@dataclass(frozen=True)
class TopoLSResult:
    """Parsed output from a TopoLS compilation run."""

    pos_hist: dict[object, tuple[int, int, int]]
    ori_hist: dict[object, str]
    path_hist: list[tuple[tuple[int, int, int], ...]]
    type_hist: dict[object, int]
    x_length: int
    y_length: int
    z_length: int
    volume: int
    space: int
    time: int
    compilation_time: float


def run_topols(
    qasm_path: str | Path,
    *,
    block_size_max: int = 20,
    zx_opt: int = 1,
    dir_opt: int = 1,
    qubits_per_row: int = 4,
    seed_init: int = 0,
    seed_step: int = 2,
    time_bound: int = 3,
    iter_num: int = 1000,
    spread_num: int = 0,
    initial_block: int = 0,
    timeout: int = 300,
) -> TopoLSResult:
    """Run TopoLS on a QASM circuit and return the result.

    Args:
        qasm_path: Path to an OpenQASM 2.0 file.
        block_size_max: Maximum block size for circuit slicing.
        zx_opt: ZX optimization (0=off, 1=on).
        dir_opt: Direction optimization (0=off, 1=on).
        qubits_per_row: Qubits per row in the layout.
        seed_init: Initial random seed.
        seed_step: Number of seeds to try.
        time_bound: MCTS time bound per iteration (seconds).
        iter_num: Number of MCTS iterations.
        spread_num: Row spreading for dense circuits (0=off).
        initial_block: Force first row as block (0=off, 1=on).
        timeout: Subprocess timeout in seconds.

    Returns:
        Parsed TopoLS result with positions, paths, and metrics.

    Raises:
        RuntimeError: If the subprocess fails or times out.
    """
    qasm_path = Path(qasm_path).resolve()
    topols_root = Path(__file__).resolve().parents[2] / "external" / "topols"

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "result.pkl"

        script = _topols_bootstrap_script(
            qasm_path=str(qasm_path),
            output_path=str(output_path),
            block_size_max=block_size_max,
            zx_opt=zx_opt,
            dir_opt=dir_opt,
            qubits_per_row=qubits_per_row,
            seed_init=seed_init,
            seed_step=seed_step,
            time_bound=time_bound,
            iter_num=iter_num,
            spread_num=spread_num,
            initial_block=initial_block,
        )

        try:
            completed = subprocess.run(  # noqa: S603
                ["uv", "run", "--project", str(topols_root), "python", "-c", script],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            msg = f"TopoLS subprocess timed out after {timeout} seconds."
            raise RuntimeError(msg) from exc

        if completed.returncode != 0:
            msg = (
                f"TopoLS subprocess failed (exit {completed.returncode}): "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
            raise RuntimeError(msg)

        data = load_topols_result(output_path)

    return TopoLSResult(
        pos_hist=data["pos_hist"],
        ori_hist=data["ori_hist"],
        path_hist=data["path_hist"],
        type_hist=data["type_hist"],
        x_length=int(data["x_length"]),
        y_length=int(data["y_length"]),
        z_length=int(data["z_length"]),
        volume=int(data["volume"]),
        space=int(data["space"]),
        time=int(data["time"]),
        compilation_time=float(data["compilation_time"]),
    )


def _topols_bootstrap_script(
    *,
    qasm_path: str,
    output_path: str,
    block_size_max: int,
    zx_opt: int,
    dir_opt: int,
    qubits_per_row: int,
    seed_init: int,
    seed_step: int,
    time_bound: int,
    iter_num: int,
    spread_num: int,
    initial_block: int,
) -> str:
    return f"""\
import pickle, time
import topols.layer_partition as _lp

# Monkey-patch: upstream topols crashes with KeyError when
# idling_nodes_insertion_block (line 422) looks up a vertex not in
# layer_labels. Guard the lookup so insertion is skipped for such
# vertices rather than aborting. See benchmarks/baselines/topols.py
# for the diagnosis.
_orig = _lp.idling_nodes_insertion_block

def _safe_idling_block(graph, layer_labels, block_range):
    import pyzx as _zx
    max_layer = max(layer_labels.values())
    min_block_range, max_block_range = block_range[0], block_range[1]
    edges_to_check = [
        (u, v) for u in graph.vertices() for v in graph.neighbors(u)
        if graph.row(u) <= max_block_range and graph.row(v) > max_block_range
    ]
    for u, v in edges_to_check:
        if graph.row(u) < min_block_range:
            continue
        if u not in layer_labels:
            continue  # PATCH: skip vertices without a layer assignment
        layer_u = layer_labels[u]
        if layer_u == max_layer:
            continue
        graph.remove_edge(graph.edge(u, v))
        start_layer, end_layer = layer_u, max_layer + 1
        row_start = graph.row(u)
        row_end = max_block_range
        num_idling = abs(end_layer - start_layer) - 1
        prev = u
        for idx, l in enumerate(range(start_layer + 1, end_layer)):
            row = row_start + (row_end - row_start) * (idx + 1) / (num_idling + 1)
            idle_v = graph.add_vertex(ty=_zx.VertexType.Z, qubit=graph.qubit(u), row=row)
            layer_labels[idle_v] = l
            graph.add_edge((prev, idle_v))
            prev = idle_v
        graph.add_edge((prev, v))
    return layer_labels

_lp.idling_nodes_insertion_block = _safe_idling_block

# Same bug pattern in idling_nodes_insertion (line 372): iterates over all
# graph edges and looks up layer_labels[u] without checking membership.
_orig_outer = _lp.idling_nodes_insertion

def _safe_idling_outer(graph, layer_labels):
    import pyzx as _zx
    edges_to_check = [
        (u, v) for u in graph.vertices() for v in graph.neighbors(u) if u < v
    ]
    for u, v in edges_to_check:
        if u not in layer_labels or v not in layer_labels:
            continue  # PATCH: skip edges whose endpoints lack layer labels
        layer_u, layer_v = layer_labels[u], layer_labels[v]
        if abs(layer_u - layer_v) <= 1:
            continue
        if graph.connected(u, v):
            graph.remove_edge(graph.edge(u, v))
        if layer_u < layer_v:
            start, end, start_layer, end_layer = u, v, layer_u, layer_v
        else:
            start, end, start_layer, end_layer = v, u, layer_v, layer_u
        row_start, row_end = graph.row(start), graph.row(end)
        num_idling = abs(end_layer - start_layer) - 1
        prev = start
        for idx, l in enumerate(range(start_layer + 1, end_layer)):
            row = row_start + (row_end - row_start) * (idx + 1) / (num_idling + 1)
            idle_v = graph.add_vertex(ty=_zx.VertexType.Z, qubit=graph.qubit(start), row=row)
            graph.set_phase(idle_v, 0)
            layer_labels[idle_v] = l
            graph.add_edge((prev, idle_v))
            prev = idle_v
        graph.add_edge((prev, end))
    return layer_labels

_lp.idling_nodes_insertion = _safe_idling_outer

from topols.layer_partition import *
from topols.layer_mcts import *

circuit = zx.Circuit.load({qasm_path!r})
q_num = circuit.qubits
graph = circuit.to_graph()
hadamard_box(graph)
delete_singular_nodes(graph)

spread_num = {spread_num}
if spread_num > 0:
    spread_rows(graph, spread_num)

rows = set(graph.row(v) for v in graph.vertices())
idx_to_row = {{idx: row for idx, row in enumerate(sorted(rows))}}

block_info = find_block(
    circuit, max_block_size={block_size_max}, dir_opt={dir_opt},
    spread_num={spread_num}, special_benchmark=bool({initial_block}),
)
block_dic = circuit_slicing(graph, block_info, idx_to_row)

if {zx_opt} == 1 and {spread_num} == 0:
    zx_optimization(graph, block_dic)

layer_labels = layer_labeling(graph, list(range(q_num)), block_dic)
rows = set(layer_labels.values())
layer_to_block = layer_to_block_map(layer_labels, block_dic)
layer_labels = idling_nodes_insertion(graph, layer_labels)

t0 = time.time()
best_state, pos_hist, ori_hist, path_hist, type_hist = operation(
    circuit, graph, layer_labels, layer_to_block, block_info, idx_to_row,
    rows, q_num, z_floor=1,
    seed_init_tuple=({seed_init}, {seed_step}),
    time_bound={time_bound}, iter_num={iter_num}, move_num=6,
    length={qubits_per_row}, dir_opt={dir_opt}, spread_num={spread_num},
)
t1 = time.time()

x_length, y_length, z_length, volume = calculate_space_time(
    pos_hist, path_hist,
    best_state.x_min_floor, best_state.x_max_floor,
    best_state.y_min_floor, best_state.y_max_floor,
)

data = {{
    "pos_hist": pos_hist, "ori_hist": ori_hist,
    "path_hist": path_hist, "type_hist": type_hist,
    "x_length": x_length, "y_length": y_length, "z_length": z_length,
    "volume": volume, "space": x_length * y_length, "time": z_length,
    "compilation_time": t1 - t0,
}}

with open({output_path!r}, "wb") as f:
    pickle.dump(data, f)
"""


def measure(
    circuit: object,
    *,
    artifact_path: Path,
    timeout: int = 300,
    seed: int = 0,
    block_size_max: int = 20,
    zx_opt: int = 1,
    dir_opt: int = 1,
    qubits_per_row: int | None = None,
    seed_step: int = 2,
    time_bound: int = 2,
    iter_num: int = 1000,
    spread_num: int = 0,
    initial_block: int = 0,
) -> dict[str, float]:
    """Run TopoLS on a Qiskit circuit and return tidy metrics.

    Returns:
        Dict with ``total_tiles``, ``alg_tiles``, ``magic_tiles``,
        ``routing_tiles``, ``grid_height``, ``grid_width``, ``num_steps``,
        ``volume``, ``active_volume``.

    Notes:
        TopoLS does not separate alg vs magic tiles; ``alg_tiles`` is set to
        ``space`` and ``magic_tiles`` to 0. ``grid_height`` and ``grid_width``
        are TopoLS's xy footprint; ``num_steps`` is the z-axis length.
    """
    from qiskit import QuantumCircuit, qasm2

    if not isinstance(circuit, QuantumCircuit):
        msg = "TopoLS measurement expects a Qiskit QuantumCircuit."
        raise TypeError(msg)

    if qubits_per_row is None:
        qubits_per_row = _paper_qubits_per_row(int(circuit.num_qubits))

    with tempfile.TemporaryDirectory() as tmp_dir:
        qasm_path = Path(tmp_dir) / "input.qasm"
        qasm2.dump(circuit, qasm_path)

        result = run_topols(
            qasm_path,
            block_size_max=block_size_max,
            zx_opt=zx_opt,
            dir_opt=dir_opt,
            qubits_per_row=qubits_per_row,
            seed_init=seed,
            seed_step=seed_step,
            time_bound=time_bound,
            iter_num=iter_num,
            spread_num=spread_num,
            initial_block=initial_block,
            timeout=timeout,
        )

    artifact = _write_artifact(artifact_path, result)
    return {**_metrics_from_result(result), "artifact": str(artifact)}


def extract(artifact_path: Path | str) -> dict[str, object]:
    """Re-derive metrics from a saved TopoLS pickle artifact."""
    data = read_pickle(artifact_path)
    result = TopoLSResult(
        pos_hist=data["pos_hist"],
        ori_hist=data["ori_hist"],
        path_hist=data["path_hist"],
        type_hist=data["type_hist"],
        x_length=int(data["x_length"]),
        y_length=int(data["y_length"]),
        z_length=int(data["z_length"]),
        volume=int(data["volume"]),
        space=int(data["space"]),
        time=int(data["time"]),
        compilation_time=float(data["compilation_time"]),
    )
    return {**_metrics_from_result(result), "artifact": str(artifact_path)}


def _write_artifact(artifact_path: Path, result: TopoLSResult) -> Path:
    out = artifact_path.with_suffix(ARTIFACT_SUFFIX) if artifact_path.suffix != ARTIFACT_SUFFIX else artifact_path
    write_pickle(out, {
        "pos_hist": result.pos_hist,
        "ori_hist": result.ori_hist,
        "path_hist": result.path_hist,
        "type_hist": result.type_hist,
        "x_length": result.x_length,
        "y_length": result.y_length,
        "z_length": result.z_length,
        "volume": result.volume,
        "space": result.space,
        "time": result.time,
        "compilation_time": result.compilation_time,
    })
    return out


def _metrics_from_result(result: TopoLSResult) -> dict[str, object]:
    occ = compute_topols_embedding_occupancy(
        pos_hist=result.pos_hist,
        path_hist=result.path_hist,
    )
    used_per_slice = _topols_used_per_slice(occ, depth=int(result.time))
    avg_used = (occ.occupied_volume / len(used_per_slice)) if used_per_slice else 0.0
    return {
        "grid_height": int(result.y_length),
        "grid_width": int(result.x_length),
        "total_tiles": int(result.space),
        "alg_tiles": int(result.space),
        "magic_tiles": 0,
        "routing_tiles": 0,
        "num_steps": int(result.time),
        "volume": float(result.volume),
        "active_volume": float(occ.occupied_volume),
        "avg_used_tiles": float(avg_used),
        "used_per_slice": used_per_slice,
    }


def _paper_qubits_per_row(n_qubits: int) -> int:
    """Match the TopoLS paper's per-circuit `-l` choice.

    The published `docs/exp.py` hand-picks l=4 for n=16 circuits and l=2 for
    grover_6. Generalize as ``clip(ceil(sqrt(n)), 2, 4)``.
    """
    from math import ceil, sqrt
    return max(2, min(4, int(ceil(sqrt(max(1, n_qubits))))))


def _topols_used_per_slice(occ: TopoLSEmbeddingOccupancy, *, depth: int) -> list[int]:
    """Count occupied (x, y) cells at each z-slice of a TopoLS embedding."""
    if depth <= 0:
        return []
    z_min = occ.bounding_box.min_z
    counts = [0] * depth
    for (_x, _y, z) in occ.occupied_coordinates:
        idx = z - z_min
        if 0 <= idx < depth:
            counts[idx] += 1
    return counts


@dataclass(frozen=True)
class TopoLSBoundingBox:
    """Axis-aligned bounding box for one TopoLS embedding."""

    min_x: int
    max_x: int
    min_y: int
    max_y: int
    min_z: int
    max_z: int

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the box dimensions in ``x``, ``y``, and ``z``."""
        return (
            self.max_x - self.min_x + 1,
            self.max_y - self.min_y + 1,
            self.max_z - self.min_z + 1,
        )

    @property
    def volume(self) -> int:
        """Return the number of lattice cells in the box."""
        x_len, y_len, z_len = self.shape
        return x_len * y_len * z_len


@dataclass(frozen=True)
class TopoLSEmbeddingOccupancy:
    """Literal occupied and empty 3D lattice cells for one TopoLS embedding."""

    bounding_box: TopoLSBoundingBox
    occupied_coordinates: tuple[Point3D, ...]
    empty_coordinates: tuple[Point3D, ...]

    @property
    def occupied_volume(self) -> int:
        """Return the number of occupied cells."""
        return len(self.occupied_coordinates)

    @property
    def empty_volume(self) -> int:
        """Return the number of empty cells inside the bounding box."""
        return len(self.empty_coordinates)

    @property
    def occupancy_ratio(self) -> float:
        """Return occupied-to-total ratio inside the bounding box."""
        if self.bounding_box.volume == 0:
            return 0.0
        return self.occupied_volume / self.bounding_box.volume


def load_topols_result(path: str | Path) -> dict[str, Any]:
    """Load one TopoLS ``.pkl`` result bundle.

    Returns:
        The deserialized TopoLS result mapping.

    Raises:
        TypeError: The pickle payload is not a mapping.
    """
    with Path(path).open("rb") as handle:
        data = pickle.load(handle)  # noqa: S301 - trusted local benchmark artifact
    if not isinstance(data, dict):
        msg = f"Expected a dict payload in {path!s}, got {type(data).__name__}."
        raise TypeError(msg)
    return data


def compute_topols_embedding_occupancy_from_file(path: str | Path) -> TopoLSEmbeddingOccupancy:
    """Compute literal occupied and empty 3D coordinates from one TopoLS result file.

    Returns:
        The exact occupied and empty lattice cells in the embedding bounding box.
    """
    data = load_topols_result(path)
    return compute_topols_embedding_occupancy(
        pos_hist=data.get("pos_hist", {}),
        path_hist=data.get("path_hist", ()),
    )


def compute_topols_embedding_occupancy(
    *,
    pos_hist: dict[object, tuple[int | float, int | float, int | float]],
    path_hist: list[tuple[tuple[int | float, int | float, int | float], ...]]
    | tuple[tuple[tuple[int | float, int | float, int | float], ...], ...],
) -> TopoLSEmbeddingOccupancy:
    """Compute the literal occupied and empty 3D coordinates of a TopoLS embedding.

    The occupied set is the exact union of all node coordinates in ``pos_hist`` and
    all routed coordinates in ``path_hist``. The empty set is every coordinate inside
    the minimal axis-aligned bounding box of that occupied set that is not occupied.

    Returns:
        The exact occupied and empty lattice cells in the embedding bounding box.
    """
    occupied = _occupied_coordinates(pos_hist=pos_hist, path_hist=path_hist)
    bounding_box = _bounding_box(occupied)
    empty = tuple(point for point in _iter_box_points(bounding_box) if point not in occupied)
    return TopoLSEmbeddingOccupancy(
        bounding_box=bounding_box,
        occupied_coordinates=tuple(sorted(occupied)),
        empty_coordinates=empty,
    )


def _occupied_coordinates(
    *,
    pos_hist: dict[object, tuple[int | float, int | float, int | float]],
    path_hist: list[tuple[tuple[int | float, int | float, int | float], ...]]
    | tuple[tuple[tuple[int | float, int | float, int | float], ...], ...],
) -> set[Point3D]:
    occupied = {_normalize_point(point) for point in pos_hist.values()}
    for path in path_hist:
        occupied.update(_normalize_point(point) for point in path)
    return occupied


def _bounding_box(occupied: set[Point3D]) -> TopoLSBoundingBox:
    if not occupied:
        return TopoLSBoundingBox(0, -1, 0, -1, 0, -1)
    xs = [point[0] for point in occupied]
    ys = [point[1] for point in occupied]
    zs = [point[2] for point in occupied]
    return TopoLSBoundingBox(
        min_x=min(xs),
        max_x=max(xs),
        min_y=min(ys),
        max_y=max(ys),
        min_z=min(zs),
        max_z=max(zs),
    )


def _iter_box_points(box: TopoLSBoundingBox) -> tuple[Point3D, ...]:
    if box.volume == 0:
        return ()
    return tuple(
        (x, y, z)
        for x in range(box.min_x, box.max_x + 1)
        for y in range(box.min_y, box.max_y + 1)
        for z in range(box.min_z, box.max_z + 1)
    )


def _normalize_point(point: tuple[int | float, int | float, int | float]) -> Point3D:
    return tuple(int(coord) for coord in point)


def main() -> int:
    """Print literal 3D occupancy information for a TopoLS result.

    Returns:
        Exit status code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Path to a TopoLS result pickle.")
    args = parser.parse_args()

    occupancy = compute_topols_embedding_occupancy_from_file(args.result)
    payload = {
        "bounding_box": asdict(occupancy.bounding_box),
        "occupied_coordinates": occupancy.occupied_coordinates,
        "empty_coordinates": occupancy.empty_coordinates,
        "occupied_volume": occupancy.occupied_volume,
        "empty_volume": occupancy.empty_volume,
        "occupancy_ratio": occupancy.occupancy_ratio,
    }
    sys.stdout.write(f"{json.dumps(payload, indent=2, sort_keys=True)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
