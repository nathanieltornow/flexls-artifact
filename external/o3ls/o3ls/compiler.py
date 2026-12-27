"""Top-level compiler driver and baseline compilers.

A single :func:`compile_circuit` runs the pipeline with each O3LS module toggled
independently, which is enough to express both the full O3LS compiler and the
baselines it is compared against:

================  ========  =======  ======  =========  ==========
compiler          layout    Y-canc.  loose   edge-map   reference
================  ========  =======  ======  =========  ==========
SPC               compact   no       no      no         [Litinski 2019 / 32,52]
LAPBC             sparse    no       yes     no         [25]
SPARO             expand    no       no      no         [28]
O3LS              search    yes      yes     yes        this paper
================  ========  =======  ======  =========  ==========

The ablation configurations (O3LS-2, O3LS-2+3, O3LS-2+3+4) are the same call on
the searched layout with the later modules switched on one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

from .circuit import Circuit
from .cost import Schedule, space_time_volume
from .layout import Board, compact_layout, sparse_layout, standard_layout
from .layout_search import design_layout
from .mapping import apply_mapping, edge_aware_mapping, trivial_mapping
from .pbc import to_pbc
from .pdag import PDAG
from .scheduling import schedule
from .ysynth import synthesize


@dataclass
class Result:
    name: str
    compiler: str
    time_steps: int
    path_length: int
    avg_path_length: float
    n_rotations: int
    board_tiles: int
    logical_error_rate: float
    space_time_volume: int
    n_qubits: int
    n_ops: int
    rotation_time_fraction: float
    occupied_blocks: int

    @classmethod
    def from_schedule(cls, name, compiler, sched: Schedule, n_qubits, n_ops, d, p):
        return cls(
            name=name,
            compiler=compiler,
            time_steps=sched.time_steps,
            path_length=sched.path_length,
            avg_path_length=sched.avg_path_length,
            n_rotations=sched.n_rotations,
            board_tiles=sched.board_tiles,
            logical_error_rate=sched.logical_error_rate(d, p),
            space_time_volume=space_time_volume(sched),
            n_qubits=n_qubits,
            n_ops=n_ops,
            rotation_time_fraction=sched.rotation_time_fraction(),
            occupied_blocks=sched.occupied_blocks(),
        )


_SEARCH_CACHE: dict = {}


def _resolve_layout(layout, n: int, alpha_e: float, stream, d: int) -> Board:
    if isinstance(layout, Board):
        return layout
    if layout == "compact":
        return compact_layout(n, alpha_e)
    if layout == "standard":
        return standard_layout(n, alpha_e)
    if layout == "sparse":
        return sparse_layout(n, alpha_e)
    if layout == "search":
        # The searched layout depends on the instruction stream (board size is
        # chosen by estimated LER), so the cache key must identify the stream --
        # not just the circuit name, which can collide across distinct circuits.
        stream_id = tuple((r.pauli.x, r.pauli.z, r.angle) for r in stream)
        key = (n, alpha_e, d, hash(stream_id))
        if key not in _SEARCH_CACHE:
            _SEARCH_CACHE[key] = design_layout(n, alpha_e, stream=stream, d=d)
        return _SEARCH_CACHE[key].copy()
    if layout == "sparo":
        return sparo_layout(n, stream, alpha_e)
    raise ValueError(f"unknown layout {layout!r}")


def compile_circuit(
    circuit: Circuit,
    *,
    layout="search",
    y_cancel: bool = True,
    loose: bool = True,
    edge_map: bool = True,
    alpha_e: float = 0.2,
    d: int = 9,
    p: float = 1e-3,
    compiler_name: str = "O3LS",
) -> Result:
    """Compile ``circuit`` with the selected modules and return cost metrics."""
    n = circuit.n
    stream = synthesize(to_pbc(circuit), cancel=y_cancel)
    board = _resolve_layout(layout, n, alpha_e, stream, d)

    pdag = PDAG(stream)
    mapping = (edge_aware_mapping if edge_map else trivial_mapping)(board, pdag)
    board = apply_mapping(board, mapping)

    sched = schedule(board, stream, loose=loose)
    return Result.from_schedule(circuit.name, compiler_name, sched, n, len(stream), d, p)


# -- named compilers ---------------------------------------------------------

def compile_o3ls(circuit: Circuit, *, alpha_e: float = 0.2, d: int = 9, p: float = 1e-3) -> Result:
    return compile_circuit(
        circuit, layout="search", y_cancel=True, loose=True, edge_map=True,
        alpha_e=alpha_e, d=d, p=p, compiler_name="O3LS",
    )


def compile_spc(circuit: Circuit, *, layout: str = "compact", d: int = 9, p: float = 1e-3) -> Result:
    return compile_circuit(
        circuit, layout=layout, y_cancel=False, loose=False, edge_map=False,
        d=d, p=p, compiler_name="SPC",
    )


def compile_lapbc(circuit: Circuit, *, d: int = 9, p: float = 1e-3) -> Result:
    return compile_circuit(
        circuit, layout="sparse", y_cancel=False, loose=True, edge_map=False,
        d=d, p=p, compiler_name="LAPBC",
    )


def compile_sparo(circuit: Circuit, *, d: int = 9, p: float = 1e-3) -> Result:
    return compile_circuit(
        circuit, layout="sparo", y_cancel=False, loose=True, edge_map=False,
        d=d, p=p, compiler_name="SPARO",
    )


def sparo_layout(n: int, stream, alpha_e: float = 0.2) -> Board:
    """Bottleneck-driven layout expansion (a lightweight model of SPARO [28]).

    SPARO enlarges the data layout where the rotation bottleneck is severe.  We
    emulate this by evaluating the candidate fixed layouts under static
    scheduling and selecting the smallest one whose rotation-time fraction falls
    below a threshold, expanding toward sparser layouts only when rotations
    dominate.  This yields layouts that relieve the bottleneck at the cost of
    more space -- typically larger than the squeezed layout O3LS searches for.
    """
    candidates = [
        compact_layout(n, alpha_e),
        standard_layout(n, alpha_e),
        sparse_layout(n, alpha_e),
    ]
    threshold = 0.4
    best = candidates[-1]
    for board in candidates:
        sched = schedule(board, stream, loose=True)
        if sched.rotation_time_fraction() <= threshold:
            return board
        best = board
    return best
