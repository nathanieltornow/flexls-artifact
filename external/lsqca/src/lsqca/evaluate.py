"""High-level evaluation: compile a circuit and measure density / CPI / overhead.

Ties the front end (circuit -> LSQCA program) to the floorplans and the timing
model, and reports the two figures of merit from the reference: memory density
and Code-beats Per Instruction (CPI), plus the execution-time overhead relative
to the conventional baseline running the same program.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .compiler.circuit import Circuit, parse_qasm
from .compiler.lower import compile_circuit
from .compiler.select import select_circuit
from .floorplan import Conventional, Floorplan, HybridFloorplan, LineSAM, PointSAM
from .msf import MagicStateSupply
from .program import Program
from .simulator import SimResult, Simulator

_BENCH_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "benchmarks",
    "qasmbench",
)


@dataclass
class Evaluation:
    name: str
    design: str
    n_data_cells: int
    n_instructions: int
    memory_density: float
    cpi: float
    makespan: float
    overhead: float  # execution-time overhead vs conventional baseline
    sim: SimResult


def load_benchmark(name: str) -> Circuit:
    """Load a QASMBench circuit by file stem (e.g. ``adder_n433``) or a SELECT
    spec ``select_wWIDTH`` (e.g. ``select_w11``)."""
    if name.startswith("select_w"):
        return select_circuit(int(name[len("select_w"):]))
    path = name if os.path.isfile(name) else os.path.join(_BENCH_DIR, f"{name}.qasm")
    with open(path, "r", encoding="utf-8") as f:
        return parse_qasm(f.read())


def make_floorplan(design: str, n: int, n_banks: int = 1) -> Floorplan:
    design = design.lower()
    if design == "point":
        return PointSAM(n=n, n_banks=n_banks)
    if design == "line":
        return LineSAM(n=n, n_banks=n_banks)
    if design == "conventional":
        return Conventional(n=n)
    raise ValueError(f"unknown design {design!r}")


def conventional_makespan(
    program: Program, n_factories: int = 1, period: int = 15
) -> float:
    """Makespan of the optimistic conventional baseline (zero-cost access).

    Independent of the SAM design and of any hybrid fraction, so callers can
    compute it once per (program, factory count, period) and reuse it.
    """
    n = max(1, program.n_data_cells)
    base = Simulator(
        Conventional(n=n),
        MagicStateSupply(n_factories=n_factories, period=period),
    )
    return base.run(program).makespan


def evaluate_program(
    name: str,
    program: Program,
    design: str,
    n_factories: int = 1,
    n_banks: int = 1,
    locality_aware: bool = True,
    floorplan: Floorplan | None = None,
    baseline_makespan: float | None = None,
    period: int = 15,
) -> Evaluation:
    n = max(1, program.n_data_cells)
    fp = floorplan if floorplan is not None else make_floorplan(design, n, n_banks)

    sim = Simulator(fp, MagicStateSupply(n_factories=n_factories, period=period),
                    locality_aware_store=locality_aware)
    res = sim.run(program)

    if baseline_makespan is None:
        baseline_makespan = conventional_makespan(program, n_factories, period)
    overhead = (res.makespan - baseline_makespan) / baseline_makespan if baseline_makespan else 0.0

    return Evaluation(
        name=name,
        design=design,
        n_data_cells=n,
        n_instructions=res.n_instructions,
        memory_density=fp.memory_density,
        cpi=res.cpi,
        makespan=res.makespan,
        overhead=overhead,
        sim=res,
    )


def evaluate_benchmark(
    name: str,
    design: str = "line",
    n_factories: int = 1,
    n_banks: int = 1,
    locality_aware: bool = True,
    period: int = 15,
) -> Evaluation:
    circuit = load_benchmark(name)
    program = compile_circuit(circuit)
    return evaluate_program(
        name, program, design,
        n_factories=n_factories, n_banks=n_banks, locality_aware=locality_aware,
        period=period,
    )


def evaluate_hybrid(
    name: str,
    program: Program,
    base_design: str,
    f: float,
    n_factories: int = 1,
    n_banks: int = 1,
    baseline_makespan: float | None = None,
    period: int = 15,
) -> Evaluation:
    n = max(1, program.n_data_cells)
    base = make_floorplan(base_design, n, n_banks)
    hybrid = HybridFloorplan(n=n, n_banks=n_banks, f=f, sam=base)
    return evaluate_program(
        name, program, base_design,
        n_factories=n_factories, n_banks=n_banks, floorplan=hybrid,
        period=period,
        baseline_makespan=baseline_makespan,
    )
