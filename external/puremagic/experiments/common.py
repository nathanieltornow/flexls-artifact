"""Shared experiment driver: run benchmarks, aggregate, and cache results.

Each run lowers a benchmark to Clifford+T, transpiles to Pauli products at a given
weight limit, and simulates on a bus-routing or PureMagic layout.  Results are
cached as JSON under ``results/`` so figures can be regenerated without
re-simulating.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from puremagic.circuits import (
    BENCHMARK_NAMES,
    DEFAULT_RECURSION,
    HEISENBERG_SIZES,
    lower_benchmark,
)
from puremagic.flasq import flasq_bounds
from puremagic.layout import make_layout
from puremagic.simulator import SimConfig, simulate
from puremagic.transpile import transpile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Solovay-Kitaev recursion degree for experiments; override via the environment
# to trade fidelity for tractability on the full 29-circuit sweep.
RECURSION = int(os.environ.get("PUREMAGIC_RECURSION", DEFAULT_RECURSION))

# A representative subset that runs quickly; pass full=True for all 29.
DEFAULT_CIRCUITS = [
    "DNN_8", "QV_8", "QAOA_16", "QFT_16",
    "Heisenberg_9", "Heisenberg_16", "Heisenberg_25", "Heisenberg_36",
]

THEME = {
    "PureMagic": {"color": "#EE6677", "marker": "s", "linestyle": "-"},
    "Bus routing": {"color": "#4477AA", "marker": "o", "linestyle": "-"},
    "PureMagic (w=1)": {"color": "#EE6677", "marker": "s", "linestyle": "-"},
    "PureMagic (w=inf)": {"color": "#CCBB44", "marker": "D", "linestyle": "--"},
    "FLASQ conservative": {"color": "#228833", "marker": "", "linestyle": "--"},
    "FLASQ optimistic": {"color": "#AA3377", "marker": "", "linestyle": ":"},
}


@dataclass
class RunResult:
    name: str
    n_qubits: int
    omega: float
    mode: str
    n_t_gates: int
    n_cliffords: int
    cycles_median: float
    n_patches: int
    volume_median: float
    efficiency_median: float
    cultivation_times: list[int]
    products_per_cycle_mean: float


def _omega_key(omega: float) -> str:
    return "inf" if math.isinf(omega) else str(int(omega))


def run(
    name: str,
    omega: float,
    mode: str,
    recursion: int = RECURSION,
    n_runs: int = 3,
    model_t_failures: bool = False,
    magic_always_ready: bool = False,
) -> RunResult:
    """Lower, transpile, and simulate ``n_runs`` times; aggregate by median."""
    lc = lower_benchmark(name, recursion_degree=recursion)
    tr = transpile(lc.gates, lc.n_qubits, omega=omega)
    layout = make_layout(lc.n_qubits, mode)

    cycles, volumes, effs, ppc = [], [], [], []
    cult_times: list[int] = []
    for seed in range(n_runs):
        cfg = SimConfig(
            model_t_failures=model_t_failures,
            magic_always_ready=magic_always_ready,
            seed=seed,
        )
        res = simulate(tr, mode, cfg, layout=layout)
        cycles.append(res.cycles)
        volumes.append(res.volume)
        effs.append(res.efficiency)
        ppc.append(float(np.mean(res.products_per_cycle)))
        if seed == 0:
            cult_times = res.cultivation_times
    return RunResult(
        name=name,
        n_qubits=lc.n_qubits,
        omega=omega,
        mode=mode,
        n_t_gates=tr.n_t_gates,
        n_cliffords=tr.n_cliffords,
        cycles_median=statistics.median(cycles),
        n_patches=layout.n_patches,
        volume_median=statistics.median(volumes),
        efficiency_median=statistics.median(effs),
        cultivation_times=cult_times,
        products_per_cycle_mean=statistics.mean(ppc),
    )


def cached_run(cache_tag: str, **kwargs) -> RunResult:
    """Run with on-disk caching keyed by the call arguments."""
    key = f"{cache_tag}_{kwargs['name']}_o{_omega_key(kwargs['omega'])}_{kwargs['mode']}"
    key += f"_r{kwargs.get('recursion', RECURSION)}"
    if kwargs.get("model_t_failures"):
        key += "_tf"
    if kwargs.get("magic_always_ready"):
        key += "_mar"
    path = RESULTS / f"{key}.json"
    if path.exists():
        with path.open() as fh:
            return RunResult(**json.load(fh))
    result = run(**kwargs)
    with path.open("w") as fh:
        json.dump(asdict(result), fh)
    return result


def flasq_for(name: str, recursion: int = RECURSION):
    lc = lower_benchmark(name, recursion_degree=recursion)
    n_total = make_layout(lc.n_qubits, "puremagic").n_patches
    return flasq_bounds(lc.gates, lc.n_qubits, n_total)


def circuit_set(full: bool) -> list[str]:
    return list(BENCHMARK_NAMES) if full else DEFAULT_CIRCUITS
