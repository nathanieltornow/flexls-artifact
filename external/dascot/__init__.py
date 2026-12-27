"""Vendored DASCOT routing solver.

DASCOT (dependency-aware SCMR mapping + routing; Molavi et al. 2025,
arXiv:2311.18042) extracted verbatim from
[qqq-wisc/wisq](https://github.com/qqq-wisc/wisq) @ `97c12a5` (Apache-2.0; see
LICENSE and NOTICE.md). Only the five files in DASCOT's import closure are
vendored — the rest of wisq (GUOQ resynthesis, the JDK dependency, the CLI) is
unrelated to SCMR routing and is omitted.

`route()` runs the solver in-process and returns the native result dict
(`map` / `steps` / `arch` / `gates` / `fully_routed?`), the same structure
wisq's CLI writes to JSON. Lifting that into a rushhour/v2 artifact is the
caller's job (see `benchmarks/baselines/dascot.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_LAYOUTS = ("square_sparse_layout", "compact_layout")


_MODES = ("full", "limited", "randroute")


def route(
    qasm_path: str | Path,
    architecture: str = "square_sparse_layout",
    timeout: int = 300,
    seed: int = 0,
    mode: str = "full",
) -> dict[str, Any]:
    """Map + route a CX+T circuit with DASCOT; return the native result dict.

    DASCOT's mapper and simulated-annealing router draw from the `random` and
    `numpy.random` globals with no seeding upstream, so its routing is otherwise
    non-deterministic. We seed both before each call to make a run reproducible.

    `mode` selects the routing search effort (the DASCOT mapping is unchanged):
    `full` is DASCOT proper; `limited` searches half as many gate orderings per
    step; `randroute` does no annealing at all (a single random order per step —
    the LSC / TopQAD baseline of the paper's RQ4). The cheaper modes finish where
    full DASCOT times out, at a cost in routing quality.
    """
    if architecture not in _LAYOUTS:
        msg = f"unknown DASCOT layout {architecture!r}; expected one of {_LAYOUTS}"
        raise ValueError(msg)
    if mode not in _MODES:
        msg = f"unknown DASCOT mode {mode!r}; expected one of {_MODES}"
        raise ValueError(msg)

    import random
    import time

    import numpy as np
    from qiskit import qasm2

    from .architecture import compact_layout, square_sparse_layout
    from .dascot import extract_gates_from_file, extract_qubits_from_gates, label_step, run_dascot
    from .phased_graph import build_phased_map
    from .sarouting import sim_anneal_route

    random.seed(seed)
    np.random.seed(seed)
    qasm_path = str(qasm_path)
    circ = qasm2.load(qasm_path)
    gates, ops = extract_gates_from_file(qasm_path)
    id_to_op = {i: ops[i] for i in range(len(ops))}
    total_qubits = len(extract_qubits_from_gates(gates))

    layout = square_sparse_layout if architecture == "square_sparse_layout" else compact_layout
    arch = layout(total_qubits, magic_states="all_sides")

    if mode == "full":
        phased_map, steps, interrupted = run_dascot(circ, gates, arch, None, timeout)
    else:
        # Replicate run_dascot's orchestration (same DASCOT mapping), changing only
        # the routing search effort via the annealing schedule (temperature,
        # cooling_rate, termination_temp). `limited` cools roughly twice as fast as
        # full DASCOT's 0.1 → about half the search iterations. `randroute` starts
        # at the termination temperature, so no annealing runs and a single random
        # order is taken per step (the LSC / TopQAD baseline).
        start = time.time()
        depth = circ.depth(filter_function=lambda x: x[0].name in ("cx", "t", "tdg"))
        phased_map, _ = build_phased_map(
            extract_qubits_from_gates(gates), circ, arch,
            include_t=True, timeout=timeout // 2, *[100, 0.1 / depth, 1.0 / depth],
        )
        remaining = int(max(1, timeout - (time.time() - start)))
        # [temperature, cooling_rate, termination_temp]. limited: cool ~twice as
        # fast as full DASCOT (0.1) → about half the annealing iterations.
        # randroute: cooling_rate == 1 is the upstream "no-search" sentinel (it
        # disables the exhaustive-ordering branch), and starting at the
        # termination temperature runs zero annealing steps → one random order.
        routing = [10, 0.2, 0.1] if mode == "limited" else [0.1, 1, 0.1]
        steps, _, interrupted = sim_anneal_route(
            gates, arch, phased_map,
            reward_name="criticality", order_fraction=1, take_first_ms=False,
            timeout=remaining, *routing,
        )

    if interrupted:
        msg = "DASCOT routing timed out (partial result)"
        raise RuntimeError(msg)

    return {
        "map": {k: v for k, v in phased_map},
        "steps": [label_step(id_to_op, step) for step in steps],
        "arch": arch,
        "gates": gates,
        "fully_routed?": not interrupted,
    }
