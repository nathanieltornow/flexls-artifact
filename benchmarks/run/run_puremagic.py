"""Sweep the PureMagic dynamic lattice-surgery scheduler over the benchmark
suite and emit one CSV row per (circuit, layout mode).

PureMagic (arXiv:2512.06484) schedules fault-tolerant computation on surface
codes with magic-state cultivation on dual-purpose ancilla patches. Its native
output is a logical spacetime point: a patch footprint N and a scheduled cycle
count L, giving volume V = N * L. This runner reports those per benchmark for
its dynamic-scheduler layout (``puremagic``); the ``bus`` layout it compares
against internally can be added via ``--modes`` but is not consumed by the
frontier comparison.

The benchmark circuits are already Clifford+T (the same OpenQASM the rushhour
sweep consumes), so they are mapped straight onto PureMagic's gate alphabet
rather than round-tripped through its ingestion pipeline, whose basis
transpilation and Solovay-Kitaev pass would resynthesize the single-qubit
gates and change the T-count away from what the other compilers consume.

Magic-state production time is normalized to the pricing's per-distance
cultivation occupancy (occupancy_rounds in src/data/cultivation_table.tsv):
every cultivation takes ``--cultivation-cycles`` logical cycles instead of
sampling PureMagic's native cultivation-time distribution (exponential,
mean 26 cycles at d=17); ``--cultivation-cycles native`` restores the
paper's model. The default 2 is the table's occupancy at d >= 15; smaller
distances occupy more rounds, so they take extra sweeps with
``--cultivation-cycles`` set to that distance's occupancy — one CSV per
(omega, cycles), each an arm of ``benchmarks/data/puremagic.csv``, restricted
via ``--circuits`` to the subset whose pricing stays feasible there.

Each (circuit, mode, seed) simulation is one worker task, so many cores keep
helping even when a handful of large circuits dominate; the per-mode row
reports the median cycle count and occupied blocks over the seeds.

The vendored copy under ``external/puremagic`` is used by default
(``PUREMAGIC_ROOT`` overrides it); the interpreter needs qiskit::

    CIRCUIT_ROOT=/path/to/cliffordt \
    python -m benchmarks.run.run_puremagic \
        benchmarks/suite/paper.toml <sweep>.csv

``CIRCUIT_ROOT`` overrides the manifest's ``circuit_root``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# The vendored PureMagic copy is the default; PUREMAGIC_ROOT overrides it
# (e.g. to point at a development checkout).
_PUREMAGIC_ROOT = os.environ.get(
    "PUREMAGIC_ROOT",
    str(Path(__file__).resolve().parents[2] / "external" / "puremagic"),
)
sys.path.insert(0, str(Path(_PUREMAGIC_ROOT).expanduser() / "src"))

# The PureMagic Clifford+T alphabet (CX plus single-qubit Clifford+T gates).
_BASIS = {"h", "t", "tdg", "s", "sdg", "x", "y", "z"}

FIELDS = [
    "circuit", "mode", "omega", "cultivation_cycles", "circuit_qubits",
    "t_gates", "ppm_depth", "meas_depth", "n_patches", "n_data_cells",
    "timesteps", "volume", "occupied_blocks", "wall_clock_s",
]


def _load_manifest(path: Path) -> tuple[str, list[tuple[str, str]]]:
    with open(path, "rb") as fh:
        manifest = tomllib.load(fh)
    root = os.environ.get("CIRCUIT_ROOT", manifest["circuit_root"])
    circuits = [(c["name"], c["path"]) for c in manifest["circuit"]]
    return root, circuits


def _load_clifford_t(qasm_path: str):
    """Read an already-Clifford+T circuit as a PureMagic gate list.

    Mirrors PureMagic's own QASM ingestion but skips the Solovay-Kitaev pass,
    which is a no-op on Clifford+T input yet would still resynthesize the gates.
    """
    from qiskit import qasm2

    from puremagic.circuits import LoweredCircuit

    qc = qasm2.load(
        qasm_path,
        custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
        custom_classical=qasm2.LEGACY_CUSTOM_CLASSICAL,
        strict=False,
    )
    gates: list[tuple[str, tuple[int, ...]]] = []
    for inst in qc.data:
        name = inst.operation.name
        if name in ("measure", "barrier", "reset", "id"):
            continue
        qubits = tuple(qc.find_bit(q).index for q in inst.qubits)
        if name == "cx":
            gates.append(("cx", qubits))
        elif name in _BASIS:
            gates.append((name, qubits))
        else:
            raise ValueError(f"{qasm_path}: unsupported gate {name!r}")
    return LoweredCircuit(qasm_path, qc.num_qubits, gates)


# Worker-local transpile cache: seeds of the same circuit that land on the
# same worker process skip the repeated load + transpile.
_TR_CACHE: dict = {}


def _transpiled(qasm_path: str, omega: float):
    key = (qasm_path, omega)
    if key not in _TR_CACHE:
        from puremagic.transpile import measurement_depth, ppm_depth, transpile

        lc = _load_clifford_t(qasm_path)
        tr = transpile(lc.gates, lc.n_qubits, omega=omega)
        _TR_CACHE.clear()  # keep at most one circuit per worker
        _TR_CACHE[key] = (lc, tr, ppm_depth(tr), measurement_depth(tr))
    return _TR_CACHE[key]


def _run_seed(
    name: str,
    qasm_path: str,
    mode: str,
    seed: int,
    omega: float,
    cultivation_cycles: float | None,
) -> dict:
    """Simulate one (circuit, mode, seed) point; returns one sample row."""
    from puremagic.layout import make_layout
    from puremagic.simulator import SimConfig, simulate

    t0 = time.time()
    lc, tr, depth, meas_depth = _transpiled(qasm_path, omega)
    layout = make_layout(lc.n_qubits, mode)
    res = simulate(
        tr, mode,
        SimConfig(seed=seed, fixed_cultivation_cycles=cultivation_cycles),
        layout=layout,
    )
    return {
        "circuit": name,
        "mode": mode,
        "seed": seed,
        "circuit_qubits": lc.n_qubits,
        "t_gates": tr.n_t_gates,
        "ppm_depth": depth,
        "meas_depth": meas_depth,
        "n_patches": layout.n_patches,
        "n_data_cells": layout.n_data_cells,
        "cycles": res.cycles,
        "occupied_blocks": res.occupied_blocks,
        "wall_s": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="PureMagic sweep over the benchmark suite.")
    ap.add_argument("manifest", help="sweep manifest (for the circuit list)")
    ap.add_argument("out", help="output CSV path")
    ap.add_argument("--omega", default="1",
                    help="Pauli-product weight limit (integer or 'inf'; default 1)")
    ap.add_argument("--cultivation-cycles", default="2",
                    help="logical cycles per cultivated magic state (number), or "
                         "'native' to sample PureMagic's own cultivation-time "
                         "distribution (default 2, the cultivation-table "
                         "occupancy at d >= 15; per-distance sweeps pass the "
                         "table's occupancy_rounds)")
    ap.add_argument("--runs", type=int, default=5,
                    help="simulation seeds per (circuit, mode); the median cycle "
                         "count and occupied blocks are kept")
    ap.add_argument("--modes", nargs="+", default=["puremagic"],
                    choices=["puremagic", "bus"])
    ap.add_argument("--circuits", nargs="+", default=None,
                    help="restrict the sweep to these manifest circuit names "
                         "(e.g. the subset whose pricing stays feasible at a "
                         "given cultivation occupancy)")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel worker processes (one seed per task)")
    args = ap.parse_args()

    omega = math.inf if args.omega.lower() in ("inf", "infinity") else int(args.omega)
    cult = (
        None if args.cultivation_cycles.lower() == "native"
        else float(args.cultivation_cycles)
    )
    circuit_root, circuits = _load_manifest(Path(args.manifest))
    if args.circuits is not None:
        wanted = set(args.circuits)
        missing = wanted - {name for name, _ in circuits}
        if missing:
            ap.error(f"circuits not in manifest: {sorted(missing)}")
        circuits = [(n, p) for n, p in circuits if n in wanted]
    tasks = [
        (name, str(Path(circuit_root).expanduser() / path), mode, seed)
        for name, path in circuits
        for mode in args.modes
        for seed in range(args.runs)
    ]
    n_groups = len(circuits) * len(args.modes)
    print(f"puremagic sweep: {len(circuits)} circuits | modes {args.modes} | "
          f"omega {args.omega} | cultivation {args.cultivation_cycles} | "
          f"{args.runs} seeds | {args.workers} workers", file=sys.stderr)

    samples: dict[tuple[str, str], list[dict]] = {}
    failed: set[tuple[str, str]] = set()
    done = 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_run_seed, name, qasm, mode, seed, omega, cult):
                    (name, mode, seed)
                for name, qasm, mode, seed in tasks
            }
            for fut in as_completed(futures):
                name, mode, seed = futures[fut]
                key = (name, mode)
                try:
                    sample = fut.result()
                except Exception as exc:  # noqa: BLE001 - report and continue
                    if key not in failed:
                        print(f"  FAIL {name}/{mode}: {exc}", file=sys.stderr)
                    failed.add(key)
                    continue
                group = samples.setdefault(key, [])
                group.append(sample)
                if len(group) < args.runs or key in failed:
                    continue
                first = group[0]
                length = statistics.median(s["cycles"] for s in group)
                occupied = statistics.median(s["occupied_blocks"] for s in group)
                writer.writerow({
                    "circuit": name,
                    "mode": mode,
                    "omega": "inf" if math.isinf(omega) else int(omega),
                    "cultivation_cycles": "native" if cult is None else cult,
                    "circuit_qubits": first["circuit_qubits"],
                    "t_gates": first["t_gates"],
                    "ppm_depth": first["ppm_depth"],
                    "meas_depth": first["meas_depth"],
                    "n_patches": first["n_patches"],
                    "n_data_cells": first["n_data_cells"],
                    "timesteps": length,
                    "volume": first["n_patches"] * length,
                    "occupied_blocks": occupied,
                    "wall_clock_s": round(max(s["wall_s"] for s in group), 3),
                })
                fh.flush()
                done += 1
                print(f"  [{done}/{n_groups}] {name}/{mode}: "
                      f"N={first['n_patches']} L={length:.0f}", file=sys.stderr)

    print(f"wrote {args.out} ({done}/{n_groups} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
