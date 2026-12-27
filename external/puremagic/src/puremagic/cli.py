"""Command-line reporting of depth, timesteps, and footprint per circuit.

For each benchmark this lowers to Clifford+T, transpiles to Pauli products at the
chosen weight limit, and reports:

* PPM depth   - the qubit-level critical path of the Pauli-product circuit (the
                reaction-limited lower bound on timesteps);
* footprint   - the total patch count N of the layout (the space footprint);
* timesteps L - the scheduled cycle count from simulation (median over runs).

The spacetime volume is V = N x L.  Pass ``--no-sim`` to skip simulation and
report only depth and footprint (fast, no stochastic scheduling).
"""

from __future__ import annotations

import argparse
import math
import statistics

from .circuits import BENCHMARK_NAMES, DEFAULT_RECURSION, lower_benchmark
from .layout import make_layout
from .simulator import SimConfig, simulate
from .transpile import measurement_depth, ppm_depth, transpile


def _timesteps(tr, mode: str, runs: int, model_t_failures: bool,
               cultivation: float | None) -> float:
    layout = make_layout(tr.n_qubits, mode)
    cycles = [
        simulate(tr, mode, SimConfig(model_t_failures=model_t_failures, seed=s,
                                     fixed_cultivation_cycles=cultivation),
                 layout=layout).cycles
        for s in range(runs)
    ]
    return statistics.median(cycles)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="puremagic-report",
        description="Report PPM depth, scheduled timesteps, and space footprint.",
    )
    ap.add_argument("circuits", nargs="*", default=None,
                    help="benchmark names (default: all 29)")
    ap.add_argument("--omega", default="1",
                    help="weight limit (integer or 'inf'; default 1)")
    ap.add_argument("--recursion", type=int, default=DEFAULT_RECURSION,
                    help="Solovay-Kitaev recursion degree")
    ap.add_argument("--modes", nargs="+", default=["bus", "puremagic"],
                    choices=["bus", "puremagic"])
    ap.add_argument("--runs", type=int, default=3, help="simulation runs (median)")
    ap.add_argument("--t-failures", action="store_true",
                    help="model T-state injection failures")
    ap.add_argument("--cultivation", type=float, default=None, metavar="CYCLES",
                    help="fix the cultivation time to this many cycles "
                         "(deterministic; default: sample the cultivation model)")
    ap.add_argument("--no-sim", action="store_true",
                    help="skip simulation; report only depth and footprint")
    args = ap.parse_args(argv)

    omega = math.inf if args.omega.lower() in ("inf", "infinity") else int(args.omega)
    names = args.circuits or list(BENCHMARK_NAMES)

    header = (f"{'Circuit':>14} {'Qubits':>6} {'T gates':>9} "
              f"{'Depth':>7} {'D(meas)':>8}")
    for mode in args.modes:
        tag = "PM" if mode == "puremagic" else "Bus"
        header += f" {tag+' N':>7}"
        if not args.no_sim:
            header += f" {tag+' L':>8} {tag+' V':>12}"
    print(header)
    print("-" * len(header))

    for name in names:
        lc = lower_benchmark(name, recursion_degree=args.recursion)
        tr = transpile(lc.gates, lc.n_qubits, omega=omega)
        row = (f"{name:>14} {lc.n_qubits:>6} {tr.n_t_gates:>9} "
               f"{ppm_depth(tr):>7} {measurement_depth(tr):>8}")
        for mode in args.modes:
            n_patches = make_layout(lc.n_qubits, mode).n_patches
            row += f" {n_patches:>7}"
            if not args.no_sim:
                L = _timesteps(tr, mode, args.runs, args.t_failures, args.cultivation)
                row += f" {L:>8.0f} {int(n_patches * L):>12}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
