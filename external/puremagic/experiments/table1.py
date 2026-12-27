"""Reproduce Table I: per-benchmark gate counts, T gates, Cliffords, and depth.

Columns: input gates (after Clifford+T lowering), transpiled T-gate (Pauli
product) count, flushed Cliffords at omega=1, and the qubit-level circuit depth
at omega=1 and omega=inf.  Absolute counts depend on the Solovay-Kitaev recursion
degree (the paper's BQSKit tolerance is unspecified); the reported ratios are
what the evaluation depends on.
"""

from __future__ import annotations

import argparse
import math

from puremagic.circuits import BENCHMARK_NAMES, DEFAULT_RECURSION, lower_benchmark
from puremagic.transpile import PauliProduct, transpile


def qubit_depth(transpiled, n_qubits: int) -> int:
    layer = [0] * n_qubits
    maxd = 0
    for op in transpiled.operations:
        support = op.support if isinstance(op, PauliProduct) else list(op.qubits)
        level = max((layer[q] for q in support), default=0) + 1
        for q in support:
            layer[q] = level
        maxd = max(maxd, level)
    return maxd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recursion", type=int, default=DEFAULT_RECURSION)
    ap.add_argument("--circuits", nargs="*", default=list(BENCHMARK_NAMES))
    args = ap.parse_args()

    header = (
        f"{'Circuit':>14} {'CliffT Gates':>12} {'T Gates':>10} "
        f"{'Cliff(w=1)':>10} {'Depth(w=1)':>11} {'Depth(w=inf)':>12} {'reduction':>9}"
    )
    print(header)
    print("-" * len(header))
    for name in args.circuits:
        lc = lower_benchmark(name, recursion_degree=args.recursion)
        tr1 = transpile(lc.gates, lc.n_qubits, omega=1)
        tri = transpile(lc.gates, lc.n_qubits, omega=math.inf)
        d1 = qubit_depth(tr1, lc.n_qubits)
        di = qubit_depth(tri, lc.n_qubits)
        red = di / d1 if d1 else 1.0
        print(
            f"{name:>14} {len(lc.gates):>12} {tr1.n_t_gates:>10} "
            f"{tr1.n_cliffords:>10} {d1:>11} {di:>12} {red:>8.2f}x"
        )


if __name__ == "__main__":
    main()
