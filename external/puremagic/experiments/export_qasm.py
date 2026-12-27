"""Export lowered Clifford+T circuits to OpenQASM for the wisq (DASCOT) comparison.

Writes one QASM file per benchmark under ``data/dascot_qasm/`` so wisq can be run
on exactly the circuits PureMagic schedules.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_CIRCUITS, circuit_set
from puremagic.circuits import DEFAULT_RECURSION, lower_benchmark, lowered_to_qasm

OUT = Path(__file__).resolve().parents[1] / "data" / "dascot_qasm"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--recursion", type=int, default=DEFAULT_RECURSION)
    ap.add_argument("--circuits", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    names = args.circuits or circuit_set(args.full)
    for name in names:
        lc = lower_benchmark(name, recursion_degree=args.recursion)
        path = OUT / f"{name}.qasm"
        path.write_text(lowered_to_qasm(lc))
        print(f"{name}: {lc.n_qubits} qubits, {len(lc.gates)} gates -> {path.name}")


if __name__ == "__main__":
    main()
