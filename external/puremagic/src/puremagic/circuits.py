"""Benchmark circuits and lowering to the Clifford+T gate set.

The benchmark set follows Table I of the PureMagic paper: 28 circuits drawn from
the Benchpress suite (stored as OpenQASM 2.0 under ``data/circuits``) plus a
generated Fermi-Hubbard instance.  Arbitrary single-qubit rotations are lowered
to Clifford+T with the Solovay-Kitaev algorithm; ``CX`` gates pass through.

The lowered representation is a flat list ``[(name, qubits), ...]`` over the gate
alphabet understood by :mod:`puremagic.transpile`.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile as qk_transpile
from qiskit.circuit import Qubit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes.synthesis import SolovayKitaev

_DATA = Path(__file__).resolve().parents[2] / "data" / "circuits"
_CACHE = Path(__file__).resolve().parents[2] / "data" / "lowered"

# Clifford+T alphabet emitted after lowering.
_CLIFFORD_T_BASIS = ["h", "t", "tdg", "s", "sdg", "x", "y", "z"]

# Solovay-Kitaev recursion depth used to approximate arbitrary rotations.  The
# absolute T-gate count grows with this parameter; the paper's BQSKit tolerance
# is unspecified, but every reported metric is a ratio at a fixed circuit, so the
# overall T-scale cancels.  Degree 2 keeps the largest benchmarks tractable.
DEFAULT_RECURSION = 2

# Table I circuits in presentation order.  Heisenberg sizes are perfect squares
# (square lattice).  All but Hubbard_18 are loaded from QASM.
BENCHMARK_NAMES = [
    "DNN_8", "DNN_16", "DNN_51",
    "Hubbard_18",
    "KNN_25", "KNN_129",
    "QAOA_16", "QAOA_36", "QAOA_149",
    "QFT_16", "QFT_63", "QFT_100", "QFT_160",
    "Qugan_111",
    "QV_8", "QV_36",
    "Heisenberg_9", "Heisenberg_16", "Heisenberg_25", "Heisenberg_36",
    "Heisenberg_49", "Heisenberg_64", "Heisenberg_81", "Heisenberg_100",
    "Heisenberg_121", "Heisenberg_144", "Heisenberg_169", "Heisenberg_196",
    "Heisenberg_225",
]

HEISENBERG_SIZES = [9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225]


@dataclass
class LoweredCircuit:
    name: str
    n_qubits: int
    gates: list[tuple[str, tuple[int, ...]]]

    @property
    def n_standard_input(self) -> int:
        return len(self.gates)


# ---------------------------------------------------------------------------
# Loading.
# ---------------------------------------------------------------------------

def _strip_nongate(qc: QuantumCircuit) -> QuantumCircuit:
    """Drop measurements/barriers/resets, returning a pure unitary circuit.

    Qubits are remapped to a single register by index so circuits with multiple
    quantum registers are flattened cleanly.
    """
    out = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        if inst.operation.name in ("measure", "barrier", "reset"):
            continue
        qubits = [out.qubits[qc.find_bit(q).index] for q in inst.qubits]
        out.append(inst.operation, qubits)
    return out


def load_qiskit_circuit(name: str) -> QuantumCircuit:
    """Load a benchmark as a qiskit circuit (no measurements)."""
    if name == "Hubbard_18":
        return hubbard_circuit(rows=3, cols=3, trotter_steps=1)
    path = _DATA / f"{name}.qasm"
    if not path.exists():
        raise FileNotFoundError(f"unknown benchmark {name!r} ({path} missing)")
    qc = qasm2.load(
        str(path),
        custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
        custom_classical=qasm2.LEGACY_CUSTOM_CLASSICAL,
        strict=False,
    )
    return _strip_nongate(qc)


# ---------------------------------------------------------------------------
# Clifford+T lowering.
# ---------------------------------------------------------------------------

_sk_cache: dict[tuple[int, int], SolovayKitaev] = {}


def _solovay_kitaev(recursion_degree: int, depth: int) -> SolovayKitaev:
    key = (recursion_degree, depth)
    if key not in _sk_cache:
        _sk_cache[key] = SolovayKitaev(
            recursion_degree=recursion_degree,
            basis_gates=["h", "t", "tdg", "s", "sdg", "x", "y", "z"],
            depth=depth,
        )
    return _sk_cache[key]


def _qubit_index(qc: QuantumCircuit, q: Qubit) -> int:
    return qc.find_bit(q).index


def lower_to_clifford_t(
    qc: QuantumCircuit,
    recursion_degree: int = 1,
    depth: int = 12,
) -> list[tuple[str, tuple[int, ...]]]:
    """Lower an arbitrary circuit to a Clifford+T gate list.

    Single-qubit gates are first reduced to ``u`` + ``cx`` then approximated with
    Solovay-Kitaev over the Clifford+T basis.  ``recursion_degree`` trades gate
    count for approximation accuracy (higher means more, finer T gates).
    """
    base = qk_transpile(qc, basis_gates=["u", "cx"], optimization_level=1)
    sk = _solovay_kitaev(recursion_degree, depth)
    out = PassManager([sk]).run(base)

    gates: list[tuple[str, tuple[int, ...]]] = []
    for inst in out.data:
        name = inst.operation.name
        qubits = tuple(_qubit_index(out, q) for q in inst.qubits)
        if name in ("global_phase", "id"):
            continue
        if name == "cx":
            gates.append(("cx", qubits))
        elif name in _CLIFFORD_T_BASIS:
            gates.append((name, qubits))
        else:
            raise ValueError(f"unexpected gate {name!r} after lowering")
    return gates


def lower_benchmark(
    name: str,
    recursion_degree: int = DEFAULT_RECURSION,
    depth: int = 12,
    use_cache: bool = True,
) -> LoweredCircuit:
    """Load and lower a named benchmark, caching the result on disk."""
    _CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = _CACHE / f"{name}_r{recursion_degree}_d{depth}.pkl"
    if use_cache and cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)
    qc = load_qiskit_circuit(name)
    gates = lower_to_clifford_t(qc, recursion_degree, depth)
    lowered = LoweredCircuit(name, qc.num_qubits, gates)
    if use_cache:
        with cache_path.open("wb") as fh:
            pickle.dump(lowered, fh)
    return lowered


# ---------------------------------------------------------------------------
# Generated Fermi-Hubbard circuit.
# ---------------------------------------------------------------------------

def lowered_to_qasm(lowered: "LoweredCircuit") -> str:
    """Serialize a lowered Clifford+T circuit to OpenQASM 2.0.

    Used to feed identical Clifford+T circuits to the external wisq (DASCOT)
    mapper for the spacetime-volume comparison.
    """
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{lowered.n_qubits}];",
    ]
    for name, qubits in lowered.gates:
        args = ",".join(f"q[{x}]" for x in qubits)
        lines.append(f"{name} {args};")
    return "\n".join(lines) + "\n"


def hubbard_circuit(rows: int, cols: int, trotter_steps: int = 1,
                    t_hop: float = 1.0, u_int: float = 2.0,
                    dt: float = 0.5) -> QuantumCircuit:
    """One Trotter step of a Fermi-Hubbard model on a ``rows x cols`` lattice.

    Spin-up and spin-down orbitals are interleaved and mapped to qubits by
    Jordan-Wigner.  Hopping terms become ``XX + YY`` interactions between
    neighbouring same-spin sites; on-site interaction becomes a ``ZZ`` rotation
    between the two spin orbitals of a site.  For a 3x3 lattice this yields 18
    qubits, matching the Hubbard(18) benchmark size.
    """
    sites = rows * cols
    n = 2 * sites  # two spin orbitals per site
    qc = QuantumCircuit(n)

    def site_qubit(r: int, c: int, spin: int) -> int:
        return 2 * (r * cols + c) + spin

    def hop(a: int, b: int) -> None:
        # exp(-i dt t (X_a X_b + Y_a Y_b)) approximated with the standard ladder.
        qc.h(a); qc.h(b)
        qc.cx(a, b); qc.rz(2 * dt * t_hop, b); qc.cx(a, b)
        qc.h(a); qc.h(b)
        qc.rx(math.pi / 2, a); qc.rx(math.pi / 2, b)
        qc.cx(a, b); qc.rz(2 * dt * t_hop, b); qc.cx(a, b)
        qc.rx(-math.pi / 2, a); qc.rx(-math.pi / 2, b)

    for _ in range(trotter_steps):
        for spin in (0, 1):
            for r in range(rows):
                for c in range(cols):
                    if c + 1 < cols:
                        hop(site_qubit(r, c, spin), site_qubit(r, c + 1, spin))
                    if r + 1 < rows:
                        hop(site_qubit(r, c, spin), site_qubit(r + 1, c, spin))
        for r in range(rows):
            for c in range(cols):
                up = site_qubit(r, c, 0)
                dn = site_qubit(r, c, 1)
                qc.cx(up, dn)
                qc.rz(dt * u_int, dn)
                qc.cx(up, dn)
    return qc
