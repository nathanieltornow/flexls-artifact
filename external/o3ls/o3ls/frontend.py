"""Clifford+T front-end: arbitrary circuits to the compiler's gate set.

Real benchmark circuits contain continuous single-qubit rotations.  This module
lowers a Qiskit ``QuantumCircuit`` to the Clifford+T set ``{H, S, Sdg, T, Tdg,
X, Y, Z, CX}`` the compiler consumes, synthesising each ``rz`` rotation with
GridSynth (Ross-Selinger optimal ancilla-free z-rotation synthesis, via
``pygridsynth``) at a fixed approximation tolerance -- the same synthesis step
the paper applies before lattice-surgery compilation.

The circuit is first transpiled to the universal basis ``{rz, sx, x, cx}``;
``sx`` (= sqrt(X)) lowers to ``H S H`` and ``x`` is a Pauli, so only ``rz``
rotations need synthesis.  Rotations at multiples of pi/2 are emitted directly
as Clifford gates; all others go through GridSynth.
"""

from __future__ import annotations

import math
from functools import lru_cache

from .circuit import Circuit

DEFAULT_EPSILON = 1e-5  # per-rotation GridSynth tolerance, matching the paper


@lru_cache(maxsize=100_000)
def _gridsynth_clifford_t(theta_key: float, epsilon: float):
    """Return the H/S/T gate sequence approximating ``Rz(theta)``.

    Cached by rounded angle: benchmark circuits reuse the same rotation angles
    many times, so synthesis runs once per distinct angle.
    """
    import mpmath
    import pygridsynth

    s = pygridsynth.gridsynth_gates(mpmath.mpf(str(theta_key)), mpmath.mpf(str(epsilon)))
    # GridSynth lists gates as a left-to-right operator product, so the first
    # character is applied last; reverse for time order.  Gates are H, S, T and
    # the Pauli X; 'W' is the omega global phase (e^{i pi/4} I) and is dropped.
    return tuple(ch for ch in reversed(s) if ch in "HSTX")


def _emit_rz(circ: Circuit, q: int, theta: float, epsilon: float) -> None:
    """Append a Clifford+T realisation of ``rz(theta)`` on qubit ``q``."""
    k = theta / (math.pi / 2.0)
    rk = round(k)
    if abs(k - rk) < 1e-9:  # Clifford multiple of pi/2
        rk %= 4
        if rk == 1:
            circ.s(q)
        elif rk == 2:
            circ.z(q)
        elif rk == 3:
            circ.sdg(q)
        return
    # GridSynth expects the angle in (-pi, pi]; Rz is 2pi-antiperiodic so the
    # reduction only changes a global phase.  Round to stabilise the cache.
    reduced = (theta + math.pi) % (2 * math.pi) - math.pi
    theta_key = round(reduced, 12)
    for ch in _gridsynth_clifford_t(theta_key, epsilon):
        if ch == "H":
            circ.h(q)
        elif ch == "S":
            circ.s(q)
        elif ch == "T":
            circ.t(q)
        elif ch == "X":
            circ.x(q)


def qiskit_to_circuit(qc, epsilon: float = DEFAULT_EPSILON, name: str = None) -> Circuit:
    """Lower a Qiskit ``QuantumCircuit`` to a Clifford+T :class:`Circuit`."""
    from qiskit import transpile

    basis = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
    n = basis.num_qubits
    out = Circuit(n, name=name or getattr(qc, "name", "circuit"))
    qubit_index = {bit: i for i, bit in enumerate(basis.qubits)}

    for inst in basis.data:
        op = inst.operation
        qubits = [qubit_index[b] for b in inst.qubits]
        name_ = op.name
        if name_ == "rz":
            _emit_rz(out, qubits[0], float(op.params[0]), epsilon)
        elif name_ == "sx":
            # sqrt(X) = H S H (up to global phase)
            out.h(qubits[0]); out.s(qubits[0]); out.h(qubits[0])
        elif name_ == "sxdg":
            out.h(qubits[0]); out.sdg(qubits[0]); out.h(qubits[0])
        elif name_ == "x":
            out.x(qubits[0])
        elif name_ == "cx":
            out.cx(qubits[0], qubits[1])
        elif name_ in ("measure", "reset"):
            # reset = measure + re-initialise; the measurement carries the
            # lattice-surgery cost, the re-initialisation is free.
            out.measure(qubits[0])
        elif name_ in ("barrier", "id", "delay"):
            continue
        else:
            raise ValueError(f"unexpected gate after transpilation: {name_}")
    return out
