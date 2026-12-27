"""Clifford+T to Pauli-product transpilation with a weight limit.

Implements the tableau / Pauli-frame method (Aaronson & Gottesman 2004; Silva et
al., "Multi-qubit lattice surgery scheduling", TQC 2024).  Clifford gates are
buffered into a running frame; each non-Clifford ``T``/``T_dag`` gate on qubit
``q`` is emitted as a rotation about the Pauli ``P = C^dag Z_q C``, where ``C``
is the accumulated Clifford.

The weight limit ``omega`` caps the number of non-identity operators in an
emitted Pauli product.  When the conjugated product would exceed ``omega`` the
costly (multi-cycle) Clifford operations accumulated since the last reset are
flushed as explicit lattice-surgery operations, the frame is reset to identity,
and the gate is emitted as a weight-one ``Z_q`` product.  ``omega = inf`` never
flushes and reproduces standard heavyweight PBC, where the emitted product count
equals the T-gate count.

Single-qubit Cliffords (Hadamard, S-type, Pauli) never increase the weight of a
conjugated product, so they never trigger a flush and remain absorbed in the
frame even at ``omega = 1``; they cost no lattice-surgery cycle (they are Pauli /
boundary frame updates).  Only entangling Cliffords (``CX``/``CZ``/``SWAP``)
raise product weight, so those are the operations realized on a flush, scheduled
as two-cycle lattice-surgery operations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .pauli import Pauli

# ---------------------------------------------------------------------------
# Gate conjugation tables, P -> G^dag P G, derived from explicit matrices.
# ---------------------------------------------------------------------------

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_Y = 1j * _X @ _Z
_H = (1 / math.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
_S = np.array([[1, 0], [0, 1j]], dtype=complex)
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)

_SINGLE = {
    "h": _H,
    "s": _S,
    "sdg": _S.conj().T,
    "sx": _SX,
    "sxdg": _SX.conj().T,
    "x": _X,
    "y": _Y,
    "z": _Z,
}

_PAULI_MATS = {"I": _I, "X": _X, "Y": _Y, "Z": _Z}
_LABELS = ["I", "X", "Y", "Z"]
_POWERS = {0: 1 + 0j, 1: 1j, 2: -1 + 0j, 3: -1j}


def _decompose_single(mat: np.ndarray) -> tuple[str, int]:
    """Write a single-qubit operator as ``i**phase * P`` with ``P in {I,X,Y,Z}``."""
    for lab in _LABELS:
        base = _PAULI_MATS[lab]
        for p, coeff in _POWERS.items():
            if np.allclose(mat, coeff * base):
                return lab, p
    raise ValueError("operator is not a signed single-qubit Pauli")


def _conjugate_single(gate: str, kind: str) -> tuple[str, int]:
    """Return ``G^dag P G`` for single-qubit ``P=kind`` as (pauli_label, phase)."""
    g = _SINGLE[gate]
    p = _PAULI_MATS[kind]
    return _decompose_single(g.conj().T @ p @ g)


def _two_qubit_mat(gate: str) -> np.ndarray:
    if gate == "cx":  # control=qubit 0, target=qubit 1
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
        )
    if gate == "cz":
        m = np.eye(4, dtype=complex)
        m[3, 3] = -1
        return m
    if gate == "swap":
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
        )
    raise ValueError(f"unsupported two-qubit gate {gate}")


def _kron_pauli(a: str, b: str) -> np.ndarray:
    return np.kron(_PAULI_MATS[a], _PAULI_MATS[b])


def _decompose_two(mat: np.ndarray) -> tuple[str, str, int]:
    for la in _LABELS:
        for lb in _LABELS:
            base = _kron_pauli(la, lb)
            for p, coeff in _POWERS.items():
                if np.allclose(mat, coeff * base):
                    return la, lb, p
    raise ValueError("operator is not a signed two-qubit Pauli")


def _conjugate_two(gate: str, local: int, kind: str) -> tuple[str, str, int]:
    """``G^dag P G`` where ``P`` is ``kind`` on local qubit ``local in {0,1}``."""
    g = _two_qubit_mat(gate)
    if local == 0:
        p = _kron_pauli(kind, "I")
    else:
        p = _kron_pauli("I", kind)
    return _decompose_two(g.conj().T @ p @ g)


CLIFFORD_GATES = set(_SINGLE) | {"cx", "cz", "swap"}
# Only entangling Cliffords are realized on a flush; single-qubit Cliffords stay
# absorbed in the frame and cost nothing.
_ENTANGLING = {"cx", "cz", "swap"}


@dataclass
class PauliProduct:
    """A multi-qubit pi/8 rotation emitted by transpilation."""

    pauli: Pauli  # rotation axis (phase carries the sign of the rotation)

    @property
    def support(self) -> list[int]:
        return self.pauli.support

    @property
    def weight(self) -> int:
        return self.pauli.weight

    @property
    def negative(self) -> bool:
        """True for a -pi/8 (T_dag-equivalent) rotation axis."""
        return self.pauli.phase == 2


@dataclass
class CliffordOp:
    """A Clifford lattice-surgery operation flushed during transpilation.

    Carries the full ordered list of Clifford gates realized at a flush (so the
    transpiled sequence stays unitarily equivalent to the input), while its
    scheduling footprint is driven only by the entangling gates: single-qubit
    Cliffords are free frame updates that cost no lattice-surgery cycle.
    """

    gates: list[tuple[str, tuple[int, ...]]]

    @property
    def entangling(self) -> list[tuple[str, tuple[int, ...]]]:
        return [(n, q) for n, q in self.gates if n in _ENTANGLING]

    @property
    def n_entangling(self) -> int:
        return len(self.entangling)

    @property
    def qubits(self) -> tuple[int, ...]:
        """Qubits that need routing (the entangling-gate supports)."""
        qs: list[int] = []
        for _, q in self.entangling:
            for x in q:
                if x not in qs:
                    qs.append(x)
        return tuple(qs)

    @property
    def cycles(self) -> int:
        # Entangling lattice-surgery operations take two logical cycles.
        return 2


# An operation is either a Pauli product (T) or a flushed Clifford op.
Operation = PauliProduct | CliffordOp


@dataclass
class TranspileResult:
    n_qubits: int
    operations: list[Operation]
    omega: float
    # Clifford gates absorbed since the last flush and never realized; in
    # Pauli-based computation this residual frame is folded into the final
    # measurement basis.  Kept so the transpilation can be checked for unitary
    # equivalence to the input circuit.
    final_frame: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)

    @property
    def pauli_products(self) -> list[PauliProduct]:
        return [op for op in self.operations if isinstance(op, PauliProduct)]

    @property
    def clifford_ops(self) -> list[CliffordOp]:
        return [op for op in self.operations if isinstance(op, CliffordOp)]

    @property
    def n_t_gates(self) -> int:
        return len(self.pauli_products)

    @property
    def n_cliffords(self) -> int:
        """Number of entangling lattice-surgery operations realized at flushes."""
        return sum(op.n_entangling for op in self.clifford_ops)


class PauliFrame:
    """Tracks ``C^dag Z_q C`` and ``C^dag X_q C`` for the accumulated Clifford C."""

    def __init__(self, n: int):
        self.n = n
        self.zframe = [Pauli.single(n, q, "Z") for q in range(n)]
        self.xframe = [Pauli.single(n, q, "X") for q in range(n)]

    def reset(self) -> None:
        n = self.n
        self.zframe = [Pauli.single(n, q, "Z") for q in range(n)]
        self.xframe = [Pauli.single(n, q, "X") for q in range(n)]

    def _substitute(self, label: str, phase: int, qubits: tuple[int, ...],
                    snap_x: dict[int, Pauli], snap_z: dict[int, Pauli]) -> Pauli:
        """Map a small Pauli (per-qubit labels over ``qubits``) through the frame."""
        result = Pauli.identity(self.n)
        extra = 0
        for ch, q in zip(label, qubits):
            if ch in ("X", "Y"):
                result = result * snap_x[q]
            if ch in ("Z", "Y"):
                result = result * snap_z[q]
            if ch == "Y":
                # Y = i X Z, so mapping a Y factor through the frame as
                # xframe * zframe needs an extra factor of i to stay faithful.
                extra += 1
        result.phase = (result.phase + phase + extra) % 4
        return result

    def apply_single(self, gate: str, q: int) -> None:
        zlab, zph = _conjugate_single(gate, "Z")
        xlab, xph = _conjugate_single(gate, "X")
        snap_x = {q: self.xframe[q]}
        snap_z = {q: self.zframe[q]}
        new_z = self._substitute(zlab, zph, (q,), snap_x, snap_z)
        new_x = self._substitute(xlab, xph, (q,), snap_x, snap_z)
        self.zframe[q] = new_z
        self.xframe[q] = new_x

    def apply_two(self, gate: str, q0: int, q1: int) -> None:
        snap_x = {q0: self.xframe[q0], q1: self.xframe[q1]}
        snap_z = {q0: self.zframe[q0], q1: self.zframe[q1]}
        qubits = (q0, q1)
        updates_z: dict[int, Pauli] = {}
        updates_x: dict[int, Pauli] = {}
        for local, q in enumerate(qubits):
            la, lb, ph = _conjugate_two(gate, local, "Z")
            updates_z[q] = self._substitute(la + lb, ph, qubits, snap_x, snap_z)
            la, lb, ph = _conjugate_two(gate, local, "X")
            updates_x[q] = self._substitute(la + lb, ph, qubits, snap_x, snap_z)
        for q in qubits:
            self.zframe[q] = updates_z[q]
            self.xframe[q] = updates_x[q]

    def z_image(self, q: int) -> Pauli:
        return self.zframe[q].copy()


def ppm_depth(result: TranspileResult) -> int:
    """Circuit depth of the Pauli-product (PPM) circuit (Table I "Transpiled Depth").

    Every operation -- both T-products and realized Clifford operations -- advances
    the layer of each qubit it touches, so flushed Cliffords contribute to this
    depth.  Compare :func:`measurement_depth`, which counts only the T-products.
    """
    layer = [0] * result.n_qubits
    deepest = 0
    for op in result.operations:
        support = op.support if isinstance(op, PauliProduct) else list(op.qubits)
        level = max((layer[q] for q in support), default=0) + 1
        for q in support:
            layer[q] = level
        deepest = max(deepest, level)
    return deepest


def measurement_depth(result: TranspileResult) -> int:
    """Reaction-limited measurement depth ``D`` (FLASQ convention).

    Only T-products (the measured Pauli products) advance a layer; realized
    Clifford operations are measurement-depth zero, so they impose ordering but do
    not lengthen the critical path.  This is the ``D`` that FLASQ Algorithm 1
    multiplies by the reaction time.
    """
    layer = [0] * result.n_qubits
    deepest = 0
    for op in result.operations:
        if isinstance(op, PauliProduct):
            level = max((layer[q] for q in op.support), default=0) + 1
            for q in op.support:
                layer[q] = level
            deepest = max(deepest, level)
        else:  # Clifford: lift touched qubits to the current frontier, no +1
            qubits = list(op.qubits)
            level = max((layer[q] for q in qubits), default=0)
            for q in qubits:
                layer[q] = level
    return deepest


def transpile(gates: list[tuple[str, tuple[int, ...]]], n_qubits: int,
              omega: float = math.inf) -> TranspileResult:
    """Transpile a Clifford+T gate list into a sequence of operations.

    ``gates`` is a list of ``(name, qubits)``.  Supported names are the Clifford
    set in :data:`CLIFFORD_GATES` plus ``t`` and ``tdg`` (and ``z`` for an
    already-emitted rotation).  ``omega`` bounds the weight of emitted Pauli
    products.
    """
    frame = PauliFrame(n_qubits)
    operations: list[Operation] = []
    buffer: list[tuple[str, tuple[int, ...]]] = []  # all Cliffords since last reset

    for name, qubits in gates:
        name = name.lower()
        if name in ("t", "tdg"):
            q = qubits[0]
            axis = frame.z_image(q)
            if axis.weight <= omega:
                if name == "tdg":
                    axis.phase = (axis.phase + 2) % 4
                operations.append(PauliProduct(axis))
            else:
                # Realize the accumulated Clifford so the frame can reset; the
                # emitted product then has weight one.
                operations.append(CliffordOp(list(buffer)))
                buffer = []
                frame.reset()
                z = Pauli.single(n_qubits, q, "Z")
                if name == "tdg":
                    z.phase = (z.phase + 2) % 4
                operations.append(PauliProduct(z))
        elif name in CLIFFORD_GATES:
            if len(qubits) == 1:
                frame.apply_single(name, qubits[0])
            else:
                frame.apply_two(name, qubits[0], qubits[1])
            buffer.append((name, qubits))
        else:
            raise ValueError(f"unsupported gate {name!r}")

    return TranspileResult(n_qubits, operations, omega, final_frame=buffer)
