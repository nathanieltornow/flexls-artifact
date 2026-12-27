"""Pauli operators and Pauli products.

A Pauli operator on ``n`` qubits is stored in the symplectic representation as a
pair of bit vectors ``x`` and ``z`` (one bit per qubit) together with a phase
``i**phase`` with ``phase in {0, 1, 2, 3}``.  Qubit ``j`` carries the operator

    I if (x_j, z_j) == (0, 0)
    X if (x_j, z_j) == (1, 0)
    Z if (x_j, z_j) == (0, 1)
    Y if (x_j, z_j) == (1, 1)            (Y = i X Z)

The phase convention follows the destabilizer formalism of Aaronson and
Gottesman, "Improved simulation of stabilizer circuits", Phys. Rev. A 70,
052328 (2004): a Pauli is ``i**phase * prod_j X_j**x_j Z_j**z_j`` with the
single-qubit Y already absorbing one factor of ``i`` through ``Y = iXZ``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Single-qubit labels indexed by (x, z).
_LABEL = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
_FROM_LABEL = {v: k for k, v in _LABEL.items()}


@dataclass
class Pauli:
    """A signed Pauli operator on ``n`` qubits."""

    x: np.ndarray  # uint8 bit vector, length n
    z: np.ndarray  # uint8 bit vector, length n
    phase: int = 0  # global phase i**phase, phase in {0,1,2,3}

    @property
    def n(self) -> int:
        return len(self.x)

    @classmethod
    def identity(cls, n: int) -> "Pauli":
        z = np.zeros(n, dtype=np.uint8)
        return cls(z.copy(), z.copy(), 0)

    @classmethod
    def from_label(cls, label: str, phase: int = 0) -> "Pauli":
        """Build from a dense label such as ``"XZIY"`` (qubit 0 leftmost)."""
        n = len(label)
        x = np.zeros(n, dtype=np.uint8)
        z = np.zeros(n, dtype=np.uint8)
        for j, ch in enumerate(label):
            xj, zj = _FROM_LABEL[ch]
            x[j] = xj
            z[j] = zj
        return cls(x, z, phase % 4)

    @classmethod
    def single(cls, n: int, qubit: int, kind: str, phase: int = 0) -> "Pauli":
        """Single-qubit Pauli ``kind in {X,Y,Z}`` on ``qubit`` of an n-qubit register."""
        x = np.zeros(n, dtype=np.uint8)
        z = np.zeros(n, dtype=np.uint8)
        xj, zj = _FROM_LABEL[kind]
        x[qubit] = xj
        z[qubit] = zj
        return cls(x, z, phase % 4)

    def copy(self) -> "Pauli":
        return Pauli(self.x.copy(), self.z.copy(), self.phase)

    @property
    def weight(self) -> int:
        """Number of qubits acted on by a non-identity factor."""
        return int(np.count_nonzero(self.x | self.z))

    @property
    def support(self) -> list[int]:
        """Sorted indices of qubits carrying a non-identity factor."""
        return np.nonzero(self.x | self.z)[0].tolist()

    def pauli_on(self, qubit: int) -> str:
        return _LABEL[(int(self.x[qubit]), int(self.z[qubit]))]

    def __mul__(self, other: "Pauli") -> "Pauli":
        """Operator product ``self * other`` with exact phase tracking."""
        if self.n != other.n:
            raise ValueError("Pauli length mismatch")
        x = self.x ^ other.x
        z = self.z ^ other.z
        # Phase accumulated from reordering X**a Z**b factors into canonical form.
        # For each qubit, multiplying P1*P2 contributes a power of i given by the
        # standard symplectic phase rule.  We compute the integer power of i.
        phase = self.phase + other.phase + _product_phase(self.x, self.z, other.x, other.z)
        return Pauli(x.astype(np.uint8), z.astype(np.uint8), int(phase % 4))

    def commutes_with(self, other: "Pauli") -> bool:
        """Two Paulis commute iff their symplectic inner product is even."""
        sp = int(np.sum(self.x & other.z) + np.sum(self.z & other.x)) & 1
        return sp == 0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pauli):
            return NotImplemented
        return (
            self.phase == other.phase
            and np.array_equal(self.x, other.x)
            and np.array_equal(self.z, other.z)
        )

    def label(self) -> str:
        return "".join(_LABEL[(int(self.x[j]), int(self.z[j]))] for j in range(self.n))

    def __repr__(self) -> str:
        sign = {0: "+", 1: "+i", 2: "-", 3: "-i"}[self.phase]
        return f"Pauli({sign}{self.label()})"


def _product_phase(
    x1: np.ndarray, z1: np.ndarray, x2: np.ndarray, z2: np.ndarray
) -> int:
    """Power of ``i`` produced by the per-qubit product of two Paulis.

    Each qubit contributes ``g(x1,z1,x2,z2)`` where ``g`` is the discrete phase
    of multiplying the single-qubit factors and re-expressing the result in the
    canonical ``i**p X**x Z**z`` form (with ``Y = iXZ``).  The values are the
    standard lookup used in stabilizer-circuit simulation.
    """
    # g table indexed as g[x1][z1][x2][z2], values are powers of i (mod 4).
    total = 0
    for a, b, c, d in zip(x1, z1, x2, z2):
        total += _G[(int(a), int(b), int(c), int(d))]
    return total % 4


def _build_g_table() -> dict[tuple[int, int, int, int], int]:
    """Phase contributions for single-qubit Pauli products via explicit matrices."""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = 1j * X @ Z  # canonical Y = iXZ

    def mat(xb: int, zb: int) -> np.ndarray:
        if (xb, zb) == (0, 0):
            return I
        if (xb, zb) == (1, 0):
            return X
        if (xb, zb) == (0, 1):
            return Z
        return Y

    powers = {0: 1 + 0j, 1: 1j, 2: -1 + 0j, 3: -1j}
    table: dict[tuple[int, int, int, int], int] = {}
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    prod = mat(x1, z1) @ mat(x2, z2)
                    rx, rz = x1 ^ x2, z1 ^ z2
                    base = mat(rx, rz)
                    # prod == i**p * base for some p in {0,1,2,3}
                    for p, coeff in powers.items():
                        if np.allclose(prod, coeff * base):
                            table[(x1, z1, x2, z2)] = p
                            break
                    else:  # pragma: no cover - table is always complete
                        raise RuntimeError("phase table construction failed")
    return table


_G = _build_g_table()
