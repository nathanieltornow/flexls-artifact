"""Multi-qubit Pauli operators and Pauli-product rotations.

A Pauli operator over ``n`` qubits is stored in the symplectic representation as
two bit vectors ``x`` and ``z``: qubit ``q`` carries ``X`` if ``x[q]`` is set,
``Z`` if ``z[q]`` is set, and ``Y`` if both are set.  Global phase is irrelevant
for the rotations and measurements used in lattice surgery, so it is not tracked.

Two Pauli operators commute iff the symplectic inner product
``sum(a.x & b.z) + sum(a.z & b.x)`` is even.  This is the standard test used when
commuting Clifford rotations past the rest of a circuit (Litinski, *A Game of
Surface Codes*, Quantum 3, 128, 2019).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

# Single-qubit Pauli labels.
I, X, Y, Z = "I", "X", "Y", "Z"


@dataclass(frozen=True)
class Pauli:
    """An ``n``-qubit Pauli operator without phase, in symplectic form."""

    n: int
    x: Tuple[int, ...]
    z: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.x) != self.n or len(self.z) != self.n:
            raise ValueError("x/z length must equal n")

    # -- constructors --------------------------------------------------------
    @classmethod
    def identity(cls, n: int) -> "Pauli":
        return cls(n, (0,) * n, (0,) * n)

    @classmethod
    def from_string(cls, s: str) -> "Pauli":
        """Build from a label string such as ``"XIZY"`` (qubit 0 first)."""
        x = []
        z = []
        for ch in s:
            if ch == I:
                x.append(0)
                z.append(0)
            elif ch == X:
                x.append(1)
                z.append(0)
            elif ch == Z:
                x.append(0)
                z.append(1)
            elif ch == Y:
                x.append(1)
                z.append(1)
            else:
                raise ValueError(f"bad Pauli char {ch!r}")
        return cls(len(s), tuple(x), tuple(z))

    @classmethod
    def from_dict(cls, n: int, ops: Dict[int, str]) -> "Pauli":
        """Build from a sparse ``{qubit: 'X'|'Y'|'Z'}`` mapping."""
        x = [0] * n
        z = [0] * n
        for q, p in ops.items():
            if p in (X, Y):
                x[q] = 1
            if p in (Z, Y):
                z[q] = 1
        return cls(n, tuple(x), tuple(z))

    # -- queries -------------------------------------------------------------
    def label_at(self, q: int) -> str:
        xb, zb = self.x[q], self.z[q]
        if xb and zb:
            return Y
        if xb:
            return X
        if zb:
            return Z
        return I

    @property
    def support(self) -> List[int]:
        """Qubits the operator acts on non-trivially, ascending."""
        return [q for q in range(self.n) if self.x[q] or self.z[q]]

    @property
    def weight(self) -> int:
        return len(self.support)

    @property
    def y_indices(self) -> List[int]:
        return [q for q in range(self.n) if self.x[q] and self.z[q]]

    def is_identity(self) -> bool:
        return not any(self.x) and not any(self.z)

    def to_string(self) -> str:
        return "".join(self.label_at(q) for q in range(self.n))

    # -- algebra -------------------------------------------------------------
    def commutes_with(self, other: "Pauli") -> bool:
        if self.n != other.n:
            raise ValueError("qubit count mismatch")
        acc = 0
        for q in range(self.n):
            acc ^= (self.x[q] & other.z[q]) ^ (self.z[q] & other.x[q])
        return acc == 0

    def multiply(self, other: "Pauli") -> "Pauli":
        """Phase-free product ``self * other``."""
        if self.n != other.n:
            raise ValueError("qubit count mismatch")
        x = tuple(self.x[q] ^ other.x[q] for q in range(self.n))
        z = tuple(self.z[q] ^ other.z[q] for q in range(self.n))
        return Pauli(self.n, x, z)

    def shares_qubit(self, other: "Pauli") -> bool:
        for q in range(self.n):
            if (self.x[q] or self.z[q]) and (other.x[q] or other.z[q]):
                return True
        return False

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"Pauli({self.to_string()})"


# Rotation angle tags.  Angles are expressed as the denominator of ``pi``:
# ``PI_8`` is the non-Clifford T-class rotation exp(-i P pi/8); ``PI_4`` is the
# Clifford S-class rotation; ``MEASURE`` is a destructive Pauli-product
# measurement (angle pi/2 in the Litinski convention).
PI_8 = "pi/8"
PI_4 = "pi/4"
MEASURE = "measure"


@dataclass
class Rotation:
    """A Pauli-product rotation ``exp(-i * pauli * angle)`` or measurement.

    ``sign`` is +1 or -1 and records whether the rotation angle is positive or
    negative.  It does not affect the lattice-surgery cost (which depends only on
    the Pauli support and type).  The sign is propagated when Cliffords are
    commuted through, but because global phase is dropped it is not a complete
    record of the rotation's phase; it is the operator support/type that the rest
    of the compiler relies on.
    """

    pauli: Pauli
    angle: str
    sign: int = 1

    @property
    def is_clifford(self) -> bool:
        return self.angle == PI_4

    @property
    def is_t(self) -> bool:
        return self.angle == PI_8

    @property
    def is_measurement(self) -> bool:
        return self.angle == MEASURE

    @property
    def needs_magic(self) -> bool:
        """T-class rotations consume a magic state."""
        return self.angle == PI_8

    def commute_clifford_past(self, clifford: "Rotation") -> "Rotation":
        """Return ``self`` after commuting the Clifford ``clifford`` to its left.

        Moving ``clifford`` (a pi/4 rotation about ``P'``) to the right past this
        rotation ``P_theta`` leaves it unchanged when ``P`` and ``P'`` commute,
        and maps ``P -> i P' P`` (phase-free: ``P -> P' P``) with a sign flip when
        they anticommute.  See Litinski (2019), Fig. 7.
        """
        if self.pauli.commutes_with(clifford.pauli):
            return self
        new_pauli = clifford.pauli.multiply(self.pauli)
        return Rotation(new_pauli, self.angle, -self.sign)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        tag = {PI_8: "T", PI_4: "S", MEASURE: "M"}[self.angle]
        s = "" if self.sign > 0 else "-"
        return f"{tag}({s}{self.pauli.to_string()})"


def y_count(pauli: Pauli) -> int:
    return len(pauli.y_indices)


def bipartition_indices(indices: Iterable[int]) -> Tuple[List[int], List[int]]:
    """Split ``indices`` into two non-empty groups of odd size each.

    Used by Y-synthesis when an operator carries an even number of ``Y``
    components and must be decomposed into two odd-weight halves (Algorithm 1,
    step 10).  Requires ``len(indices) >= 2`` and even; the first index forms a
    singleton (odd) group and the remainder (odd) forms the other.
    """
    idx = sorted(indices)
    if len(idx) < 2 or len(idx) % 2 != 0:
        raise ValueError("bipartition requires an even count >= 2")
    return [idx[0]], idx[1:]
