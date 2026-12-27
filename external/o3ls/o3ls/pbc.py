"""Transpilation of Clifford+T circuits to Pauli-based computation (PBC).

This is steps 1 and 2 of the compilation pipeline.  Every gate is rewritten as
one or more Pauli-product rotations using the standard decompositions

    S    = R_Z(pi/4)
    T    = R_Z(pi/8)
    H    = R_Z(pi/4) R_X(pi/4) R_Z(pi/4)
    CX   = R_{Z⊗X}(pi/4) R_{I⊗X}(-pi/4) R_{Z⊗I}(-pi/4)

(Litinski, *A Game of Surface Codes*, Quantum 3, 128, 2019, and the paper's
Section II-C).  Pauli gates ``X/Y/Z`` are tracked in a Pauli frame and cost
nothing in lattice surgery.  All Clifford (pi/4) rotations are then commuted to
the end of the circuit and absorbed into the terminating Pauli-product
measurements, leaving a sequence of non-Clifford ``pi/8`` rotations followed by
multi-qubit measurements -- the instruction stream consumed by the rest of the
compiler.
"""

from __future__ import annotations

from typing import List

from .circuit import Circuit
from .pauli import MEASURE, PI_4, PI_8, Pauli, Rotation


def _gate_to_rotations(name: str, qubits, n: int) -> List[Rotation]:
    """Map one Clifford+T gate to Pauli-product rotations (Pauli gates excluded)."""
    if name == "T":
        return [Rotation(Pauli.from_dict(n, {qubits[0]: "Z"}), PI_8, +1)]
    if name == "TDG":
        return [Rotation(Pauli.from_dict(n, {qubits[0]: "Z"}), PI_8, -1)]
    if name == "S":
        return [Rotation(Pauli.from_dict(n, {qubits[0]: "Z"}), PI_4, +1)]
    if name == "SDG":
        return [Rotation(Pauli.from_dict(n, {qubits[0]: "Z"}), PI_4, -1)]
    if name == "H":
        q = qubits[0]
        return [
            Rotation(Pauli.from_dict(n, {q: "Z"}), PI_4, +1),
            Rotation(Pauli.from_dict(n, {q: "X"}), PI_4, +1),
            Rotation(Pauli.from_dict(n, {q: "Z"}), PI_4, +1),
        ]
    if name == "CX":
        c, t = qubits
        return [
            Rotation(Pauli.from_dict(n, {c: "Z", t: "X"}), PI_4, +1),
            Rotation(Pauli.from_dict(n, {t: "X"}), PI_4, -1),
            Rotation(Pauli.from_dict(n, {c: "Z"}), PI_4, -1),
        ]
    raise ValueError(f"gate {name} is a Pauli or unsupported here")


# Pauli gates as single-qubit conjugations of the running frame.  Conjugating a
# rotation's Pauli by a frame Pauli never changes its support or type (a Pauli
# commutes or anti-commutes, flipping only the sign), so for lattice-surgery
# cost the frame is irrelevant; we drop Pauli gates entirely.
_PAULI_GATES = {"X", "Y", "Z"}


def to_pbc(circuit: Circuit) -> List[Rotation]:
    """Return the PBC instruction stream: ``pi/8`` rotations then measurements.

    Clifford gates are commuted to the end and absorbed into the terminating
    Pauli-product measurements.  Rather than conjugating each non-Clifford
    operation by every preceding Clifford (quadratic in the gate count), the
    accumulated Clifford is carried as a tableau: the image of each qubit's
    ``X`` and ``Z`` generator under the Cliffords seen so far.  Each Clifford
    gate updates the tableau in ``O(n)`` and each ``T`` / measurement reads off
    its operator as the image of ``Z`` on its qubit -- overall linear in gates,
    which is what lets the largest synthesised circuits compile.

    A terminating ``Z`` measurement is appended for every qubit that is not
    already measured, so purely Clifford circuits still produce measurement
    instructions (and thus a non-trivial lattice-surgery cost).
    """
    n = circuit.n
    # Tableau holding, for each qubit, the image ``U+ X_q U`` and ``U+ Z_q U`` of
    # the generators under the (inverse of the) accumulated Clifford ``U``.  A
    # non-Clifford operator on ``Z_q`` therefore reads off directly as ``img_z[q]``
    # -- the operator after the preceding Cliffords are commuted to the end.
    img_x = [Pauli.from_dict(n, {q: "X"}) for q in range(n)]
    img_z = [Pauli.from_dict(n, {q: "Z"}) for q in range(n)]

    def image_of(pprime: Pauli) -> Pauli:
        acc = Pauli.identity(n)
        for q in pprime.support:
            if pprime.x[q]:
                acc = acc.multiply(img_x[q])
            if pprime.z[q]:
                acc = acc.multiply(img_z[q])
        return acc

    def conjugate(pprime: Pauli) -> None:
        """Apply Clifford ``C = exp(-i pprime pi/4)`` to the accumulated frame.

        With ``U <- C U`` the generator images update as
        ``img[g] <- image_of(pprime) . img[g]`` for every generator ``g`` that
        anti-commutes with ``pprime`` (the image of ``pprime`` is taken under the
        current frame, before the update)."""
        q_img = image_of(pprime)
        for q in pprime.support:
            if pprime.z[q]:  # X_q anti-commutes with pprime
                img_x[q] = q_img.multiply(img_x[q])
            if pprime.x[q]:  # Z_q anti-commutes with pprime
                img_z[q] = q_img.multiply(img_z[q])

    out: List[Rotation] = []
    measured = set()
    for g in circuit.gates:
        name, qs = g.name, g.qubits
        if name in _PAULI_GATES:
            continue  # Pauli-frame update, free
        if name == "T":
            out.append(Rotation(img_z[qs[0]], PI_8, +1))
        elif name == "TDG":
            out.append(Rotation(img_z[qs[0]], PI_8, -1))
        elif name == "MEASURE":
            out.append(Rotation(img_z[qs[0]], MEASURE, +1))
            measured.add(qs[0])
        elif name in ("S", "SDG"):
            conjugate(Pauli.from_dict(n, {qs[0]: "Z"}))
        elif name == "H":  # H = R_Z(pi/4) R_X(pi/4) R_Z(pi/4), time order Z,X,Z
            conjugate(Pauli.from_dict(n, {qs[0]: "Z"}))
            conjugate(Pauli.from_dict(n, {qs[0]: "X"}))
            conjugate(Pauli.from_dict(n, {qs[0]: "Z"}))
        elif name == "CX":  # time order Z_c, X_t, Z_c X_t
            c, t = qs
            conjugate(Pauli.from_dict(n, {c: "Z"}))
            conjugate(Pauli.from_dict(n, {t: "X"}))
            conjugate(Pauli.from_dict(n, {c: "Z", t: "X"}))
        else:
            raise ValueError(f"unsupported gate {name}")

    # terminating measurements for any unmeasured qubit, in the final frame
    for q in range(n):
        if q not in measured:
            out.append(Rotation(img_z[q], MEASURE, +1))
    return out


def split_instructions(stream: List[Rotation]):
    """Partition a PBC stream into (t_rotations, measurements) preserving order."""
    t_rots = [r for r in stream if r.is_t]
    measures = [r for r in stream if r.is_measurement]
    return t_rots, measures
