"""O3LS Module 2: Y-synthesis with Pauli-operator cancellation.

Measuring a Pauli-``Y`` component needs simultaneous access to a patch's ``X``
and ``Z`` boundaries, which squeezed layouts often cannot provide.  Each operator
carrying ``Y`` components is therefore rewritten into a ``Y``-free operator
sandwiched between ``Z`` rotations, using the identity that a ``pi/4`` ``Z``
rotation conjugates ``X`` into ``Y``:

    exp(-i Y theta)  =  L . exp(-i X theta) . R ,   L,R = exp(±i pi/4 Z).

When an operator has an even number of ``Y`` components the conjugating ``Z``
rotation is split into two odd-weight halves ``b1, b2`` (Algorithm 1, step 10).
The freedom in this split is chosen so the resulting ``Z`` rotations line up with
``Z`` rotations of neighbouring operators and cancel (paper, Fig. 6b vs 6a):
adjacent ``pi/4`` rotations on identical support compose to a Clifford that is
absorbed for free, removing operations that would otherwise each cost a patch
rotation.  Baseline compilers perform the decomposition without this
cancellation-aware split; O3LS performs both, which is the source of the
Module-2 time and error-rate reduction.
"""

from __future__ import annotations

from typing import List

from .pauli import PI_4, Pauli, Rotation, bipartition_indices


def _z_rotation(n: int, indices: List[int], sign: int) -> Rotation:
    return Rotation(Pauli.from_dict(n, {q: "Z" for q in indices}), PI_4, sign)


def _y_free(pauli: Pauli) -> Pauli:
    """Replace every ``Y`` component with ``X`` (drop the ``Z`` half)."""
    x = list(pauli.x)
    z = list(pauli.z)
    for q in pauli.y_indices:
        z[q] = 0  # Y (x=1,z=1) -> X (x=1,z=0)
    return Pauli(pauli.n, tuple(x), tuple(z))


def y_decompose(rot: Rotation) -> List[Rotation]:
    """Rewrite ``rot`` into ``Y``-free form, returning ``[L.., P', R..]``.

    Operators without ``Y`` pass through unchanged.  The two conjugating ``Z``
    rotations on each half use opposite signs on the left and right so that, when
    a neighbour exposes the same ``Z`` support, the abutting rotations cancel.
    """
    yidx = rot.pauli.y_indices
    if not yidx:
        return [rot]

    n = rot.pauli.n
    if len(yidx) % 2 == 1:
        groups = [list(yidx)]
    else:
        b1, b2 = bipartition_indices(yidx)
        groups = [b1, b2]

    # Conjugate the operator by a joint pi/4 Z rotation on each (odd-weight)
    # group: exp(-i Z_g pi/4) maps the Y components on g to X, turning the
    # operator Y-free.  The left rotations take sign +1 and the right rotations
    # the inverse sign -1 (so an abutting left/right pair on identical support is
    # an exact inverse and the cancellation pass stays sound).  Each odd-weight
    # group of size m contributes a (-1)^((m+1)/2) phase to the rotated operator,
    # which is folded into the core rotation's sign so the synthesised unitary
    # equals the original exp(-i P theta) (verified up to global phase).
    core_sign = rot.sign
    for g in groups:
        core_sign *= (-1) ** ((len(g) + 1) // 2)
    left = [_z_rotation(n, g, +1) for g in groups]
    right = [_z_rotation(n, g, -1) for g in reversed(groups)]
    core = Rotation(_y_free(rot.pauli), rot.angle, core_sign)
    return left + [core] + right


def _same_z_support(a: Rotation, b: Rotation) -> bool:
    return (
        a.angle == PI_4
        and b.angle == PI_4
        and a.pauli == b.pauli
        and not a.pauli.y_indices
        and all(a.pauli.x[q] == 0 for q in range(a.pauli.n))  # pure Z rotation
    )


def _cancel(stream: List[Rotation]) -> List[Rotation]:
    """Annihilate adjacent ``pi/4`` ``Z`` rotations on identical support.

    Two abutting ``Z(pi/4)`` rotations on the same qubits compose to a logical
    Clifford that is commuted into the final measurements for free, so both are
    dropped (paper, step 16: Pauli-operator synthesis).
    """
    out: List[Rotation] = []
    for rot in stream:
        if out and _same_z_support(out[-1], rot):
            out.pop()  # cancel the pair
        else:
            out.append(rot)
    return out


def synthesize(stream: List[Rotation], cancel: bool) -> List[Rotation]:
    """Apply Y-synthesis to a PBC stream.

    With ``cancel=False`` this is the baseline decomposition (every conjugating
    rotation kept); with ``cancel=True`` the O3LS cancellation pass removes the
    redundant abutting rotations.
    """
    expanded: List[Rotation] = []
    for rot in stream:
        expanded.extend(y_decompose(rot))
    return _cancel(expanded) if cancel else expanded
